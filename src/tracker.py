"""Multi-camera license-plate detection + tracking.

The tracker is a **wrapper** around the existing detector + OCR. It accepts a
list of synchronised camera frames in one call and returns a list of dicts —
one per tracked plate — with the camera id and the BotSort track id attached.

Use it from a server like this::

    tracker = PlateTracker(
        detector_model="./models/best.engine",
        recognition_model="./models/rb_scaner_fp16.engine",
        cam_ids=[11, 12],
    )

    # frames matches FrameSynchronizer.get_synchronized()[0]
    # i.e. [(numpy_bgr, cam_id), (numpy_bgr, cam_id), ...]
    results = tracker.process(frames)
    # results = [
    #     {"cam_id": 11, "track_id": 7, "ocr": "44v99399",
    #      "confidence": 0.9998, "bbox": [675, 1087, 845, 1143]},
    #     ...
    # ]

Internals
---------
* Each camera frame is run through YOLO + RobustScanner (one detection / OCR
  call per camera) — detection is **per camera**, NOT on a stacked image.
* Detections from all cameras are vertically stacked into one coordinate
  space and fed to a single BotSort instance, so track IDs are unique across
  cameras.
* Track outputs are mapped back to each camera's original pixel coordinates
  before being returned.

The standalone CLI at the bottom of this file still produces a live
``latest.jpg`` and an mp4 — that's only for debugging / running outside the
server. The server uses ``PlateTracker.process()`` directly.
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
import yaml
from boxmot.trackers import BotSort
from src.frame_gather import FrameSynchronizer
from src.run_yolo_gpu import LicensePlateSystem

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

logger = logging.getLogger("plate_tracker")


# ── single-image atomic writer (used only by the standalone CLI) ──────────────
def _write_atomic(path: Path, img: np.ndarray, quality: int = 90) -> bool:
    tmp = path.with_suffix(".tmp.jpg")
    ok = cv2.imwrite(str(tmp), img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if ok:
        tmp.replace(path)
    return ok


# ── tracker class ─────────────────────────────────────────────────────────────
class PlateTracker:
    """Multi-camera plate tracker with **one** BotSort instance.

    Parameters
    ----------
    detector_model, recognition_model:
        Paths to the YOLO TensorRT engine and the RobustScanner TensorRT
        engine — same models you were passing to ``LicensePlateSystem``.
    cam_ids:
        List of camera ids that the tracker is allowed to process. Frames
        from other cameras are passed through untouched.
    reid_weights_path:
        Path to ReID weights for BotSort. Ignored because we run with
        ``with_reid=False`` — plate appearance ReID is unhelpful and the
        unloaded model would crash on ``get_features``.
    conf_thresh:
        Minimum YOLO detection confidence before a plate is queued for OCR
        and tracking. **OCR-confidence filtering is the caller's job**
        (the server filters on ``confidence > 0.94`` before voting).
    plate_class_id:
        Class id used inside the YOLO model for plates. Stamped onto every
        detection passed to BotSort.
    strip_height:
        Vertical gap (pixels) inserted between cameras when stacking frames
        for the tracker. Larger gaps prevent boxes from one camera leaking
        into the band of the next.
    black_thresh:
        Mean-grey threshold below which a frame is considered "black" and
        skipped (matches the existing server semantics).
    """

    def __init__(
        self,
        detector_model: str,
        recognition_model: str,
        cam_ids: Sequence[int],
        *,
        reid_weights_path: str = "osnet_x0_25_msmt17.pt",
        device: Union[str, torch.device, None] = None,
        half: bool = False,
        conf_thresh: float = 0.2,
        plate_class_id: int = 30,
        strip_height: int = 50,
        black_thresh: int = 10,
    ) -> None:
        self.device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device is None
            else device
        )
        self.cam_ids = [int(x) for x in cam_ids]
        self.conf_thresh = float(conf_thresh)
        self.plate_class_id = int(plate_class_id)
        self.strip_height = int(strip_height)
        self.black_thresh = int(black_thresh)

        self.plate_system = LicensePlateSystem(detector_model, recognition_model)
        self.tracker = self._build_botsort(reid_weights_path, half)
        self.frame_counter = 0

    # ── BotSort construction ──────────────────────────────────────────────────
    def _build_botsort(self, reid_weights_path: str, half: bool):
        """Construct BotSort with ReID disabled (plates don't benefit from it)."""
        base = dict(
            reid_weights=Path(reid_weights_path),
            device=self.device,
            half=bool(half),
        )
        for kwargs in [{"with_reid": False}, {}]:
            try:
                t = BotSort(**base, **kwargs)
                logger.info("BotSort initialised (with_reid=False, kwargs=%s)", kwargs)
                return t
            except TypeError:
                continue
        raise RuntimeError("Cannot initialise BotSort — check your boxmot version")

    # ── utils ─────────────────────────────────────────────────────────────────
    def _is_black(self, frame: np.ndarray) -> bool:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean() < self.black_thresh

    @staticmethod
    def _stack_frames(
        frames: List[np.ndarray], heights: List[int], strip_height: int
    ) -> Optional[np.ndarray]:
        if not frames:
            return None
        w = frames[0].shape[1]
        total_h = sum(heights) + (len(frames) - 1) * strip_height
        canvas = np.zeros((total_h, w, 3), dtype=np.uint8)
        y = 0
        for f, h in zip(frames, heights):
            canvas[y : y + h] = f
            y += h + strip_height
        return canvas

    # ── detection ─────────────────────────────────────────────────────────────
    def _detect_plates(
        self, frame: np.ndarray
    ) -> Tuple[np.ndarray, List[Tuple[str, float]]]:
        """YOLO + OCR on one frame. Returns (dets[N,6], ocr[N])."""
        batch = self.plate_system.plate_detector.detector.infer_batch([frame])
        if not batch or not batch[0]:
            return np.empty((0, 6), dtype=np.float32), []
        raw_dets = batch[0][0].get("det", [])
        if not raw_dets:
            return np.empty((0, 6), dtype=np.float32), []

        h, w = frame.shape[:2]
        plate_label = self.plate_system.plate_detector.plate_label
        dets: List[List[float]] = []
        crops: List[np.ndarray] = []

        for x1, y1, x2, y2, conf, cls_id in raw_dets:
            if cls_id != plate_label or conf < self.conf_thresh:
                continue
            x1_i = max(0, int(round(x1)))
            y1_i = max(0, int(round(y1)))
            x2_i = min(w, int(round(x2)))
            y2_i = min(h, int(round(y2)))
            if x2_i <= x1_i or y2_i <= y1_i:
                continue
            crops.append(frame[y1_i:y2_i, x1_i:x2_i].copy())
            dets.append(
                [
                    float(x1_i),
                    float(y1_i),
                    float(x2_i),
                    float(y2_i),
                    float(conf),
                    float(self.plate_class_id),
                ]
            )

        if not crops:
            return np.empty((0, 6), dtype=np.float32), []

        # Both TRT engines (best.engine, rb_scaner_fp16.engine) are built with
        # a STATIC batch dimension of 1, so we must call the OCR session once
        # per crop. Batching multiple crops produces:
        #   "Set dimensions are [N,3,48,160]. Expected dimensions are [1,3,48,160]"
        ocr: List[Tuple[str, float]] = []
        for crop in crops:
            try:
                ocr_raw = self.plate_system.plate_recognition.process_images([crop])
            except Exception as exc:
                logger.error("OCR inference failed for crop: %s", exc)
                ocr.append(("", 0.0))
                continue
            entry = ocr_raw[0] if ocr_raw else None
            if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                ocr.append((str(entry[0]), float(entry[1])))
            else:
                ocr.append(("", 0.0))
        return np.asarray(dets, dtype=np.float32), ocr

    # ── main step ─────────────────────────────────────────────────────────────
    def process(
        self,
        frames: List[Tuple[np.ndarray, int]],
    ) -> List[Dict[str, Any]]:
        """Detect + track plates over one synchronised batch.

        Parameters
        ----------
        frames:
            ``[(numpy_bgr, cam_id), ...]`` — same shape as
            ``FrameSynchronizer.get_synchronized()[0]``.

        Returns
        -------
        list of dict, each entry::

            {
                "cam_id":     int,                 # camera id
                "track_id":   int,                 # BotSort global track id
                "ocr":        str,                 # RobustScanner text
                "confidence": float,               # RobustScanner confidence
                "bbox":       [x1, y1, x2, y2],    # original cam coords (ints)
            }
        """
        self.frame_counter += 1
        if not frames:
            return []

        input_frames = [f for f, _ in frames]
        cam_ids = [int(c) for _, c in frames]

        proc_idx = [
            i
            for i, cid in enumerate(cam_ids)
            if cid in self.cam_ids and not self._is_black(input_frames[i])
        ]
        if not proc_idx:
            return []

        W = max((f.shape[1] for f in input_frames), default=0)

        # resize each processable cam frame to the common width
        resized_proc: List[np.ndarray] = []
        H_proc: List[int] = []
        scale_factors: Dict[int, float] = {}
        for idx in proc_idx:
            f = input_frames[idx]
            Ho, Wo = f.shape[:2]
            sc = (W / Wo) if Wo > 0 else 1.0
            scale_factors[idx] = sc
            Hr = int(Ho * sc)
            resized_proc.append(cv2.resize(f, (W, Hr)))
            H_proc.append(Hr)

        offsets_proc = [0]
        for k in range(1, len(proc_idx)):
            offsets_proc.append(offsets_proc[-1] + H_proc[k - 1] + self.strip_height)

        # per-camera detection + OCR
        all_dets: List[np.ndarray] = []
        det_ocr: List[Tuple[str, float]] = []
        for j, fr in enumerate(resized_proc):
            dets, ocr = self._detect_plates(fr)
            if dets.size == 0:
                continue
            dets[:, 1] += offsets_proc[j]
            dets[:, 3] += offsets_proc[j]
            all_dets.append(dets)
            det_ocr.extend(ocr)

        stacked_proc = self._stack_frames(resized_proc, H_proc, self.strip_height)
        combined = (
            np.vstack(all_dets) if all_dets else np.empty((0, 6), dtype=np.float32)
        )

        tracked: list = []
        if stacked_proc is not None:
            try:
                tracked = self.tracker.update(combined, stacked_proc)
            except Exception as exc:
                logger.error("BotSort update failed: %s", exc)
                tracked = []

        if len(tracked) == 0:
            return []

        # back-project tracked boxes to original camera coordinates
        results: List[Dict[str, Any]] = []
        for track in tracked:
            row = np.asarray(track).reshape(-1)
            if row.size < 7:
                continue
            x1, y1, x2, y2, track_id = row[:5]
            det_idx = int(row[7]) if row.size >= 8 else -1

            for j, off_p in enumerate(offsets_proc):
                if off_p <= y1 < off_p + H_proc[j]:
                    orig_index = proc_idx[j]
                    sc = scale_factors[orig_index]
                    if sc == 0:
                        break

                    bbox = [
                        int(x1 / sc),
                        int((y1 - off_p) / sc),
                        int(x2 / sc),
                        int((y2 - off_p) / sc),
                    ]
                    text, conf = (
                        det_ocr[det_idx]
                        if 0 <= det_idx < len(det_ocr)
                        else ("", 0.0)
                    )
                    results.append(
                        {
                            "cam_id": int(cam_ids[orig_index]),
                            "track_id": int(track_id),
                            "ocr": text,
                            "confidence": float(conf),
                            "bbox": bbox,
                        }
                    )
                    break
        return results


# ── standalone CLI (debug / out-of-server visual checks) ──────────────────────
def _draw_results_per_cam(
    frame: np.ndarray, results_for_cam: List[Dict[str, Any]]
) -> None:
    """Draw bboxes + labels on *frame* IN-PLACE (one camera)."""
    h, w = frame.shape[:2]
    for r in results_for_cam:
        x1, y1, x2, y2 = (max(0, min(d - 1, int(v))) for d, v in zip([w, h, w, h], r["bbox"]))
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"ID:{r['track_id']} {r['ocr']} ({r['confidence']:.2f})"
        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 8, 14)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Headless plate tracker; writes latest.jpg + mp4 to --output_dir."
    )
    parser.add_argument("--detector_model", default="./models/best.engine")
    parser.add_argument("--recognition_model", default="./models/rb_scaner_fp16.engine")
    parser.add_argument(
        "--reid_model", default="./models/osnet_x0_25_msmt17_openvino_model"
    )
    parser.add_argument("--config", default="./configs/config.yaml")
    parser.add_argument("--conf_thresh", type=float, default=0.2)
    parser.add_argument("--plate_class_id", type=int, default=30)
    parser.add_argument("--strip_height", type=int, default=50)
    parser.add_argument(
        "--output_dir", default=os.environ.get("PLATE_OUTPUT_DIR", "/output")
    )
    parser.add_argument("--live_image_name", default="latest.jpg")
    parser.add_argument("--out_video_name", default="plate_tracking_output.mp4")
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--no_video", action="store_true")
    parser.add_argument("--no_live", action="store_true")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    cam_ids = [int(cam["id"]) for cam in cfg["rtsp_urls"]]
    logger.info("Cameras: %s", cam_ids)

    sync = FrameSynchronizer(args.config)
    sync.start()

    tracker = PlateTracker(
        detector_model=args.detector_model,
        recognition_model=args.recognition_model,
        cam_ids=cam_ids,
        reid_weights_path=args.reid_model,
        conf_thresh=args.conf_thresh,
        plate_class_id=args.plate_class_id,
        strip_height=args.strip_height,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    live_path = output_dir / args.live_image_name
    video_path = output_dir / args.out_video_name
    video_writer: Optional[cv2.VideoWriter] = None

    fps_list: List[float] = []
    try:
        while True:
            data = sync.get_synchronized()
            if not data:
                continue
            frames, _ts = data

            t0 = time.perf_counter()
            results = tracker.process(frames)
            elapsed = time.perf_counter() - t0
            fps_list.append(1.0 / elapsed if elapsed > 0 else float("inf"))

            # Group results by camera for drawing
            per_cam: Dict[int, List[Dict[str, Any]]] = {}
            for r in results:
                per_cam.setdefault(r["cam_id"], []).append(r)
                print(
                    f"cam={r['cam_id']} id={r['track_id']}: "
                    f"([('{r['ocr']}', {r['confidence']:.4f})], "
                    f"[({r['bbox'][0]}, {r['bbox'][1]}, {r['bbox'][2]}, {r['bbox'][3]})])"
                )

            # Build stacked visualisation
            vis_frames: List[np.ndarray] = []
            heights: List[int] = []
            for img, cid in frames:
                vis = img.copy()
                if cid in per_cam:
                    _draw_results_per_cam(vis, per_cam[cid])
                ts = time.strftime("%H:%M:%S")
                cv2.putText(
                    vis,
                    f"cam{cid}  {ts}",
                    (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 200, 255),
                    2,
                )
                vis_frames.append(vis)
                heights.append(vis.shape[0])

            # resize all to common width
            W = max((v.shape[1] for v in vis_frames), default=0)
            resized: List[np.ndarray] = []
            H_resized: List[int] = []
            for v in vis_frames:
                sc = W / v.shape[1] if v.shape[1] > 0 else 1.0
                Hr = int(v.shape[0] * sc)
                resized.append(cv2.resize(v, (W, Hr)))
                H_resized.append(Hr)
            stacked = PlateTracker._stack_frames(resized, H_resized, args.strip_height)

            if stacked is not None:
                if not args.no_live:
                    _write_atomic(live_path, stacked)
                if not args.no_video:
                    if video_writer is None:
                        h_tot = sum(H_resized) + (len(frames) - 1) * args.strip_height
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        video_writer = cv2.VideoWriter(
                            str(video_path), fourcc, args.fps, (W, h_tot)
                        )
                    if video_writer.isOpened():
                        video_writer.write(stacked)

    except KeyboardInterrupt:
        logger.info("Stopped by user")
    except Exception:
        logger.exception("Tracker loop error")
    finally:
        if video_writer:
            video_writer.release()
            logger.info("Video saved: %s", video_path)
        if fps_list:
            logger.info("Mean FPS: %.2f", float(np.mean(fps_list)))
        sync.stop()


if __name__ == "__main__":
    main()
