import asyncio
import logging
import os
import time
from datetime import datetime
from io import BytesIO
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml
from fastapi import HTTPException
from pydantic import BaseModel

from src.fps_metrics import FPSMetrics
from src.frame_gather import FrameSynchronizer
from src.kmeans_toggler import KMeansColorToggler
from src.minio_cleaner import MinioCleaner, parse_cleanup_minio
from src.minio_uplaoder import MinioFrameStore
from src.tracker import PlateTracker
from src.voting import PlateVotingAggregator, VoteResult
from src.websocket_manager import WebSocketManager
from utilis.config import load_config
from utilis.drawing import _draw_bboxes_and_text

# Configure root logger
for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)
log_level = getattr(
    logging, load_config("./configs/config.yaml")["log_level"], logging.ERROR
)
logging.basicConfig(
    level=log_level,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("LicensePlateServer")


class UploaderConfig(BaseModel):
    upload_interval: float = 0.1
    download_verify: bool = False
    download_dir: str = "downloaded"
    target_width: int = 640
    # voting / tracking
    vote_window_seconds: float = 3.0
    vote_min_observations: int = 2
    confidence_threshold: float = 0.94
    # tracker
    plate_class_id: int = 30
    detect_conf_thresh: float = 0.2
    strip_height: int = 50
    reid_weights_path: str = "osnet_x0_25_msmt17.pt"
    # garbage pipeline — low-confidence plates are toggled and re-checked
    garbage_bucket: str = "garbage"
    garbage_conf_lower: float = 0.80   # toggle when orig conf ∈ [lower, confidence_threshold)
    garbage_conf_upper: float = 0.90   # upload to garbage when toggled conf > upper


class LicensePlateServer:
    """FastAPI-backed plate recognition + tracking + rolling-vote service.

    Per processing cycle:
      1. Grab synchronised frames from every camera.
      2. Run :class:`PlateTracker` on all frames at once → list of
         ``{cam_id, track_id, ocr, confidence, bbox}``.
      3. Filter by ``confidence_threshold``.
      4. For each camera that produced a valid plate: annotate the frame,
         upload it once to MinIO, register the key with every
         ``(cam_id, track_id)`` observation present.
      5. Hand each observation to :class:`PlateVotingAggregator`, which
         buffers it in the current **tumbling** time window for that
         ``(cam_id, track_id)``. When the window ends (next window starts
         or the voting loop ticks):
            * Majority OCR is chosen from frames in that window only.
            * Losers are surfaced via ``on_finalize`` →
              ``MinioCleaner.request_delete`` (immediate delete).
            * Winners are protected via ``mark_winner``.
            * The dashboard receives ``is_final: true`` for that window's
              majority. The next window is completely fresh.
      6. A periodic sweep (``voting.collect_finalized``) closes any window
         whose interval has ended and retires idle tracks.

    WebSocket plumbing lives in :class:`WebSocketManager`.
    FPS / throughput counters live in :class:`FPSMetrics`.
    """

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 9101,
        detector_model: str = "./models/best.engine",
        recognition_model: str = "./models/rb_scaner_fp32.engine",
    ):
        self.host = host
        self.port = port
        self._task = None
        self.sync: Optional[FrameSynchronizer] = None
        self.store: Optional[MinioFrameStore] = None
        self.cleaner: Optional[MinioCleaner] = None
        self.running = False
        self.last_upload_time = 0.0
        self.upload_interval = 0.1
        self.download_verify = False
        self.download_dir = "downloaded"
        self.target_width = 640

        self.config_path = "./configs/config.yaml"
        self.detector_model = detector_model
        self.recognition_model = recognition_model
        self.confidence_threshold = 0.94

        # garbage pipeline defaults (overridden by setup())
        self.garbage_conf_lower: float = 0.30
        self.garbage_conf_upper: float = 0.90
        self.garbage_store: Optional[MinioFrameStore] = None
        self.toggler = KMeansColorToggler()

        self._stop_event = asyncio.Event()
        self.yaml_config: Dict[str, Any] = {}
        self._load_yaml_config()

        # Tracker / voting / cleaning components — created in setup()
        self.tracker: Optional[PlateTracker] = None
        self.voting: Optional[PlateVotingAggregator] = None
        self._voting_lock = asyncio.Lock()

        # WebSocket + metrics broken out into their own modules.
        # queue_maxsize is generous so bursts of live detections don't drop.
        self.ws = WebSocketManager(
            dashboard_ws_url=self.yaml_config.get("dashboard_ws"),
            queue_maxsize=64,
        )
        self.metrics = FPSMetrics(window_seconds=10.0)

        self._asyncio_loop: Optional[asyncio.AbstractEventLoop] = None
        self._voting_task: Optional[asyncio.Task] = None
        self._upload_task: Optional[asyncio.Task] = None

    # ── config / setup ───────────────────────────────────────────────────────
    def _load_yaml_config(self):
        try:
            if os.path.exists(self.config_path):
                with open(self.config_path, "r") as f:
                    loaded = yaml.safe_load(f) or {}
                    self.yaml_config.update(loaded)
        except Exception as e:
            logger.error(f"Could not load config at init: {e}")

    def setup(self, config: UploaderConfig):
        """Initialise components based on UploaderConfig."""
        self.upload_interval = config.upload_interval
        self.download_verify = config.download_verify
        self.download_dir = config.download_dir
        self.target_width = config.target_width
        self.confidence_threshold = float(config.confidence_threshold)
        if self.download_verify:
            os.makedirs(self.download_dir, exist_ok=True)

        self._load_yaml_config()
        # Refresh dashboard URL in case the config file changed.
        self.ws.dashboard_ws_url = self.yaml_config.get("dashboard_ws")

        self.sync = FrameSynchronizer(self.config_path)
        try:
            self.store = MinioFrameStore(
                endpoint=self.yaml_config["endpoint"],
                access_key=self.yaml_config["access_key"],
                secret_key=self.yaml_config["secret_key"],
                bucket=self.yaml_config["bucket"],
            )
        except KeyError as e:
            raise ValueError(f"Missing required MinIO config key: {e}")

        self.cleaner = MinioCleaner(
            self.store,
            cleanup_minio=parse_cleanup_minio(self.yaml_config.get("cleanup_minio")),
        )

        # Garbage pipeline thresholds
        self.garbage_conf_lower = float(config.garbage_conf_lower)
        self.garbage_conf_upper = float(config.garbage_conf_upper)
        try:
            self.garbage_store = MinioFrameStore(
                endpoint=self.yaml_config["endpoint"],
                access_key=self.yaml_config["access_key"],
                secret_key=self.yaml_config["secret_key"],
                bucket=config.garbage_bucket,
            )
            logger.info(
                "Garbage MinIO store initialised: bucket=%s lower=%.2f upper=%.2f",
                config.garbage_bucket,
                self.garbage_conf_lower,
                self.garbage_conf_upper,
            )
        except Exception as exc:
            logger.error("Could not initialise garbage MinIO store: %s", exc)
            self.garbage_store = None

        cam_ids = [int(cam["id"]) for cam in self.yaml_config.get("rtsp_urls", [])]
        self.tracker = PlateTracker(
            detector_model=self.detector_model,
            recognition_model=self.recognition_model,
            cam_ids=cam_ids,
            reid_weights_path=config.reid_weights_path,
            conf_thresh=config.detect_conf_thresh,
            plate_class_id=config.plate_class_id,
            strip_height=config.strip_height,
        )

        self.voting = PlateVotingAggregator(
            vote_window_seconds=config.vote_window_seconds,
            min_observations=config.vote_min_observations,
            on_finalize=self._on_vote_finalized,
            on_drop=self._on_track_dropped,
        )
        logger.info(
            "Tracker / voting wired: cams=%s vote_window=%.1fs min_obs=%d conf>=%.2f",
            cam_ids,
            config.vote_window_seconds,
            config.vote_min_observations,
            self.confidence_threshold,
        )

    # ── voting loop ───────────────────────────────────────────────────────────
    async def _voting_loop(self):
        """Periodic flush: close tumbling windows whose interval has ended."""
        logger.info("Voting loop started")
        while not self._stop_event.is_set():
            try:
                if self.voting is not None:
                    await asyncio.to_thread(self.voting.collect_finalized)
            except Exception as e:
                logger.error(f"Voting loop error: {e}")
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=0.5)
            except asyncio.TimeoutError:
                pass
        # final flush at shutdown
        try:
            if self.voting is not None:
                await asyncio.to_thread(self.voting.collect_finalized, None, True)
        except Exception:
            logger.exception("Final voting flush failed")
        logger.info("Voting loop stopped")

    # ── dashboard dispatch ────────────────────────────────────────────────────
    def _dispatch_payload(self, payload: Dict[str, Any]) -> None:
        """Pack a payload and hand it to the WebSocket sender queue.

        Safe to call from any thread: if we're outside the event loop we
        marshal the enqueue back to it via ``call_soon_threadsafe``.
        """
        packed = self.ws.pack(payload)
        if packed is None:
            return
        loop = self._asyncio_loop
        if loop is not None:
            loop.call_soon_threadsafe(self.ws.enqueue, packed)
        else:
            self.ws.enqueue(packed)

    # ── voting callbacks ──────────────────────────────────────────────────────
    def _on_vote_finalized(self, result: VoteResult) -> None:
        """Handle one completed tumbling time window for a track.

        * Delete every frame in **this window** whose OCR ≠ majority.
        * Protect every majority frame so it stays in MinIO.
        * Broadcast ``is_final: true`` with the window's majority OCR.
          Each window is independent — no state carries to the next one.
        """
        if self.cleaner is not None:
            for obs in result.losing_observations:
                self.cleaner.request_delete(
                    obs.minio_key,
                    result.cam_id,
                    result.track_id,
                    reason=f"window={result.window_index}_lost_to={result.winner_text!r}",
                )
            for obs in result.winning_observations:
                self.cleaner.mark_winner(obs.minio_key)
                self.cleaner.release(obs.minio_key, result.cam_id, result.track_id)

        if not result.has_majority:
            return

        winner = result.winning_observations[-1] if result.winning_observations else None
        if winner is None:
            return
        payload = {
            "is_final": True,
            "results": [
                {
                    "cam_id": result.cam_id,
                    "ocr": result.winner_text,
                    "confidence": winner.confidence,
                    "minio_path": winner.minio_key,
                    "bbox": list(winner.bbox),
                }
            ],
        }
        logger.info(
            "[BROADCAST is_final] cam=%s track=%s window=%d ocr=%s (%d/%d)",
            result.cam_id,
            result.track_id,
            result.window_index,
            result.winner_text,
            result.winner_votes,
            result.total_votes,
        )
        self._dispatch_payload(payload)

    def _on_track_dropped(self, cam_id: int, track_id: int, observations) -> None:
        """Window too short or track idle — drop voting buffer only.

        MinIO objects are **not** deleted or renamed here. Disposal
        (``request_delete`` / rename) happens only from
        :meth:`_on_vote_finalized` for losing observations after a
        clear majority vote.
        """
        if self.cleaner is None or not observations:
            return
        for obs in observations:
            self.cleaner.release(obs.minio_key, cam_id, track_id)
        logger.info(
            "[VOTING] cam=%s track=%s released %d ref(s) — kept in MinIO "
            "(buffer dropped, no vote majority)",
            cam_id,
            track_id,
            len(observations),
        )

    # ── main loop ─────────────────────────────────────────────────────────────
    async def _upload_loop(self):
        self._asyncio_loop = asyncio.get_running_loop()
        logger.info(f"Upload loop started with interval: {self.upload_interval}s")
        while not self._stop_event.is_set():
            try:
                data = await asyncio.to_thread(self.sync.get_synchronized)
                if not data:
                    await asyncio.sleep(0.01)
                    continue
                frames, _ = data
                now = time.time()
                if now - self.last_upload_time < self.upload_interval:
                    await asyncio.sleep(0.005)
                    continue

                non_black = self._get_non_black_frames(frames)
                if not non_black:
                    self.last_upload_time = now
                    continue

                collective_results = await asyncio.to_thread(
                    self._run_tracking_pipeline, non_black
                )

                self.metrics.record(
                    frame_count=len(non_black),
                    had_results=bool(collective_results),
                )
                if collective_results:
                    logger.info(
                        f"Tracked {len(collective_results)} plate(s) — adding to voting buffer"
                    )

                self.last_upload_time = now
            except Exception as e:
                logger.error(f"in upload loop: {e}", exc_info=True)
                await asyncio.sleep(0.01)
        logger.info("Upload loop stopped")

    def _get_non_black_frames(
        self, frames
    ) -> List[Tuple[np.ndarray, int]]:
        out: List[Tuple[np.ndarray, int]] = []
        for frame_tuple in frames:
            img_array, cam_id = frame_tuple
            if not self.is_black_frame(img_array):
                out.append((img_array, int(cam_id)))
        return out

    def _run_tracking_pipeline(
        self, frames_with_cam_id: List[Tuple[np.ndarray, int]]
    ) -> List[Dict[str, Any]]:
        """Run tracker + upload + register + vote for one batch.

        Returns the raw tracker output (all results, even those below
        ``confidence_threshold``) — the server-level filter is applied inside
        and decides which observations enter the voting buffer.
        """
        if self.tracker is None or self.voting is None:
            return []

        t1 = time.time()
        try:
            tracked_results = self.tracker.process(frames_with_cam_id)
        except Exception as exc:
            logger.exception(f"Tracker.process failed: {exc}")
            return []
        logger.info(
            "tracker.process: %d cams → %d tracks (%.3fs)",
            len(frames_with_cam_id),
            len(tracked_results),
            time.time() - t1,
        )
        if not tracked_results:
            return []

        # Build cam → frame map early; needed by both main pipeline and garbage pipeline.
        frames_by_cam: Dict[int, np.ndarray] = {
            int(cid): img for img, cid in frames_with_cam_id
        }

        # Garbage pipeline: plates with conf in [garbage_conf_lower, confidence_threshold)
        # are colour-toggled, re-run through OCR, and — when toggled conf > garbage_conf_upper
        # — uploaded to the garbage MinIO bucket for human review.
        self._process_garbage_pipeline(tracked_results, frames_by_cam)

        # Keep only observations above the OCR confidence threshold.
        valid = [r for r in tracked_results if r["confidence"] >= self.confidence_threshold]
        if not valid:
            return tracked_results

        # Per-camera bundles for one MinIO upload per cam per cycle.
        per_cam: Dict[int, List[Dict[str, Any]]] = {}
        for r in valid:
            per_cam.setdefault(r["cam_id"], []).append(r)

        for cam_id, cam_results in per_cam.items():
            img = frames_by_cam.get(cam_id)
            if img is None:
                continue

            # Annotate and upload (single key for all plates in this frame).
            valid_plates = [(r["ocr"], r["confidence"]) for r in cam_results]
            valid_bboxes = [tuple(r["bbox"]) for r in cam_results]
            annotated = _draw_bboxes_and_text(img.copy(), valid_plates, valid_bboxes)

            date_str = datetime.now().strftime("%Y-%m-%d")
            key = f"cam_{cam_id}/{date_str}/{int(time.time() * 1000)}.jpg"

            # Schedule background upload (non-blocking).
            loop = self._asyncio_loop
            if loop is not None:
                loop.run_in_executor(
                    None, self._background_minio_upload, annotated, key
                )
            else:
                self._background_minio_upload(annotated, key)

            # Register, buffer in the current tumbling window, and broadcast
            # live. Losers are deleted only when the window closes (not here).
            ts = time.time()
            live_rows: List[Dict[str, Any]] = []
            for r in cam_results:
                self.cleaner.register(key, r["cam_id"], r["track_id"])
                self.voting.add(
                    cam_id=r["cam_id"],
                    track_id=r["track_id"],
                    ocr_text=r["ocr"],
                    confidence=r["confidence"],
                    minio_key=key,
                    bbox=r["bbox"],
                    ts=ts,
                )
                live_rows.append(
                    {
                        "cam_id": r["cam_id"],
                        "ocr": r["ocr"],
                        "confidence": r["confidence"],
                        "minio_path": key,
                        "bbox": list(r["bbox"]),
                    }
                )

            # Live broadcast: one payload per cam per frame. No ``is_final``
            # flag → dashboard treats it as a pre-voting / unconfirmed result.
            if live_rows:
                self._dispatch_payload({"results": live_rows})
                logger.info(
                    "[BROADCAST live] cam=%s plates=%d key=%s",
                    cam_id,
                    len(live_rows),
                    key,
                )

            logger.info(
                "[UPLOAD SCHEDULED] cam=%s → %s (plates: %d)",
                cam_id,
                key,
                len(cam_results),
            )

        return tracked_results

    # ── garbage pipeline ──────────────────────────────────────────────────────
    def _process_garbage_pipeline(
        self,
        tracked_results: List[Dict[str, Any]],
        frames_by_cam: Dict[int, np.ndarray],
    ) -> None:
        """Re-attempt OCR on low-confidence plates via KMeans colour toggling.

        For every tracker result whose confidence falls in the half-open interval
        ``[garbage_conf_lower, confidence_threshold)`` (i.e. above 80 % but
        below the main voting threshold):

        1. Extract the plate crop from the original camera frame using the
           bounding box.
        2. Apply :class:`KMeansColorToggler` to produce a high-contrast
           black/white crop.
        3. Run the same TensorRT OCR engine on the toggled crop.
        4. If the re-run confidence exceeds ``garbage_conf_upper`` (> 90 %),
           schedule an async upload of the toggled crop to the *garbage* MinIO
           bucket for human review.
        """
        if self.garbage_store is None or self.tracker is None:
            return

        recognizer = self.tracker.plate_system.plate_recognition

        for r in tracked_results:
            conf = r["confidence"]
            if conf < self.garbage_conf_lower or conf >= self.confidence_threshold:
                continue

            img = frames_by_cam.get(r["cam_id"])
            if img is None:
                continue

            x1, y1, x2, y2 = r["bbox"]
            fh, fw = img.shape[:2]
            x1 = max(0, x1); y1 = max(0, y1)
            x2 = min(fw, x2); y2 = min(fh, y2)
            if x2 <= x1 or y2 <= y1:
                continue

            plate_crop = img[y1:y2, x1:x2].copy()
            toggled_crop = self.toggler.toggle_array(plate_crop)

            try:
                ocr_raw = recognizer.process_images([toggled_crop])
            except Exception as exc:
                logger.error(
                    "[GARBAGE] OCR failed for cam=%s track=%s: %s",
                    r["cam_id"], r["track_id"], exc,
                )
                continue

            if not ocr_raw:
                continue
            entry = ocr_raw[0]
            if not (isinstance(entry, (list, tuple)) and len(entry) >= 2):
                continue

            toggled_text, toggled_conf = str(entry[0]), float(entry[1])

            logger.info(
                "[GARBAGE] cam=%s track=%s orig_conf=%.3f toggled_ocr=%s toggled_conf=%.3f",
                r["cam_id"], r["track_id"], conf, toggled_text, toggled_conf,
            )

            if toggled_conf > self.garbage_conf_upper:
                date_str = datetime.now().strftime("%Y-%m-%d")
                key = (
                    f"cam_{r['cam_id']}/{date_str}/"
                    f"{int(time.time() * 1000)}_{toggled_text}.jpg"
                )
                loop = self._asyncio_loop
                if loop is not None:
                    loop.run_in_executor(
                        None,
                        self._upload_to_garbage,
                        toggled_crop,
                        key,
                        r,
                        toggled_text,
                        toggled_conf,
                    )
                else:
                    self._upload_to_garbage(
                        toggled_crop, key, r, toggled_text, toggled_conf
                    )

    def _upload_to_garbage(
        self,
        img_array: np.ndarray,
        key: str,
        original_result: Dict[str, Any],
        toggled_text: str,
        toggled_conf: float,
    ) -> None:
        """Synchronous garbage-bucket upload (runs in a thread-pool executor)."""
        try:
            ret, buffer = cv2.imencode(".jpg", img_array)
            if not ret:
                logger.error("[GARBAGE] Failed to encode image for key %s", key)
                return
            data_bytes = buffer.tobytes()
            self.garbage_store.client.put_object(
                bucket_name=self.garbage_store.bucket,
                object_name=key,
                data=BytesIO(data_bytes),
                length=len(data_bytes),
                content_type="image/jpeg",
            )
            logger.info(
                "[GARBAGE UPLOAD SUCCESS] cam=%s ocr=%s "
                "(orig_conf=%.3f → toggled_conf=%.3f) key=%s",
                original_result["cam_id"],
                toggled_text,
                original_result["confidence"],
                toggled_conf,
                key,
            )
        except Exception as exc:
            logger.error("[GARBAGE] MinIO upload failed for %s: %s", key, exc)

    # ── metrics ───────────────────────────────────────────────────────────────
    def get_fps_metrics(self) -> Dict[str, Any]:
        out = {"service_running": self.running}
        out.update(self.metrics.snapshot())
        out["dropped_messages_total"] = self.ws.dropped_messages
        out["send_queue_depth"] = self.ws.queue_depth
        if self.voting is not None:
            out["voting"] = self.voting.stats()
        if self.cleaner is not None:
            out["cleaner"] = self.cleaner.stats()
        return out

    # ── upload / download ─────────────────────────────────────────────────────
    def _background_minio_upload(self, img_array: np.ndarray, key: str):
        try:
            ret, buffer = cv2.imencode(".jpg", img_array)
            if not ret:
                logger.error(f"Failed to encode image for background upload {key}")
                return
            data_bytes = buffer.tobytes()
            data_stream = BytesIO(data_bytes)
            self.store.client.put_object(
                bucket_name=self.store.bucket,
                object_name=key,
                data=data_stream,
                length=len(data_bytes),
                content_type="image/jpeg",
            )
            logger.info(f"[UPLOAD SUCCESS background] {key}")
            if self.download_verify:
                self._download_and_save(key)
        except Exception as e:
            logger.error(f"Background MinIO upload failed for {key}: {e}")

    def is_black_frame(self, frame: np.ndarray) -> bool:
        return bool(np.all(frame == 0))

    def _download_and_save(self, key: str):
        response = None
        try:
            response = self.store.client.get_object(self.store.bucket, key)
            data = response.read()
            local_path = os.path.join(self.download_dir, key.replace("/", "_") + ".jpg")
            with open(local_path, "wb") as f:
                f.write(data)
            logger.info(f"[VERIFY] saved {local_path}")
        except Exception as e:
            logger.error(f"Download failed for {key}: {e}")
        finally:
            if response:
                response.close()
                response.release_conn()

    # ── lifecycle ─────────────────────────────────────────────────────────────
    async def start(self, config: UploaderConfig):
        if self.running:
            return {"status": "already_running", "message": "Service is already running"}
        try:
            self.setup(config)
            self.sync.start()
            self._stop_event.clear()
            self.running = True
            self.last_upload_time = time.time() - self.upload_interval
            self.metrics.reset()

            async def _run():
                await self.ws.start(self.host, self.port, self._stop_event)
                self._upload_task = asyncio.create_task(self._upload_loop())
                self._voting_task = asyncio.create_task(self._voting_loop())
                try:
                    await asyncio.Future()
                finally:
                    logger.info("🛑 LicensePlate shutting down…")
                    if self._upload_task is not None:
                        self._upload_task.cancel()
                        try:
                            await self._upload_task
                        except asyncio.CancelledError:
                            pass
                        self._upload_task = None
                    if self._voting_task is not None:
                        self._voting_task.cancel()
                        try:
                            await self._voting_task
                        except asyncio.CancelledError:
                            pass
                        self._voting_task = None
                    await self.ws.stop()

            self._task = asyncio.create_task(_run())
            return {
                "status": "started",
                "message": f"Tracking service started (interval={self.upload_interval}s, "
                f"vote_window={config.vote_window_seconds}s, "
                f"min_obs={config.vote_min_observations})",
                "config": config.model_dump(),
            }
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to start service: {str(e)}")

    async def stop(self):
        if not self.running:
            return {"status": "already_stopped", "message": "Service is already stopped"}
        try:
            self._stop_event.set()
            if self.sync:
                self.sync.stop()
            if self._task and not self._task.done():
                self._task.cancel()
                try:
                    await asyncio.wait_for(self._task, timeout=5)
                except (asyncio.TimeoutError, asyncio.CancelledError):
                    pass
            self.running = False
            return {"status": "stopped", "message": "Tracking service stopped"}
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to stop service: {str(e)}")

    def get_status(self) -> Dict[str, Any]:
        return {
            "running": self.running,
            "upload_interval": self.upload_interval,
            "last_upload_time": self.last_upload_time,
            "config_path": self.config_path,
            "download_verify": self.download_verify,
            "download_dir": self.download_dir,
            "confidence_threshold": self.confidence_threshold,
        }

    async def run(self, config: UploaderConfig = None):
        if config is None:
            config = UploaderConfig()
        await self.start(config)
        if self._task:
            await self._task


if __name__ == "__main__":
    service = LicensePlateServer()
    try:
        asyncio.run(service.run())
    except KeyboardInterrupt:
        logger.info("Shutting down via Ctrl+C...")
        asyncio.run(service.stop())
    except Exception as e:
        logger.error(f"Startup failed: {e}")
