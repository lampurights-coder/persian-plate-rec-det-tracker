import asyncio
import io
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import cv2
import msgpack
import msgpack_numpy as m
import numpy as np
import websockets
from minio import Minio
import yaml
from PIL import Image

# from src.flicker import Flicker
m.patch()  # allow msgpack to handle NumPy arrays

# --- Configuration ---
with open("./configs/config.yaml", "r") as f:
    config = yaml.safe_load(f)
MINIO_ENDPOINT = config["endpoint"]
MINIO_ACCESS_KEY = os.environ.get("MINIO_ACCESS_KEY", "minioadmin")
MINIO_SECRET_KEY = os.environ.get("MINIO_SECRET_KEY", "minioadmin")
MINIO_SECURE = os.environ.get("MINIO_SECURE", "false").lower() in ("1", "true", "yes")
MINIO_BUCKET = os.environ.get("MINIO_BUCKET", "detector-frames")

HOST = os.environ.get("DASH_HOST", "0.0.0.0")
PORT = int(os.environ.get("DASH_PORT", "8075"))

INCLUDE_FACE_CROPS = True
FACE_CROP_PADDING = 5

# Display scale factor (0.5 = half size)
DISPLAY_SCALE = 0.5

# Drawing settings
FACE_COLOR = (0, 255, 0)  # green
BODY_COLOR = (255, 255, 0)  # cyan
NEW_COLOR = (0, 255, 255)
THICKNESS = 2
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.5
TEXT_THICKNESS = 1

# --- MinIO client ---
minio_client = Minio(
    endpoint=MINIO_ENDPOINT,
    access_key=MINIO_ACCESS_KEY,
    secret_key=MINIO_SECRET_KEY,
    secure=MINIO_SECURE,
)


async def fetch_image_from_minio(object_path: str) -> bytes:
    """
    Fetch an object from MinIO and return raw bytes.
    Expects object_path like "camid/path/to/file.jpg" or "/camid/path/..."
    """
    obj = object_path.lstrip("/")

    def _get_bytes():
        response = minio_client.get_object(MINIO_BUCKET, obj)
        try:
            data = response.read()
        finally:
            response.close()
            response.release_conn()
        return data

    return await asyncio.to_thread(_get_bytes)


def pil_image_from_bytes(b: bytes) -> Image.Image:
    im = Image.open(io.BytesIO(b))
    if im.mode != "RGB":
        im = im.convert("RGB")
    return im


def crop_bbox(img: Image.Image, bbox, padding=0):
    """Crop a PIL Image with padding; bbox is (x1,y1,x2,y2)"""
    x1, y1, x2, y2 = map(int, bbox)
    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(img.width, x2 + padding)
    y2 = min(img.height, y2 + padding)
    if x2 <= x1 or y2 <= y1:
        return None
    return img.crop((x1, y1, x2, y2))


def _safe_int_bbox(bbox) -> Optional[Tuple[int, int, int, int]]:
    """
    Convert bbox-like (list/tuple/np.array) to a safe int tuple (x1,y1,x2,y2)
    Return None if bbox is invalid.
    """
    if bbox is None:
        return None
    try:
        # handle numpy arrays and lists
        arr = list(bbox)
        if len(arr) >= 4:
            x1, y1, x2, y2 = [int(v) for v in arr[:4]]
            if x2 <= x1 or y2 <= y1:
                return None
            return x1, y1, x2, y2
    except Exception:
        return None
    return None


def _draw_label(img, text: str, org: Tuple[int, int], bg_color: Tuple[int, int, int]):
    (tw, th), baseline = cv2.getTextSize(text, FONT, FONT_SCALE, TEXT_THICKNESS)
    x, y = org
    # prefer drawing the label above the bbox top-left if there is room
    top = y - th - baseline - 3
    if top < 0:
        top = y + th + baseline + 3
    left = x
    # rectangle background and text
    cv2.rectangle(img, (left - 2, top - 2), (left + tw + 2, top + th + 2), bg_color, -1)
    cv2.putText(
        img,
        text,
        (left, top + th),
        FONT,
        FONT_SCALE,
        (0, 0, 0),
        TEXT_THICKNESS,
        lineType=cv2.LINE_AA,
    )


def _draw_bbox(
    img,
    bbox: Tuple[int, int, int, int],
    color: Tuple[int, int, int],
    label: Optional[str] = None,
):
    x1, y1, x2, y2 = bbox
    cv2.rectangle(img, (x1, y1), (x2, y2), color, THICKNESS)
    if label:
        _draw_label(img, label, (x1, y1), color)


def parse_cam_id_from_path(path: str) -> Optional[int]:
    """
    Try to parse camera id as the leading directory number from the path.
    e.g. "11/2025_08_25_..." -> 11
    """
    try:
        part = path.strip().lstrip("/").split("/", 1)[0]
        return int(part)
    except Exception:
        return None


def annotate_frame(cv_img: np.ndarray, entries: List[Dict[str, Any]]) -> np.ndarray:
    """
    Annotate a single cv2 image (BGR numpy array) with face/body boxes and labels.
    Labels include tracker id and face id when available.
    """
    for e in entries:
        face_bbox = _safe_int_bbox(e.get("face_bbox"))
        body_bbox = _safe_int_bbox(e.get("body_bbox"))
        tracker_id = e.get("tracker_id")
        face_id = e.get("face_id")
        is_new = e.get("is_new")

        lbl_bits = []
        if tracker_id is not None and tracker_id != -1:
            lbl_bits.append(f"trk:{tracker_id}")
        if face_id is not None and face_id != -1:
            lbl_bits.append(f"fid:{face_id}")
        label_suffix = f" ({', '.join(lbl_bits)})" if lbl_bits else ""

        if body_bbox and not is_new:
            _draw_bbox(cv_img, body_bbox, BODY_COLOR, "BODY" + label_suffix)
        elif body_bbox and is_new:
            _draw_bbox(cv_img, body_bbox, NEW_COLOR, "BODY" + label_suffix)
        if face_bbox and not is_new:
            _draw_bbox(cv_img, face_bbox, FACE_COLOR, "FACE" + label_suffix)
        elif face_bbox and is_new:
            _draw_bbox(cv_img, face_bbox, NEW_COLOR, "FACE" + label_suffix)
    return cv_img


async def process_report_and_get_images(report_msg: dict):
    """
    Main processing:
    - If no valid image paths -> print report and return a minimal ack dict
    - Otherwise fetch images, annotate them, optionally create face crops,
      and return a response with images and face_crops.
    Response format:
      {"images": [{"path": ..., "bytes": ...}, ...],
       "face_crops": [{"cam_id":..., "tracker_id":..., "face_id":..., "bbox": [...], "bytes": ...}, ...]}
    """
    response = {"images": [], "face_crops": []}
    image_paths: List[str] = report_msg.get("frames") or []
    report_entries: List[Dict[str, Any]] = report_msg.get("report") or []

    # quick check: if image_paths is empty or all blank strings -> only print the report and return
    valid_paths = [image_paths[p] for p in image_paths if p and str(p).strip()]
    if not valid_paths:
        # Convert numpy arrays in report to lists for prettier print
        def serializable_entry(e):
            out = {}
            for k, v in e.items():
                if isinstance(v, (np.ndarray,)):
                    out[k] = list(map(int, list(v)))
                else:
                    out[k] = v
            return out

        printable_report = [serializable_entry(e) for e in report_entries]
        print(
            "Received report (no image paths provided) -> printing and returning ack:"
        )
        print({"report": printable_report, "image_paths": image_paths})
        # return a small ack that indicates no images were processed
        return {
            "only_printed_report": True,
            "report": printable_report,
            "frames": image_paths,
        }

    # Group entries by cam
    entries_by_cam: Dict[int, List[Dict[str, Any]]] = {}
    for e in report_entries:
        cam_id = e.get("cam_id")
        if cam_id is not None:
            entries_by_cam.setdefault(cam_id, []).append(e)

    # track if we actually showed windows (so we can call destroyAllWindows safely)
    # windows_created = False

    for img_path in valid_paths:
        try:
            img_bytes = await fetch_image_from_minio(img_path)
        except Exception as ex:
            # skip image if fetch failed but continue processing other images
            print(f"[Warning] Failed to fetch {img_path}: {ex}", file=sys.stderr)
            continue

        pil_img = pil_image_from_bytes(img_bytes)
        cv_img = np.array(pil_img)[:, :, ::-1].copy()  # RGB->BGR for OpenCV

        cam_id = parse_cam_id_from_path(img_path)
        cam_entries = entries_by_cam.get(cam_id, [])

        # annotate
        cv_img_annot = annotate_frame(cv_img, cam_entries)

        # optional display scale
        if DISPLAY_SCALE != 1.0:
            cv_img_annot = cv2.resize(
                cv_img_annot, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE
            )

        # show window (attempt; in headless env this may fail silently)
        try:
            win_name = f"Camera {cam_id}" if cam_id is not None else "Camera"
            cv2.imshow(win_name, cv_img_annot)
            cv2.waitKey(1)
            # windows_created = True
        except Exception:
            # in case cv2 can't create windows (headless), continue quietly
            pass

        response["images"].append({"path": img_path, "bytes": img_bytes})

        # generate face crops if requested
        if INCLUDE_FACE_CROPS and cam_entries:
            for e in cam_entries:
                face_bbox = _safe_int_bbox(e.get("face_bbox"))
                if face_bbox is None:
                    continue
                crop = crop_bbox(pil_img, face_bbox, padding=FACE_CROP_PADDING)
                if crop is None:
                    continue
                buf = io.BytesIO()
                crop.save(buf, format="JPEG", quality=85)
                crop_bytes = buf.getvalue()
                response["face_crops"].append(
                    {
                        "cam_id": e.get("cam_id"),
                        "tracker_id": e.get("tracker_id"),
                        "face_id": e.get("face_id"),
                        "bbox": list(face_bbox),
                        "bytes": crop_bytes,
                    }
                )

    # If we created cv windows, don't destroy them here; caller/loop will continue showing frames.
    # But return the response so handler can pack and send it back.
    return response


async def handler(ws):
    """
    WebSocket handler:
    - receives msgpack binary messages
    - if message contains 'report' or 'image_paths' -> process and send packed response
    """
    async for raw in ws:
        try:
            # unpack message (support numpy arrays via msgpack_numpy patch)
            data = msgpack.unpackb(raw, raw=False)
            # processor = Flicker()
            # data['report'] = processor.process(data.get('report', []))
            print(data)
            if isinstance(data, dict) and ("report" in data or "image_paths" in data):

                resp = await process_report_and_get_images(data)

                # Prepare images list for packing: convert 'bytes' fields to binary values.
                packed_images = []
                for item in resp.get("images", []):
                    packed_images.append({"path": item["path"], "data": item["bytes"]})

                # Prepare face_crops: keep metadata and raw bytes
                packed_crops = []
                for c in resp.get("face_crops", []):
                    packed_crops.append(
                        {
                            "cam_id": c.get("cam_id"),
                            "tracker_id": c.get("tracker_id"),
                            "face_id": c.get("face_id"),
                            "bbox": c.get("bbox"),
                            "data": c.get("bytes"),
                        }
                    )

                to_send = {
                    "only_images": True if packed_images else False,
                    "images": packed_images,
                    "face_crops": packed_crops,
                }
                packed = msgpack.packb(to_send, use_bin_type=True)
                await ws.send(packed)
            else:
                # if it's not the expected message format, send a helpful error
                await ws.send(
                    msgpack.packb(
                        {"error": "expected dict with 'report' or 'image_paths'"},
                        use_bin_type=True,
                    )
                )
        except Exception as e:
            # send back the exception string to client (useful for debugging)
            try:
                await ws.send(msgpack.packb({"error": str(e)}, use_bin_type=True))
            except Exception:
                # if sending fails, just print to server stderr
                print("Failed to send error to client:", e, file=sys.stderr)


async def main():
    print(f"[Dashboard] Starting server on ws://{HOST}:{PORT}")
    async with websockets.serve(handler, HOST, PORT, max_size=40 * 1024 * 1024):
        await asyncio.Future()  # run forever


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Shutting down (KeyboardInterrupt)")
    finally:
        # Destroy any opencv windows if the process created them
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
