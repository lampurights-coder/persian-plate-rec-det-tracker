![Logo](SPA.png)
# Multi-Camera License Plate Recognition

FastAPI service for synchronized multi-camera license plate detection and OCR, with MinIO image storage, **tumbling-window majority voting**, and WebSocket result streaming. The GPU pipeline uses **Ultralytics YOLO** (TensorRT) for detection and **RobustScanner** (TensorRT) for recognition.

## What It Does

- Reads multiple RTSP or video sources from `configs/config.yaml`
- Synchronizes frames across cameras (`src/frame_gather.py`)
- Detects plates with YOLO TensorRT (`src/detector_yolo.py`, `models/best.engine`)
- Recognizes plate text with RobustScanner TensorRT (`src/recognizer_gpu.py`, `models/rb_scaner_fp16.engine`)
- **Tracks** every plate across frames with BotSort (`src/tracker.py`) — each detection gets a stable `(cam_id, track_id)`
- **Votes** per track in **independent tumbling time windows** (`src/voting.py`) — e.g. every 1 second, count OCR strings in that window only, delete frames that disagree with the majority
- **Reference-counts MinIO objects** (`src/minio_cleaner.py`) — never deletes a frame another track still needs
- **Broadcasts live** detections to the dashboard on every frame, plus **`is_final: true`** when a window closes with a clear majority
- Exposes processing FPS / voting / cleaner metrics via REST (`GET /fps`)

## Architecture

```
RTSP / video sources
        │
        ▼
  FrameSynchronizer  (src/frame_gather.py)
        │  list of (numpy_bgr, cam_id)
        ▼
  PlateTracker.process()  (src/tracker.py)
        ├── per-cam YOLO detect
        ├── per-cam RobustScanner OCR
        └── BotSort.update()
        │  [{cam_id, track_id, ocr, confidence, bbox}, …]
        ▼
  LicensePlateServer  (src/aysnc_server.py)
        ├── filter: confidence ≥ threshold (default 0.94)
        ├── annotate + upload frame → MinIO  (one key / cam / cycle)
        ├── cleaner.register(key, cam, track)  (per observation)
        ├── voting.add(cam, track, ocr, conf, key, bbox, ts)
        │       └── buffer in current tumbling window for that track
        ├── live broadcast → dashboard  (every detection, no is_final)
        │
        ├──▶ voting loop (every 0.5 s):
        │       voting.collect_finalized()
        │           close windows whose interval has ended
        │
        └──▶ when a window closes (also on first frame of next window):
                ┌─ majority → delete losers from MinIO
                │             mark_winner + release winners
                │             broadcast is_final: true
                ├─ tie      → keep all frames, no is_final
                └─ too few / idle  → on_drop → release refs, keep MinIO

        MsgPack queue → WebSocketManager (src/websocket_manager.py)
                ├── dashboard_ws (config)
                └── local ws://0.0.0.0:9101
```

Processing runs off the asyncio event loop (`asyncio.to_thread` for sync + tracker) so `/stop` stays responsive. Outbound WebSocket sends use a bounded queue so a slow dashboard cannot stall inference.

### Module layout

| Module | Role |
|--------|------|
| `plate_server.py` | FastAPI REST API |
| `src/aysnc_server.py` | `LicensePlateServer` — orchestrates tracker, voting, MinIO, WebSocket |
| `src/tracker.py` | `PlateTracker` — multi-camera detect + OCR + BotSort |
| `src/voting.py` | `PlateVotingAggregator` — tumbling-window majority vote |
| `src/minio_cleaner.py` | `MinioCleaner` — reference-counted MinIO deletion |
| `src/websocket_manager.py` | `WebSocketManager` — MsgPack send queue + dashboard relay |
| `src/fps_metrics.py` | `FPSMetrics` — sliding-window processing throughput |
| `src/frame_gather.py` | `FrameSynchronizer` — multi-camera capture |
| `src/minio_uplaoder.py` | `MinioFrameStore` — MinIO client wrapper |

Legacy CPU/OpenVINO paths (`src/run_yolo.py`, `src/recognizer.py`) remain in the repo but are not used by the main service.

## Tumbling-window voting

Each `(cam_id, track_id)` is voted in **non-overlapping** time buckets of length `vote_window_seconds` (configured via `POST /start`). An observation's timestamp decides which bucket it belongs to:

```
window_index = floor(ts / vote_window_seconds)
```

**Example** with `vote_window_seconds = 1.0` at 5 fps:

| Window | Time range | Frames | Majority | Action |
|--------|------------|--------|----------|--------|
| 0 | 0.0 – 1.0 s | A, A, A, B, B | A (3/5) | Delete 2 B frames |
| 1 | 1.0 – 2.0 s | A, B, B, B, C | B (3/5) | Delete A and C frames |
| 2 | 2.0 – 3.0 s | C, C, C, C, A | C (4/5) | Delete A frame |

Key rules:

- **No carry-over** — frames from window N are never included in window N+1
- **Tracker `track_id` is preserved** — voting groups observations for the same physical plate inside each window
- **Window closes** when the global clock moves to the next bucket, or when the first frame of the next window arrives for that track
- **Losers deleted immediately** from MinIO when the window closes
- **Winners protected** via `mark_winner` so reference counting does not remove them
- **Tie** (e.g. 2A vs 2B) — no deletion, no `is_final` broadcast
- **Too few observations** (< `vote_min_observations`) — window dropped; frames **stay in MinIO** (`on_drop` only releases cleaner refs)

### Why deletion is reference-counted

One MinIO key (one annotated JPEG per camera per cycle) can contain plates from **several** `(cam_id, track_id)` identities. If track X loses its vote but track Y in the same frame wins, the frame must stay. `MinioCleaner` holds per-key reference sets and a winner-protection set; `request_delete` only disposes of the object when no other track still references the key and the key was never `mark_winner`'d.

Set **`cleanup_minio`** in `configs/config.yaml`:

- **`true`** (default) — losers are **removed** from MinIO (`remove_object`).
- **`false`** — losers are **renamed** only (`cam_…/123.jpg` → `cam_…/123_deleted.jpg`); reference-count rules are unchanged.

## WebSocket payloads

### Live (every detection)

Sent as soon as a frame passes the confidence threshold. No `is_final` flag.

```json
{
  "results": [
    {
      "cam_id": 11,
      "ocr": "91e42120",
      "confidence": 0.9995,
      "minio_path": "cam_11/2026-05-19/1779177501742.jpg",
      "bbox": [1358, 527, 1674, 618]
    }
  ]
}
```

### Final (window closed with majority)

Sent once per completed tumbling window per track when a clear majority exists.

```json
{
  "is_final": true,
  "results": [
    {
      "cam_id": 11,
      "ocr": "91e42120",
      "confidence": 0.989,
      "minio_path": "cam_11/2026-05-19/1779174623898.jpg",
      "bbox": [1355, 647, 1668, 729]
    }
  ]
}
```

Each new window is independent — the dashboard may receive a different `ocr` in the next `is_final` message.

### Where messages are sent

| Destination | URL | Format |
|-------------|-----|--------|
| External dashboard | `dashboard_ws` from config (e.g. `ws://192.168.7.119:8075`) | MsgPack |
| Local broadcast | `ws://<host>:9101` | MsgPack |
| FastAPI in-process | `ws://<host>:8003/ws/dashboard` | Text (keep-alive) |

## Requirements

### Hardware

- **NVIDIA GPU** with CUDA (TensorRT inference)
- Linux recommended for OpenCV and RTSP capture

### Software

- Python 3.10+
- TensorRT, CuPy, Ultralytics, OpenCV
- Model files (place under `models/`):
  - `models/best.engine` — YOLO plate detector (TensorRT)
  - `models/rb_scaner_fp16.engine` — RobustScanner OCR (TensorRT)
- Dictionary: `dictionary_plate/dict90.txt`

### Python dependencies

```bash
pip install -r requirements.txt
pip install torch torchvision
pip install cupy-cuda12x   # match your CUDA version
pip install msgpack websockets
```

The Docker image (`nvcr.io/nvidia/tensorrt:24.08-py3`) installs FastAPI, Ultralytics, MinIO, CuPy, and related packages at build time.

## Local run

1. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install msgpack websockets cupy-cuda12x
```

2. Put TensorRT engine files in `models/`.

3. Edit `configs/config.yaml` (camera URLs, bucket, dashboard WebSocket).

4. Start MinIO (or use Docker Compose).

5. Run the API server:

```bash
python plate_server.py
```

Server listens on **`http://0.0.0.0:8003`**.

## Docker run

```bash
docker compose up --build
```

| Service | URL |
|---------|-----|
| API | http://localhost:8003 |
| Swagger UI | http://localhost:8003/docs |
| Dashboard (static) | http://localhost:8003/dashboard |
| MinIO API | http://localhost:9000 |
| MinIO console | http://localhost:9001 |

The app container waits for MinIO on port **9000** (`scripts/wait-for-minio.sh`), then starts `python -m plate_server`. Config is mounted from `./configs`.

**Note:** `docker-compose.yml` sets `MINIO_ENDPOINT=minio:9001` for the app env, but object uploads in code use **`minio:9000`** (S3 API). The console is on 9001; use 9000 for storage API.

## Configuration

Main file: `configs/config.yaml`.

```yaml
rtsp_urls:
  - id: 11
    url: rtsp://user:pass@192.168.x.x:554/stream
  - id: 12
    url: /path/to/video.mp4

log_level: INFO
bucket: detector-frames
dashboard_ws: ws://192.168.7.119:8075
```

| Field | Purpose |
|-------|---------|
| `rtsp_urls` | Camera `id` and source URL (RTSP or file path) |
| `log_level` | `DEBUG`, `INFO`, `WARNING`, `ERROR` |
| `bucket` | MinIO bucket for annotated frames |
| `dashboard_ws` | External dashboard WebSocket URL for forwarded results |

Runtime tuning (interval, voting, thresholds) is set via `POST /start` (`UploaderConfig`), not the YAML file.

MinIO connection in `LicensePlateServer.setup()` is hardcoded to `minio:9000` with `minioadmin` / `minioadmin` (Docker service name). Only `bucket` comes from YAML.

## API reference

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/config` | Create or replace config (JSON or YAML). Fails if service is running. |
| `PUT` | `/config` | Same as `POST /config` |
| `POST` | `/start` | Start frame sync, processing, and WebSocket server |
| `POST` | `/stop` | Stop processing and release resources |
| `GET` | `/health` | Health check and `service_running` flag |
| `GET` | `/get-config` | Loaded YAML config and runtime settings |
| `GET` | `/fps` | Processing throughput + voting + cleaner metrics |
| `GET` | `/docs` | Swagger UI (custom static bundle) |
| `WS` | `/ws/dashboard` | In-process dashboard WebSocket |

### `POST /start` body (`UploaderConfig`)

```json
{
  "upload_interval": 0.1,
  "download_verify": false,
  "download_dir": "downloaded",
  "target_width": 640,
  "confidence_threshold": 0.94,
  "vote_window_seconds": 1.0,
  "vote_min_observations": 2,
  "plate_class_id": 30,
  "detect_conf_thresh": 0.2,
  "strip_height": 50,
  "reid_weights_path": "osnet_x0_25_msmt17.pt"
}
```

| Field | Default | Purpose |
|-------|---------|---------|
| `upload_interval` | `0.1` | Minimum seconds between processing batches (~10 cycles/s at default) |
| `confidence_threshold` | `0.94` | OCR confidence required to enter voting and live broadcast |
| `vote_window_seconds` | `3.0` | **Tumbling window duration** in seconds (use `1.0` for 1-second buckets) |
| `vote_min_observations` | `2` | Minimum frames in a window before a majority can be declared |
| `detect_conf_thresh` | `0.2` | YOLO detection confidence (passed to `PlateTracker`) |
| `plate_class_id` | `30` | YOLO class id treated as a plate |
| `strip_height` | `50` | Vertical gap (px) between cameras when stacking for the tracker |
| `reid_weights_path` | `osnet_x0_25_msmt17.pt` | API compatibility; BotSort runs with `with_reid=False` |
| `download_verify` | `false` | Re-download uploaded objects to `download_dir` for verification |

At 5 fps with `vote_window_seconds: 1.0` you typically get ~5 observations per window per track — enough for a stable majority vote.

### `GET /fps` response

```json
{
  "service_running": true,
  "window_seconds": 10.0,
  "processing_fps_window": 8.4,
  "processing_fps_average": 7.2,
  "processed_batches_total": 1200,
  "processed_frames_total": 2400,
  "processed_batches_with_results_total": 45,
  "last_processed_at": 1778585650.47,
  "dropped_messages_total": 0,
  "send_queue_depth": 0,
  "voting": {
    "active_tracks": 2,
    "buffered_observations": 8,
    "window_duration_seconds": 1.0,
    "min_observations": 2,
    "open_windows": {"cam11_track1": 42}
  },
  "cleaner": {
    "tracked_keys": 5,
    "protected_keys": 12,
    "deleted_total": 4,
    "suppressed_total": 7
  }
}
```

`dropped_messages_total` increases when the dashboard cannot keep up with the outbound queue. `cleaner.deleted_total` counts losing frames removed from MinIO; `suppressed_total` counts deletes withheld because another track still held the key.

## Quick start (curl)

Write config (service must be stopped):

```bash
curl -X POST http://localhost:8003/config \
  -H "Content-Type: application/json" \
  -d @- <<'EOF'
{
  "rtsp_urls": [
    { "id": 11, "url": "rtsp://admin:pass@192.168.7.108:554/cam/realmonitor?channel=1&subtype=0" },
    { "id": 12, "url": "rtsp://admin:pass@192.168.7.102:554/stream0" }
  ],
  "log_level": "INFO",
  "bucket": "detector-frames",
  "dashboard_ws": "ws://192.168.7.119:8075"
}
EOF
```

Start processing (1-second tumbling windows, ~10 batches/s):

```bash
curl -X POST http://localhost:8003/start \
  -H "Content-Type: application/json" \
  -d '{
    "upload_interval": 0.1,
    "vote_window_seconds": 1.0,
    "vote_min_observations": 2,
    "confidence_threshold": 0.94
  }'
```

Check metrics:

```bash
curl http://localhost:8003/fps
```

Stop:

```bash
curl -X POST http://localhost:8003/stop
```

See `curl.txt` for a ready-made config example.

## Output and artifacts

| Location | When |
|----------|------|
| MinIO `cam_<id>/<date>/<timestamp>.jpg` | Plate detected above confidence threshold |
| `downloaded/` | Optional verify downloads (`download_verify: true`) |
| `output_dir` in config | Optional tiled sync snapshots from `FrameSynchronizer` |

## Additional docs

| File | Contents |
|------|----------|
| `ASYNC_SERVER.md` | `LicensePlateServer` orchestration and pipeline |
| `DOCKER_TRACKER.md` | Standalone tracker docker run guide |

## Troubleshooting

| Issue | What to check |
|-------|----------------|
| Service won't start | `models/best.engine` and `models/rb_scaner_fp16.engine` exist; GPU drivers and TensorRT; camera URLs reachable |
| No `is_final` messages | `vote_window_seconds` may be too long; wait for the window to close; check for ties in logs (`TIE — keeping all frames`) |
| Too many live messages, few finals | Expected — live fires every detection; `is_final` only once per window per track with a majority |
| Processing freezes | Slow dashboard WebSocket — watch `dropped_messages_total` on `/fps` |
| TensorRT batch errors | OCR engine is batch-size 1; check logs for `Static dimension mismatch` |
| No detections | Lower `detect_conf_thresh`; confirm frames are not all-black placeholders |
| MinIO upload fails | Bucket exists; app can reach `minio:9000` inside Docker network |

## Known caveats

- Source filename typo is intentional: `src/aysnc_server.py`.
- MinIO credentials and endpoint are hardcoded in `aysnc_server.py` for Docker (`minio:9000`); only `bucket` is taken from YAML.
- Swagger is served from bundled static files at `/docs`, not the default FastAPI URL.
- `docker-compose.yml` `MINIO_ENDPOINT=minio:9001` does not match the S3 API port used in code (`9000`).
