# Async server (`src/aysnc_server.py`)

This document describes **`LicensePlateServer`**: the core asyncio processing engine for multi-camera license-plate detection, tracking, tumbling-window voting, MinIO uploads, and WebSocket result delivery.

**Source:** [`src/aysnc_server.py`](../src/aysnc_server.py)  
**Note:** The filename uses a typo (`aysnc` instead of `async`).

The HTTP control plane lives in [`plate_server.py`](../plate_server.py) (`POST /start`, `POST /stop`, `GET /fps`, etc.).

---

## Table of contents

1. [Purpose](#purpose)
2. [How it fits in the pipeline](#how-it-fits-in-the-pipeline)
3. [Architecture diagrams](#architecture-diagrams)
4. [Configuration](#configuration)
5. [`UploaderConfig`](#uploaderconfig)
6. [Lifecycle](#lifecycle)
7. [Background loops](#background-loops)
8. [Processing pipeline](#processing-pipeline)
9. [Voting callbacks](#voting-callbacks)
10. [WebSocket output](#websocket-output)
11. [Metrics and observability](#metrics-and-observability)
12. [Public API](#public-api)
13. [HTTP integration](#http-integration)
14. [Operational notes](#operational-notes)
15. [Related files](#related-files)

---

## Purpose

**`LicensePlateServer`** orchestrates the full plate-recognition pipeline:

- Pull **time-synchronized frames** from every RTSP camera (`FrameSynchronizer`).
- Run **detection, tracking, and OCR** on all cameras in one batch (`PlateTracker`).
- **Filter** observations below an OCR confidence threshold.
- **Annotate and upload** one JPEG per camera per cycle to MinIO; register each object with every plate on that frame.
- **Buffer observations** in tumbling time windows per `(cam_id, track_id)` (`PlateVotingAggregator`).
- On window close with a clear majority: **protect winner frames**, **delete losers** (`MinioCleaner`), and **broadcast final results**.
- Emit **live** (pre-vote) and **final** (`is_final: true`) payloads over WebSocket via `WebSocketManager`.

WebSocket I/O, FPS counters, voting logic, and MinIO cleanup are delegated to dedicated modules; this file wires them together and runs the asyncio supervisor.

---

## How it fits in the pipeline

| Component | Module | Role in server |
|-----------|--------|----------------|
| Frame capture + sync | `src/frame_gather.py` | `FrameSynchronizer` — RTSP threads, `get_synchronized()` |
| Detection / track / OCR | `src/tracker.py` | `PlateTracker.process()` |
| Tumbling-window vote | `src/voting.py` | `PlateVotingAggregator.add()` / `collect_finalized()` |
| MinIO upload | `src/minio_uplaoder.py` | `MinioFrameStore` client |
| Reference-counted cleanup | `src/minio_cleaner.py` | `register`, `mark_winner`, `request_delete`, `release` |
| WebSocket delivery | `src/websocket_manager.py` | Local server `:9101`, optional external `dashboard_ws` relay |
| Throughput metrics | `src/fps_metrics.py` | Sliding-window FPS + batch counters |

```mermaid
flowchart TB
    subgraph HTTP["plate_server.py :8003"]
        START["POST /start"]
        STOP["POST /stop"]
        FPS["GET /fps"]
        CFG["POST /config"]
    end

    subgraph LPS["LicensePlateServer"]
        SETUP["setup()"]
        UL["_upload_loop"]
        VL["_voting_loop"]
        WS["WebSocketManager"]
    end

    subgraph Threads["Worker threads / pool"]
        FG["FrameSynchronizer\nget_synchronized()"]
        TR["PlateTracker.process\n(GPU detect/OCR)"]
        VOTE["PlateVotingAggregator\ncollect_finalized()"]
        MINIO["MinIO put_object\n(run_in_executor)"]
    end

    subgraph Storage["MinIO"]
        BUCKET["cam_{id}/{date}/{ts}.jpg"]
    end

    CFG --> SETUP
    START --> SETUP
    SETUP --> FG
    SETUP --> TR
    SETUP --> VOTE
    UL --> FG
    UL --> TR
    TR --> MINIO
    MINIO --> BUCKET
    TR --> VOTE
    VL --> VOTE
    VOTE --> CLEAN["MinioCleaner"]
    VOTE --> WS
    WS --> LOCAL["ws://host:9101"]
    WS --> DASH["dashboard_ws"]
    FPS --> LPS
    STOP --> LPS
```

---

## Architecture diagrams

### Startup sequence

```mermaid
sequenceDiagram
    participant API as plate_server /start
    participant LPS as LicensePlateServer
    participant Sync as FrameSynchronizer
    participant WM as WebSocketManager

    API->>LPS: start(UploaderConfig)
    LPS->>LPS: setup(config)
    LPS->>Sync: start()
    LPS->>LPS: running = True
    LPS->>LPS: create_task(_run())
    LPS-->>API: status: started

    Note over LPS,WM: _run() runs concurrently
    LPS->>WM: await ws.start(host, port, stop_event)
    LPS->>LPS: create_task(_upload_loop)
    LPS->>LPS: create_task(_voting_loop)
    LPS->>LPS: await Future() until stop
```

### One processing cycle

```mermaid
sequenceDiagram
    participant UL as _upload_loop
    participant Sync as FrameSynchronizer
    participant TR as PlateTracker
    participant Store as MinIO
    participant V as PlateVotingAggregator
    participant WM as WebSocketManager

    UL->>Sync: get_synchronized() [to_thread]
    Sync-->>UL: [(frame, cam_id), ...]
    UL->>UL: skip black frames, rate-limit by upload_interval
    UL->>TR: process(frames) [to_thread]
    TR-->>UL: [{cam_id, track_id, ocr, confidence, bbox}, ...]
    loop per camera with valid plates
        UL->>UL: annotate frame, build MinIO key
        UL->>Store: background JPEG upload
        UL->>V: add() per plate observation
        UL->>WM: live payload (no is_final)
    end
```

---

## Configuration

Settings come from two places:

| Source | When read | Contents |
|--------|-----------|----------|
| `./configs/config.yaml` | `__init__`, `setup()`, and after `POST /config` | `rtsp_urls`, MinIO credentials, `bucket`, `dashboard_ws`, `log_level`, `cleanup_minio`, etc. |
| `UploaderConfig` (request body) | `POST /start` | Runtime knobs: intervals, voting thresholds, tracker params |

Required YAML keys for `setup()`:

| Key | Used for |
|-----|----------|
| `endpoint`, `access_key`, `secret_key`, `bucket` | MinIO client |
| `rtsp_urls` | Camera IDs passed to `PlateTracker` |
| `dashboard_ws` | Optional external WebSocket relay (may be absent) |
| `cleanup_minio` | Parsed by `parse_cleanup_minio()` — delete vs rename losers |

Example [`configs/config.yaml`](../configs/config.yaml):

```yaml
rtsp_urls:
  - id: 11
    url: rtsp://...
log_level: INFO
endpoint: 0.0.0.0:9003
access_key: minioadmin
secret_key: minioadmin
bucket: detector-frames
dashboard_ws: ws://192.168.7.119:8075
cleanup_minio: false
```

Write config via HTTP while the service is **stopped**:

```bash
curl -X POST http://localhost:8003/config \
  -H "Content-Type: application/json" \
  -d @configs/config.yaml
```

---

## `UploaderConfig`

Pydantic model for the `POST /start` body. Defaults are defined in code:

| Field | Default | Meaning |
|-------|---------|---------|
| `upload_interval` | `0.1` | Minimum seconds between processing batches |
| `download_verify` | `false` | Re-download each upload to `download_dir` for debugging |
| `download_dir` | `"downloaded"` | Local folder when verify is enabled |
| `target_width` | `640` | Reserved for future resize |
| `vote_window_seconds` | `3.0` | Tumbling window length (see [`VOTING.md`](VOTING.md)) |
| `vote_min_observations` | `2` | Minimum OCR hits per window or buffer is dropped |
| `confidence_threshold` | `0.94` | OCR confidence required to enter voting / upload |
| `plate_class_id` | `30` | YOLO class id for license plates |
| `detect_conf_thresh` | `0.2` | YOLO detection threshold |
| `strip_height` | `50` | Pixel gap between cameras in stacked tracker input |
| `reid_weights_path` | `osnet_x0_25_msmt17.pt` | ReID weights path for tracker |

---

## Lifecycle

### Construction (`__init__`)

- Sets host/port (`0.0.0.0:9101`), model paths, and loads a YAML snippet for log level and `dashboard_ws`.
- Creates `WebSocketManager(queue_maxsize=64)` and `FPSMetrics(window_seconds=10.0)`.
- Processing components (`sync`, `store`, `tracker`, `voting`, etc.) remain `None` until `setup()`.

### `setup(config: UploaderConfig)`

Wires all dependencies:

1. Copy runtime fields from `UploaderConfig`.
2. Reload YAML; refresh `ws.dashboard_ws_url`.
3. `FrameSynchronizer(config_path)`.
4. `MinioFrameStore` from YAML credentials.
5. `MinioCleaner` with `cleanup_minio` policy.
6. `PlateTracker` with camera IDs from `rtsp_urls`.
7. `PlateVotingAggregator` with callbacks `_on_vote_finalized` and `_on_track_dropped`.

Raises `ValueError` if a required MinIO key is missing.

### `start(config)` → async supervisor

1. Return `already_running` if `self.running`.
2. Call `setup(config)`, `sync.start()`, clear stop event, set `running = True`, reset metrics.
3. Spawn `_run()` as `self._task`:
   - `await ws.start(host, port, _stop_event)` — local WebSocket server + sender loop.
   - `create_task(_upload_loop)` and `create_task(_voting_loop)`.
   - Block on `asyncio.Future()` until cancelled.
   - On shutdown: cancel upload/voting tasks, `await ws.stop()`.
4. Return immediately with `status: started` and serialized config.

### `stop()`

1. Set `_stop_event`, stop `FrameSynchronizer`.
2. Cancel supervisor `_task` (with 5s timeout).
3. Set `running = False`.

Voting loop performs a final `collect_finalized(None, force=True)` flush during shutdown.

### Standalone CLI

```bash
python src/aysnc_server.py
```

Uses default `UploaderConfig()` and blocks on the supervisor — no FastAPI on port 8003.

---

## Background loops

Three concurrent asyncio activities run after `start()` (WebSocket sender loop is owned by `WebSocketManager`):

| Loop | Method | Interval | Blocking work |
|------|--------|----------|---------------|
| Upload | `_upload_loop` | `upload_interval` (+ sync wait) | `to_thread(sync.get_synchronized)`, `to_thread(_run_tracking_pipeline)` |
| Voting | `_voting_loop` | Every ~0.5 s | `to_thread(voting.collect_finalized)` |
| WebSocket send | `WebSocketManager._sender_loop` | On queue item | Async sends with timeouts |

```text
┌──────────────────┐     ┌──────────────────┐     ┌──────────────────────┐
│  _upload_loop    │     │  _voting_loop    │     │  WebSocketManager    │
│  (main work)     │     │  (window flush)  │     │  _sender_loop        │
├──────────────────┤     ├──────────────────┤     ├──────────────────────┤
│ upload_interval  │     │ every 0.5s       │     │ on enqueue           │
│ + frame sync     │     │ vote_window in   │     │ drop-oldest if full  │
│                  │     │ aggregator       │     │                      │
└────────┬─────────┘     └────────┬─────────┘     └──────────▲───────────┘
         │                        │                          │
         │  voting.add()          │ collect_finalized()      │
         └───────────────────────►│──► _on_vote_finalized ───┘
                                  │    _dispatch_payload
```

None of these loops block the event loop on GPU/RTSP work — heavy calls use `asyncio.to_thread` or `run_in_executor`.

---

## Processing pipeline

### `_upload_loop`

Repeatedly:

1. `await asyncio.to_thread(self.sync.get_synchronized)` — blocking RTSP sync.
2. Skip if no data; sleep 10 ms.
3. Enforce `upload_interval` since `last_upload_time`.
4. Filter all-zero **black frames** via `is_black_frame` (`np.all(frame == 0)`).
5. `await asyncio.to_thread(self._run_tracking_pipeline, non_black)`.
6. Record FPS metrics via `self.metrics.record(...)`.

### `_run_tracking_pipeline`

Runs on a worker thread for each batch:

1. **`tracker.process(frames_with_cam_id)`** — returns list of `{cam_id, track_id, ocr, confidence, bbox}`.
2. **Filter** to `confidence >= confidence_threshold`.
3. **Group by camera** — one MinIO upload per camera per cycle.
4. For each camera with valid plates:
   - Draw bounding boxes and OCR text (`_draw_bboxes_and_text`).
   - Build key: `cam_{cam_id}/{YYYY-MM-DD}/{epoch_ms}.jpg`.
   - Schedule `_background_minio_upload` via `run_in_executor` (non-blocking).
   - For each plate: `cleaner.register(key, cam_id, track_id)` and `voting.add(...)`.
   - **Live broadcast:** `_dispatch_payload({"results": live_rows})` — no `is_final` flag.

Returns full tracker output (including below-threshold hits) for logging; only filtered observations enter voting.

### MinIO upload

`_background_minio_upload` JPEG-encodes with OpenCV and calls `store.client.put_object`. When `download_verify` is true, `_download_and_save` writes a local copy after upload.

---

## Voting callbacks

Voting uses **tumbling time windows** — see [`VOTING.md`](VOTING.md) for window index math, tie handling, and short-window drops.

### `_on_vote_finalized(result: VoteResult)`

Called from the voting thread when a window closes with a **clear majority** (`has_majority=True`):

| Observation | MinIO action |
|-------------|--------------|
| Losers (`result.losing_observations`) | `cleaner.request_delete(key, ...)` |
| Winners (`result.winning_observations`) | `cleaner.mark_winner(key)` then `cleaner.release(...)` |

Builds and dispatches a **final** payload:

```python
{
    "is_final": True,
    "results": [{
        "cam_id": ...,
        "ocr": result.winner_text,
        "confidence": winner.confidence,
        "minio_path": winner.minio_key,
        "bbox": [...],
    }]
}
```

If `has_majority` is false (tie or too few votes), no WebSocket final message is sent.

### `_on_track_dropped(cam_id, track_id, observations)`

Window too short or idle track cleanup. **Only releases cleaner refs** — frames stay in MinIO. Delete/rename happens exclusively from `_on_vote_finalized` for losing observations.

### `_dispatch_payload(payload)`

Thread-safe bridge to the asyncio event loop:

1. `ws.pack(payload)` — MessagePack serialization.
2. `loop.call_soon_threadsafe(ws.enqueue, packed)` when called from worker threads; direct `enqueue` otherwise.

---

## WebSocket output

Delivery details: [`WEBSOCKET_MANAGER.md`](WEBSOCKET_MANAGER.md).

| Type | When | Payload shape |
|------|------|---------------|
| **Live** | Each annotated upload cycle | `{"results": [{cam_id, ocr, confidence, minio_path, bbox}, ...]}` |
| **Final** | Tumbling window majority | `{"is_final": true, "results": [{...}]}` |

**URL:** `ws://<host>:9101`  
**Format:** MessagePack (`use_bin_type=True`), not JSON.

Decoded final example:

```json
{
  "is_final": true,
  "results": [
    {
      "cam_id": 11,
      "ocr": "91e42133",
      "confidence": 0.97,
      "minio_path": "cam_11/2026-06-06/1737123456789.jpg",
      "bbox": [631, 523, 1106, 625]
    }
  ]
}
```

If `dashboard_ws` is set in YAML, the same packed bytes are forwarded to that external URL.

---

## Metrics and observability

### `get_fps_metrics()`

Returns a dict merged from several sources:

| Key | Source |
|-----|--------|
| `service_running` | `self.running` |
| `processing_fps_window`, `processing_fps_avg`, batch/frame counts | `FPSMetrics.snapshot()` |
| `dropped_messages_total`, `send_queue_depth` | `WebSocketManager` |
| `voting` | `PlateVotingAggregator.stats()` (when wired) |
| `cleaner` | `MinioCleaner.stats()` (when wired) |

Exposed at `GET /fps` on the HTTP API.

### `get_status()`

Lightweight runtime snapshot: `running`, `upload_interval`, `last_upload_time`, `config_path`, `confidence_threshold`, etc.

---

## Public API

### Classes

| Name | Description |
|------|-------------|
| `UploaderConfig` | Pydantic start parameters |
| `LicensePlateServer` | Main service class |

### `LicensePlateServer` methods

| Method | Async | Description |
|--------|-------|-------------|
| `setup(config)` | No | Wire sync, MinIO, tracker, voting |
| `start(config)` | Yes | Start processing; returns immediately |
| `stop()` | Yes | Stop all loops and frame sync |
| `run(config=None)` | Yes | CLI helper: `start` then await supervisor |
| `get_status()` | No | Runtime state dict |
| `get_fps_metrics()` | No | Metrics dict for `/fps` |
| `is_black_frame(frame)` | No | True if every pixel is zero |

Internal methods (`_upload_loop`, `_voting_loop`, `_run_tracking_pipeline`, callbacks) are not part of the external API but are documented above for operators.

---

## HTTP integration

[`plate_server.py`](../plate_server.py) holds a module-level `LicensePlateServer` instance and exposes:

| Endpoint | Maps to |
|----------|---------|
| `POST /start` | `await uploader_service.start(config)` |
| `POST /stop` | `await uploader_service.stop()` |
| `GET /fps` | `uploader_service.get_fps_metrics()` |
| `GET /health` | `{ service_running: uploader_service.running, ... }` |
| `GET /get-config` | YAML + runtime upload settings |
| `POST/PUT /config` | Write `configs/config.yaml` (blocked while running) |

Typical start request:

```bash
curl -X POST http://localhost:8003/start \
  -H "Content-Type: application/json" \
  -d '{
    "upload_interval": 0.1,
    "vote_window_seconds": 3.0,
    "vote_min_observations": 2,
    "confidence_threshold": 0.94
  }'
```

The HTTP response returns **before** any plates are detected; processing continues in background tasks.

---

## Operational notes

### Prerequisites before `POST /start`

| Requirement | Why |
|-------------|-----|
| Valid `configs/config.yaml` (via `POST /config`) | Camera URLs and MinIO settings |
| Service not already running | `start()` returns `already_running` |
| TensorRT engines on disk | Default `./models/best.engine`, `./models/rb_scaner_fp32.engine` |
| MinIO reachable at YAML `endpoint` | Uploads fail in background if unreachable |

### Example timeline

Assume `upload_interval = 0.1`, `vote_window_seconds = 3.0`, camera 11, track 7, plate `91e42133`:

| Time (s) | Event |
|----------|--------|
| 0.0 | `POST /start` → setup, cameras connect, loops start |
| 0.1–2.9 | Batches accumulate observations; **live** WebSocket messages per detection |
| 3.0 | Window index rolls; previous window finalizes if majority exists |
| ~3.0 | `_on_vote_finalized`: protect winner JPEG, delete losers; **final** WebSocket message with `is_final: true` |

Each tumbling window is independent — state does not carry between windows. See [`VOTING.md`](VOTING.md) for tie and short-window behaviour.

### Time series table (one upload cycle)

Single `_upload_loop` iteration with 2 cameras and one plate on cam 11:

| Time (rel.) | Task / thread | Event | Data |
|-------------|---------------|-------|------|
| T+0 ms | asyncio `_upload_loop` | `get_synchronized()` | 2 frames |
| T+5 ms | thread pool | `PlateTracker.process()` | 1 track result |
| T+45 ms | sync (tracker thread) | `_process_garbage_pipeline` | skip if conf ≥ 0.94 |
| T+46 ms | sync | Filter valid (conf ≥ 0.94) | 1 observation |
| T+47 ms | sync | Annotate frame, schedule MinIO upload | key `cam_11/...jpg` |
| T+48 ms | sync | `cleaner.register` + `voting.add` | buffer observation |
| T+49 ms | sync | `_dispatch_payload` live WS | `{results: [...]}` |
| T+50 ms | executor | `_background_minio_upload` | JPEG in main bucket |
| T+500 ms | asyncio `_voting_loop` | `collect_finalized()` | maybe close window |
| T+3000 ms | callback | `_on_vote_finalized` | delete losers, WS `is_final` |

See also [GARBAGE_PIPELINE.md](GARBAGE_PIPELINE.md) for the parallel low-confidence path.

### Logging

Logger name: `LicensePlateServer`. Level from YAML `log_level` (default `ERROR` if key missing). Notable log prefixes:

- `[BROADCAST live]` — pre-vote dashboard payload
- `[BROADCAST is_final]` — finalized majority
- `[UPLOAD SCHEDULED]` / `[UPLOAD SUCCESS background]` — MinIO activity
- `[VOTING]` — voting aggregator (from `voting.py`)

---

## Related files

| File | Relationship |
|------|----------------|
| [`plate_server.py`](../plate_server.py) | FastAPI wrapper around `LicensePlateServer` |
| [`src/websocket_manager.py`](../src/websocket_manager.py) | WebSocket server, queue, external relay |
| [`src/frame_gather.py`](../src/frame_gather.py) | `FrameSynchronizer` |
| [`src/tracker.py`](../src/tracker.py) | `PlateTracker` |
| [`src/voting.py`](../src/voting.py) | Tumbling-window voting |
| [`src/minio_cleaner.py`](../src/minio_cleaner.py) | Safe MinIO deletes |
| [`src/minio_uplaoder.py`](../src/minio_uplaoder.py) | MinIO client |
| [`src/fps_metrics.py`](../src/fps_metrics.py) | FPS / batch counters |
| [`configs/config.yaml`](../configs/config.yaml) | Static service configuration |
| [`docs/WEBSOCKET_MANAGER.md`](WEBSOCKET_MANAGER.md) | Outbound WebSocket details |
| [`docs/VOTING.md`](VOTING.md) | Window math and callback semantics |
| [`docs/TRACKER.md`](TRACKER.md) | Detection and OCR pipeline |
| [`docs/MINIO_CLEANER.md`](MINIO_CLEANER.md) | Reference counting and cleanup policy |
| [`docs/GARBAGE_PIPELINE.md`](GARBAGE_PIPELINE.md) | Low-confidence KMeans recovery path |
| [`docs/SRC_INDEX.md`](SRC_INDEX.md) | Index of all `src/` module documentation |
| [`curl.txt`](../curl.txt) | Sample config curl |
