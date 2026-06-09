# Legacy server (`src/server.py`)

**Source:** [`src/server.py`](../src/server.py)

Older threaded uploader: sync frames → ONNX detect/OCR → MinIO. **No tracking, voting, WebSocket manager, or garbage pipeline.**

---

## UML class diagram

```mermaid
classDiagram
    class UploaderConfig {
        +float upload_interval
        +float confidence_threshold
    }
    class FrameSyncUploaderService {
        +FrameSynchronizer sync
        +MinioFrameStore store
        +LicensePlateSystem plate_system
        +Thread upload_thread
        +start() dict
        +stop() dict
        -_upload_loop()
    }
    FrameSyncUploaderService --> FrameSynchronizer
    FrameSyncUploaderService --> MinioFrameStore
    FrameSyncUploaderService --> LicensePlateSystem
    note for LicensePlateSystem "run_yolo.py (ONNX)"
```

---

## Flowchart

```mermaid
flowchart TD
    START["start()"] --> SYNC["FrameSynchronizer.start"]
    SYNC --> LOOP["Daemon upload thread"]
    LOOP --> GET["get_synchronized()"]
    GET --> YOLO["run_yolo LicensePlateSystem"]
    YOLO --> FILTER{"conf > 0.94?"}
    FILTER -->|yes| UP["MinIO upload"]
    FILTER -->|no| SKIP["Skip"]
    UP --> Q["dashboard Queue JSON"]
```

---

## Time series table

One upload cycle (legacy path):

| Step | Time (rel.) | Component | Action |
|------|-------------|-----------|--------|
| 1 | T+0 | frame_gather | Get synced frames |
| 2 | T+5 ms | server | Write temp JPEG per frame |
| 3 | T+10 ms | run_yolo | YOLO + ONNX OCR |
| 4 | T+80 ms | server | Filter conf ≥ threshold |
| 5 | T+85 ms | minio_uplaoder | Upload annotated frame |
| 6 | T+90 ms | server | Push JSON to internal queue |

**Not used by:** `plate_server.py` (production uses `aysnc_server.py`).

**Related:** [RUN_YOLO.md](RUN_YOLO.md), [ASYNC_SERVER.md](ASYNC_SERVER.md)
