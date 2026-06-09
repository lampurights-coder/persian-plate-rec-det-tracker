# FPS metrics (`src/fps_metrics.py`)

**Source:** [`src/fps_metrics.py`](../src/fps_metrics.py)

Sliding-window and lifetime throughput counters for the processing pipeline.

---

## UML class diagram

```mermaid
classDiagram
    class FPSMetrics {
        +float _fps_window_seconds
        +deque _processed_timestamps
        +int _processed_batches
        +int _processed_frames
        +reset()
        +record(frame_count, had_results)
        +snapshot() dict
    }
```

---

## Flowchart

```mermaid
flowchart LR
    BATCH["Upload loop completes batch"] --> REC["record(n_frames, had_results)"]
    REC --> INC["Increment counters"]
    INC --> TS["Append timestamp to deque"]
    TS --> EVICT["Pop timestamps older than window"]
    SNAP["get_fps_metrics()"] --> OUT["snapshot() dict"]
```

---

## Time series table

Service lifetime (example with 10 s window):

| Wall time | Event | `snapshot()` fields affected |
|-----------|-------|------------------------------|
| T=0 s | `reset()` on service start | All counters zero |
| T=0.1 s | Batch: 2 frames, 1 plate | `processed_batches_total=1`, `processed_frames_total=2` |
| T=0.2 s | Batch: 2 frames, 0 plates | `processed_batches_total=2` |
| T=5 s | 50 batches recorded | `processing_fps_window ≈ 5/s` (50/10) |
| T=60 s | 600 batches total | `processing_fps_average ≈ 10/s` |
| T=65 s | No batches for 10 s | `processing_fps_window → 0` (deque empty) |

**Exposed via:** `LicensePlateServer.get_fps_metrics()` → HTTP `GET /fps`.

**Related:** [ASYNC_SERVER.md](ASYNC_SERVER.md)
