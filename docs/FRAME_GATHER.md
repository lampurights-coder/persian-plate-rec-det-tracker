# Frame synchronizer (`src/frame_gather.py`)

**Source:** [`src/frame_gather.py`](../src/frame_gather.py)

Multi-camera RTSP capture with timestamp-aligned frame delivery. **Pipeline entry point.**

---

## UML class diagram

```mermaid
classDiagram
    class FrameSynchronizer {
        +list camera_ids
        +dict frame_buffers
        +dict camera_status
        +Event _stop_event
        +start()
        +stop()
        +get_synchronized() tuple
        -_capture_loop(cam_id, url)
        -_gather_synchronized_frames()
        -_post_alarm(cam_id, status)
    }
    note for FrameSynchronizer "One capture thread per camera\n+ one sync thread"
```

---

## Flowchart

```mermaid
flowchart TB
    subgraph PerCamera["Per camera thread"]
        RTSP["VideoCapture.read"] --> BUF["deque buffer"]
        BUF --> TS["Store (frame, timestamp)"]
    end
    subgraph SyncThread["Sync thread"]
        POLL["Poll all buffers"] --> ALIGN["Pick closest timestamps"]
        ALIGN --> OUT["latest_synced_frames"]
    end
    RTSP --> POLL
    OUT --> GET["get_synchronized()"]
    GET --> BLACK["Black frame if camera down"]
```

---

## Time series table

Continuous operation (per camera + sync loop):

| Time | Thread | Event | Result |
|------|--------|-------|--------|
| T+0 | Cam 11 | `cap.read()` success | Frame pushed to buffer |
| T+33 ms | Cam 12 | `cap.read()` success | Frame pushed to buffer |
| T+50 ms | Sync | Compare buffer timestamps | Target sync time chosen |
| T+51 ms | Sync | Pop nearest frames per cam | `[(frame, cam_id), ...]` |
| T+52 ms | Server | `get_synchronized()` returns | Batch to tracker |
| T+5 s | Cam 11 | 5 failures / timeout | `camera_status[11]=False` |
| T+5 s | Sync | Missing cam | Black placeholder frame |
| T+5 s | Sync | `_post_alarm` HTTP POST | Dashboard alarm |

Configurable: `buffer_size`, `disconnect_timeout`, `max_failures`, `dashboard_alarm`.

**Related:** [ASYNC_SERVER.md](ASYNC_SERVER.md), [TRACKER.md](TRACKER.md)
