# Checking stub (`src/checking.py`)

**Source:** [`src/checking.py`](../src/checking.py)

**Status: incomplete — not a supported entry point.**

Truncated copy of early `aysnc_server.py` that ends mid-`setup()`. Not imported by `plate_server.py`.

---

## UML class diagram

```mermaid
classDiagram
    class UploaderConfig {
        +confidence_threshold
        +vote_window_seconds
    }
    class LicensePlateServer {
        +setup(config) partial
        note "Missing: upload loop,\nvoting loop, WebSocket,\nstart/stop, garbage pipeline"
    }
```

---

## Flowchart

```mermaid
flowchart TD
    INIT["__init__"] --> SETUP["setup(config)"]
    SETUP --> SYNC["FrameSynchronizer"]
    SETUP --> MINIO["MinioFrameStore"]
    SETUP --> CLEAN["MinioCleaner"]
    SETUP --> TRK["PlateTracker"]
    SETUP --> VOT["PlateVotingAggregator"]
    VOT --> END["File ends — no further methods"]
    style END fill:#f99
```

---

## Time series table

| Step | Implemented? | Notes |
|------|--------------|-------|
| Load config | Yes | Same as async server |
| Init MinIO + cleaner | Yes | Partial |
| Init tracker + voting | Yes | Callbacks not wired to loops |
| Upload loop | **No** | — |
| Voting loop | **No** | — |
| WebSocket | **No** | Uses raw websockets import but unused |
| Garbage pipeline | **No** | — |

Use [`aysnc_server.py`](ASYNC_SERVER.md) for all production documentation.

**Related:** [ASYNC_SERVER.md](ASYNC_SERVER.md)
