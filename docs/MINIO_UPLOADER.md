# MinIO uploader (`src/minio_uplaoder.py`)

**Source:** [`src/minio_uplaoder.py`](../src/minio_uplaoder.py)

Synchronous and async MinIO frame storage. Filename uses typo `uplaoder`.

---

## UML class diagram

```mermaid
classDiagram
    class MinioFrameStore {
        +Minio client
        +str bucket
        +str prefix
        +upload_frame(frame, cam_id) str
        +upload_bytes(data, key) str
        -_make_key(cam_id, when_ts) str
        -_encode_if_needed(frame) bytes
    }
    class MinioAsyncFrameStore {
        +MinioFrameStore store
        +Queue q
        +put(frame, cam_id) str
        +close(wait)
        -_worker_loop()
    }
    MinioAsyncFrameStore *-- MinioFrameStore
    note for MinioAsyncFrameStore "Worker threads;\nnot used by current aysnc_server"
```

---

## Flowchart

```mermaid
flowchart TD
    FRAME["BGR ndarray or bytes"] --> ENC["cv2.imencode JPEG"]
    ENC --> KEY["_make_key(cam_id, timestamp)"]
    KEY --> PUT["client.put_object"]
    PUT --> META{"meta dict?"}
    META -->|yes| JSON["Upload key.json sidecar"]
    META -->|no| DONE["Return key"]
    JSON --> DONE
```

---

## Time series table

`upload_frame(frame, cam_id)`:

| Step | Time (rel.) | Action | Key pattern |
|------|-------------|--------|-------------|
| 1 | T+0 | JPEG encode frame | — |
| 2 | T+2 ms | Build key with Iran/UTC timezone | `{prefix}/{cam_id}/{date}/{ts}.jpg` |
| 3 | T+3 ms | `put_object` to bucket | — |
| 4 | T+50 ms | Optional metadata JSON upload | `{key}.json` |
| 5 | Return | Object key string | e.g. `11/2026-06-07/...jpg` |

**Production server** uses `MinioFrameStore.client.put_object` directly in background executor; garbage bucket uses a second `MinioFrameStore` instance.

**Related:** [MINIO_CLEANER.md](MINIO_CLEANER.md), [ASYNC_SERVER.md](ASYNC_SERVER.md)
