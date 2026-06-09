# WebSocket manager (`src/websocket_manager.py`)

This document describes **`WebSocketManager`**: how license-plate results leave the async server without blocking inference, how local dashboard clients and an optional external dashboard URL are served, and how backpressure is handled.

**Source:** [`src/websocket_manager.py`](../src/websocket_manager.py)

---

## Table of contents

1. [Purpose](#purpose)
2. [Problem it solves](#problem-it-solves)
3. [How it fits in the pipeline](#how-it-fits-in-the-pipeline)
4. [Architecture diagrams](#architecture-diagrams)
5. [Constructor parameters](#constructor-parameters)
6. [Lifecycle](#lifecycle)
7. [Public API](#public-api)
8. [Send queue and drop policy](#send-queue-and-drop-policy)
9. [Sender loop](#sender-loop)
10. [Local server and clients](#local-server-and-clients)
11. [External dashboard relay](#external-dashboard-relay)
12. [Payload format](#payload-format)
13. [Metrics and observability](#metrics-and-observability)
14. [Thread safety](#thread-safety)
15. [Operational notes](#operational-notes)
16. [Related files](#related-files)

---

## Purpose

**`WebSocketManager`** owns all **outbound** WebSocket I/O for the license-plate service:

- Runs a **local** `websockets` server (default `ws://0.0.0.0:9101`) and **broadcasts** MsgPack bytes to every connected client.
- Optionally maintains an **outbound client** to `dashboard_ws_url` from config and forwards the same payloads there.
- **Serializes** Python dict payloads with **MessagePack** (`use_bin_type=True`).
- **Decouples** producers (tracking / voting callbacks, often on worker threads) from slow consumers via a **bounded asyncio queue** and a dedicated **sender task**.

Inbound messages from clients are ignored; connections exist only to receive broadcasts (keep-alive via the library’s read loop).

---

## Problem it solves

Plate detection and voting can emit many **live** and **final** messages per second. If each send blocked on a slow or disconnected dashboard, the processing loop would stall.

The manager addresses this by:

1. **`enqueue`** — non-blocking `put_nowait` on the event loop (or `call_soon_threadsafe` from other threads).
2. **Bounded queue** — when full, the **oldest** message is dropped to make room for the newest (keeps dashboards “live” at the cost of completeness).
3. **Background `_sender_loop`** — drains the queue with per-destination **timeouts**; on timeout, dashboard connection is torn down for retry on the next message.
4. **Separate paths** — external dashboard forward and local broadcast both run for each dequeued payload (when configured).

---

## How it fits in the pipeline

Typical wiring in **`LicensePlateServer`** ([`src/aysnc_server.py`](../src/aysnc_server.py)):

| Phase | WebSocket usage |
|--------|------------------|
| `setup()` | `WebSocketManager(dashboard_ws_url=yaml "dashboard_ws", queue_maxsize=64)` |
| `start()` | `await ws.start(host, port, _stop_event)` — starts server + sender loop |
| Per detection / vote | `_dispatch_payload(dict)` → `pack` → `enqueue` |
| `stop()` / shutdown | `await ws.stop()` — cancel sender, close server and dashboard client |
| `/fps` metrics | `dropped_messages_total`, `send_queue_depth` from `ws` properties |

```mermaid
sequenceDiagram
    participant Pipe as Upload / voting callbacks
    participant Srv as LicensePlateServer
    participant WM as WebSocketManager
    participant Q as Send queue
    participant Loop as _sender_loop
    participant Dash as External dashboard
    participant Local as Local WS clients

    Pipe->>Srv: _dispatch_payload(payload)
    Srv->>WM: pack(payload) → bytes
    Srv->>WM: enqueue(packed) [thread-safe]
    WM->>Q: put_nowait (drop oldest if full)

    Loop->>Q: get (0.5s wait)
    alt dashboard_ws_url set
        Loop->>Dash: _forward_to_dashboard(packed)
    end
    Loop->>Local: _broadcast(packed)
```

Producers never call `send` directly; they only **`pack`** and **`enqueue`**.

---

## Architecture diagrams

### Components

```mermaid
flowchart TB
    subgraph Producer["Any thread"]
        DIS["_dispatch_payload"]
        PACK["pack → MsgPack bytes"]
        ENQ["enqueue"]
    end

    subgraph WM["WebSocketManager"]
        Q["asyncio.Queue\n(maxsize)"]
        SL["_sender_loop task"]
        SRV["websockets.serve\n_handler"]
        CONN["connected: set of clients"]
        DASH["_dashboard_ws client\n(optional)"]
    end

    DIS --> PACK --> ENQ --> Q
    SL --> Q
    SL --> DASH
    SL --> CONN
    SRV --> CONN
```

### One message through the sender

```mermaid
flowchart LR
    GET["Dequeue packed bytes"]
    FWD["Forward to dashboard\n(wait ≤ dashboard_send_timeout)"]
    BC["Broadcast to all local clients\n(same timeout)"]
    GET --> FWD --> BC
```

If `dashboard_ws_url` is empty, the forward step is skipped.

---

## Constructor parameters

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `dashboard_ws_url` | `None` | Optional `ws://…` URL; outbound client connects at `start` and on send failure |
| `queue_maxsize` | `8` | Max queued MsgPack blobs before drop-oldest policy applies |
| `dashboard_send_timeout` | `2.0` | Seconds for each forward/broadcast `wait_for` in the sender loop |
| `max_message_size` | `20 * 1024 * 1024` | Passed to `websockets.serve` as `max_size` |

**Note:** `LicensePlateServer` constructs the manager with **`queue_maxsize=64`** so bursts of live detections are less likely to drop than with the class default of `8`.

`dashboard_ws_url` may be updated after construction (e.g. when YAML is reloaded in `setup()`).

---

## Lifecycle

### `async start(host, port, stop_event)`

1. Stores `stop_event`, resets `_dropped_messages`, creates `asyncio.Queue(maxsize=_queue_maxsize)`.
2. **`_connect_dashboard()`** — if `dashboard_ws_url` is set, opens client connection (errors logged, `_dashboard_ws` left `None`).
3. **`websockets.serve(_handler, host, port, max_size=max_message_size)`** — local listener.
4. **`asyncio.create_task(_sender_loop())`** — background drain until `stop_event` is set.

### `async stop()`

1. Cancel and await `_sender_task`.
2. Close and `wait_closed` on the local server.
3. Close `_dashboard_ws` if open.

Call **`stop`** from the server’s shutdown `finally` block so the sender does not outlive the process task group.

---

## Public API

### `pack(payload: Any) -> Optional[bytes]`

Serializes a dict (or other MsgPack-serializable structure) with a reused **`msgpack.Packer`**. On failure, logs and returns **`None`** (caller should skip enqueue).

### `enqueue(packed: bytes) -> None`

Pushes **already packed** bytes onto `_send_queue`. **Must run on the asyncio event loop** (or via `loop.call_soon_threadsafe` from worker threads).

If the queue is not initialized (`start` not called), returns immediately.

### Properties

| Property | Description |
|----------|-------------|
| `dropped_messages` | Count of messages dropped due to queue pressure (oldest evicted or second `put_nowait` failure) |
| `queue_depth` | Current `qsize()` of the send queue (0 if not started) |

### `connected`

Mutable **`set`** of open local client websocket objects (managed by `_handler`).

---

## Send queue and drop policy

`enqueue` uses **`put_nowait`** only (never blocks the producer):

1. Try `put_nowait(packed)` — success → return.
2. On **`asyncio.QueueFull`**, **`get_nowait()`** to remove the **oldest** item and increment **`_dropped_messages`**.
3. Try `put_nowait(packed)` again.
4. If still full, increment **`_dropped_messages`** again (newest message lost).

This favours **fresh** results over a complete history when the dashboard or network cannot keep up.

---

## Sender loop

`_sender_loop` runs until **`_stop_event`** is set:

1. **`wait_for(_send_queue.get(), timeout=0.5)`** — avoids busy-wait; on timeout, loop continues.
2. If **`dashboard_ws_url`** is set, run **`_forward_to_dashboard(packed)`** inside **`wait_for(..., dashboard_send_timeout)`**.
   - On **`asyncio.TimeoutError`**: log warning, close `_dashboard_ws`, set to `None` (reconnect on next message).
3. Run **`_broadcast(packed)`** with the same timeout.
   - On timeout: log warning (“dropping” for that cycle’s local fan-out attempt).

On shutdown, logs total **`_dropped_messages`** for that run.

---

## Local server and clients

### `_handler(ws)`

- Adds `ws` to **`connected`**.
- **`async for _ in ws`** — consumes incoming frames (no application protocol); keeps connection alive.
- **`finally`**: removes `ws` from **`connected`**.

### `_broadcast(packed)`

Iterates a **copy** of `connected`:

- Skips and removes clients where **`_ws_is_closed`** is true.
- **`await ws.send(packed)`** — on exception, logs and removes client.

All clients receive the **same** MsgPack blob per dequeued item.

---

## External dashboard relay

### `_connect_dashboard()`

No-op if URL missing or client already open. Otherwise **`websockets.connect(dashboard_ws_url)`**; failures log and clear **`_dashboard_ws`**.

### `_forward_to_dashboard(packed)`

If URL is set:

1. Try **`await _dashboard_ws.send(packed)`**.
2. On send failure, call **`_connect_dashboard()`** (reconnect only; the current implementation does **not** retry sending `packed` in the same call after reconnect).

Outer exceptions close the client and set **`_dashboard_ws = None`**.

Configure URL via YAML key **`dashboard_ws`** (see README). Example: `ws://192.168.7.119:8075`.

---

## Payload format

The manager does **not** define schema; **`LicensePlateServer`** builds dicts and passes them to **`pack`**.

| Message kind | When | Typical fields |
|--------------|------|----------------|
| Live | Each high-confidence detection | `results[]` with `cam_id`, `ocr`, `confidence`, `minio_path`, `bbox` |
| Final | Vote window closed with majority | `is_final: true` plus `results[]` |

Wire format is **binary MessagePack**, not JSON. Examples are in the root [README](../README.md#websocket-payloads).

**Destinations for one enqueued payload:**

| Destination | Address | Format |
|-------------|---------|--------|
| External dashboard | `dashboard_ws` from config | MsgPack |
| Local broadcast | `ws://<host>:9101` (defaults) | MsgPack |

FastAPI’s in-process **`/ws/dashboard`** on port 8003 is a **separate** code path ([`plate_server.py`](../plate_server.py), text keep-alive) and is **not** handled by this module.

---

## Metrics and observability

`LicensePlateServer` exposes WebSocket health on **`/fps`** (via `FPSMetrics.snapshot()` merge):

- **`dropped_messages_total`** — `ws.dropped_messages` (lifetime since last `start`)
- **`send_queue_depth`** — `ws.queue_depth`

Rising drops or sustained high queue depth usually mean a slow or disconnected consumer; see README troubleshooting.

Logging uses the **`LicensePlateServer`** logger name. Notable events: server listen URL, sender loop start/stop, dashboard connect failures, send timeouts, broadcast errors.

---

## Thread safety

| Operation | Safe from worker threads? |
|-----------|---------------------------|
| `pack` | Yes (packer used from dispatch path; server uses one loop thread for enqueue after pack) |
| `enqueue` | **Only** via `asyncio.get_event_loop().call_soon_threadsafe(ws.enqueue, packed)` when not on the loop |
| `start` / `stop` | Async context only |
| `connected` | Mutated only on the event loop in `_handler` / `_broadcast` |

**`_dispatch_payload`** in the server implements the thread-safe enqueue pattern.

---

## Operational notes

- **Start order:** `ws.start` runs inside the server’s long-running asyncio task before upload/voting loops emit messages.
- **Stop:** Set `_stop_event` first; sender loop exits; then `ws.stop()` closes sockets.
- **Large frames:** Default 20 MiB `max_size` matches heavy annotated payloads; virtual dashboard test tools may use a higher limit.
- **Dashboard send logging:** Successful forwards log at **info** per message — can be verbose under high FPS.
- **Reconnection:** Dashboard client is recreated after send errors or timeouts; some messages may be skipped around failure windows.

---

## Time series table

One live detection broadcast:

| Time (rel.) | Actor | Event | Queue |
|-------------|-------|-------|-------|
| T+0 | Tracker thread | `_dispatch_payload({results: [...]})` | — |
| T+0 | Event loop | `call_soon_threadsafe(ws.enqueue, packed)` | enqueue |
| T+1 ms | Sender task | Dequeue msgpack bytes | depth −1 |
| T+2 ms | Sender task | Forward to `dashboard_ws` (if set) | — |
| T+3 ms | Sender task | Broadcast to all local WS clients | — |
| T+50 ms | Slow client | Send timeout | client dropped, retry next msg |

If queue full (64): oldest message dropped, `dropped_messages` incremented.

---

## Related files

| File | Role |
|------|------|
| [`src/aysnc_server.py`](../src/aysnc_server.py) | Owns `WebSocketManager`, `_dispatch_payload`, lifecycle |
| [`src/fps_metrics.py`](../src/fps_metrics.py) | Processing FPS; combined with WS queue stats on `/fps` |
| [`docs/VOTING.md`](VOTING.md) | When `is_final` payloads are produced |
| [`docs/ASYNC_SERVER.md`](ASYNC_SERVER.md) | `LicensePlateServer` orchestration and pipeline |
| [`README.md`](../README.md) | Config `dashboard_ws`, payload JSON examples, troubleshooting |
| [`virtual_dash.py`](../virtual_dash.py) | Example local MsgPack consumer on port 9101 |
