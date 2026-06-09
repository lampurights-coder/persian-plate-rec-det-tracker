# Plate voting (`src/voting.py`)

This document describes **tumbling-window majority voting** per `(cam_id, track_id)`: buffers, callbacks into MinIO cleanup, and the data classes used to carry results.

**Source:** [`src/voting.py`](../src/voting.py)

---

## Table of contents

1. [Purpose](#purpose)
2. [Concept: tumbling windows](#concept-tumbling-windows)
3. [Architecture diagrams](#architecture-diagrams)
4. [Data structures](#data-structures)
5. [`TrackObservation`](#trackobservation)
6. [`VoteResult`](#voteresult)
7. [Type aliases](#type-aliases)
8. [`PlateVotingAggregator`](#platevotingaggregator)
9. [Window closure rules](#window-closure-rules)
10. [Tie and short-window behaviour](#tie-and-short-window-behaviour)
11. [Logging example output](#logging-example-output)
12. [Integration with the server](#integration-with-the-server)
13. [Related files](#related-files)

---

## Purpose

**`PlateVotingAggregator`** aggregates OCR readings per **camera + BotSort track** inside **fixed, non-overlapping time buckets** (tumbling windows). When a bucket closes:

- It computes a **plurality winner** among `ocr_text` strings in that bucket.
- It invokes **`on_finalize(VoteResult)`** when there is a **clear majority** (`has_majority=True`, not tied) so the caller can **`request_delete`** losing MinIO frames and **`mark_winner` / `release`** winners (see [`MINIO_CLEANER.md`](MINIO_CLEANER.md)).
- It invokes **`on_drop(cam_id, track_id, observations)`** when a window has **too few** observations or when **idle cleanup** evacuates partial buffers. The server **releases cleaner refs only** — MinIO delete/rename happens only on **`on_finalize`** losers.

**Threading:** `add` and `collect_finalized` run under **`threading.Lock`**. **`on_finalize` and `on_drop` are invoked after the lock is released** (`_fire_pending`).

---

## Concept: tumbling windows

Wall-clock time is split into buckets of length **`window_duration_seconds`** (aliases **`vote_window_seconds`** in configs):

$$\text{windowindex}(t) = \left\lfloor \frac{t}{\text{windowdurationseconds}} \right\rfloor$$

Examples with `window_duration_seconds = 1.0`:

| Wall time (s) | Window index |
|---------------|----------------|
| 0.0 – 1.0     | `0`            |
| 1.0 – 2.0     | `1`            |
| 2.0 – 3.0     | `2`            |

Observations belong to exactly one bucket by their timestamp **`ts`**. **Nothing rolls into the next window** — each bucket’s voting is isolated.

Docstring illustration (verbatim idea):

- Window `0`: readings `[A, A, A, B, B]` → majority **`A`** → **`B`** frames are losers.
- Window `1`: `[A, B, B, B, C]` → majority **`B`** → **`A`** and **`C`** are losers.

---

## Architecture diagrams

### High-level flow

```mermaid
flowchart LR
    subgraph Ingress
        ADD["add(cam, track, ocr, conf, key, bbox, ts)"]
    end

    subgraph Core["PlateVotingAggregator"]
        BUF["Per-track buffer\n(current window only)"]
        CLOSE["_close_window_locked\n(plurality + tie check)"]
    end

    subgraph Sweep["Periodic"]
        COLL["collect_finalized(now)\n+ idle retirees"]
    end

    subgraph Callbacks["Outside lock"]
        FIN["on_finalize(VoteResult)"]
        DROP["on_drop(cam, track, obs[])"]
    end

    ADD --> BUF
    BUF --> CLOSE
    COLL --> CLOSE
    CLOSE -->|"has_majority"| FIN
    CLOSE -->|"too few obs"| DROP
    COLL -->|"idle / force"| DROP
```

### Lifecycle of one `(cam_id, track_id)`

```mermaid
stateDiagram-v2
    [*] --> Open: first observation in window W
    Open --> Open: more obs with same window W
    Open --> FinalizePrev: observation with window greater than W
    FinalizePrev --> Open: append to new window
    Open --> FinalizeSweep: collect_finalized,\nwall clock advanced past W
    FinalizeSweep --> Idle: buffer cleared,\nidle timeout
```

---

## Data structures

### In-memory maps (`PlateVotingAggregator`)

| Field | Meaning |
|-------|--------|
| `_observations` | `[(cam_id, track_id)] → List[TrackObservation]` — **current open window only** |
| `_window_index` | Current tumbling-window index being filled for each track |
| `_last_update` | Last **`ts`** seen per track (`add` updates; used for idle detection) |

---

## `TrackObservation`

**Dataclass:** one OCR hit tied to `(cam_id, track_id)` in one window.

| Field | Type | Role |
|-------|------|------|
| `ocr_text` | `str` | Normalised OCR string |
| `confidence` | `float` | OCR score from the scanner |
| `minio_key` | `str` | Object key for that frame/image |
| `bbox` | `Tuple[int,int,int,int]` | `x1,y1,x2,y2` in original camera coords |
| `ts` | `float` | Observation time (typically `time.time()`) |

### `to_payload(self) -> Dict[str, Any]`

Serialises observation for dashboards or debugging: **`ocr`, `confidence`, `minio_path`, `bbox`, `ts`.**

---

## `VoteResult`

**Dataclass:** result of finishing **one** tumbling window for **one** track.

| Field | Role |
|-------|------|
| `cam_id`, `track_id` | Identity |
| `window_index` | Closed bucket index |
| `window_start`, `window_end` | Bounds from `_window_bounds` |
| `winner_text` | Plurality string (empty when no majority resolved) |
| `winner_votes`, `total_votes` | Counts |
| `winning_observations` | Observations matching `winner_text` |
| `losing_observations` | Others (only filled when `has_majority`) |
| `counts` | `Counter` snapshot as plain `dict` |
| `has_majority` | `True` only when plurality is **clear** (`is_tie` is False) |
| `is_tie` | `True` when top vote count is tied between ≥2 OCR strings |

### Property: `is_unanimous`

`True` when `has_majority` and **`winner_votes == total_votes`** (every reading agreed).

---

## Type aliases

- **`OnFinalize`** = `Callable[[VoteResult], None]`
- **`OnDrop`** = `Callable[[int, int, List[TrackObservation]], None]` — `(cam_id, track_id, observations)`

---

## `PlateVotingAggregator`

### Constructor

```text
PlateVotingAggregator(
    vote_window_seconds=1.0,
    min_observations=2,
    on_finalize=None,
    on_drop=None,
    *,
    window_duration_seconds=None,
)
```

| Parameter | Role |
|-----------|------|
| `vote_window_seconds` | Default window length (**seconds**); kept for **`UploaderConfig`** compatibility |
| `window_duration_seconds` | If set, **overrides** the above (explicit alias for the same tuning knob) |
| `min_observations` | Stored as **`max(1, min_observations)`** — buckets with **fewer** readings go to **`on_drop`**, no majority declared |
| `on_finalize` | Called for **`VoteResult` with `has_majority=True`** |
| `on_drop` | Short windows, idle retirees, ties do **not** use this uniformly — see [Tie behaviour](#tie-and-short-window-behaviour) |

Both `window_duration_seconds` and **`vote_window_seconds`** are exposed after init (`self.window_duration_seconds` mirrors config).

---

### `add(cam_id, track_id, ocr_text, confidence, minio_key, bbox, ts=None)`

1. **`ocr_text`**: stripped; **empty strings are ignored** (no observation stored).
2. **`ts`**: defaults to **`time.time()`**.
3. **`bbox`**: coerced to four `int`s; invalid → **`(0,0,0,0)`**.
4. Computes **`obs_window`** = `_window_index_for_ts(ts)`.
5. **Under `_lock`**:
   - Updates **`_last_update[(cam,track)]`**.
   - If the track already has a **`current_idx`** and **`obs_window > current_idx`**, **closes the previous window** (`_close_window_locked`), clears buffer, queues **`VoteResult`** / **`on_drop`** payloads.
   - Advances **`_window_index`** when opening a newer window.
   - Appends **`TrackObservation`** only if **`obs_window == _window_index[key]`** — otherwise logs **DEBUG**: late frame for an already-closed window (**dropped** from buffer).
6. **`_fire_pending`** runs **after** releasing the lock (callbacks).

---

### `collect_finalized(now=None, force_all=False) -> List[VoteResult]`

Periodic sweep used by the async voting loop (and shutdown **`force_all=True`**).

**Under `_lock`:**
- **`global_window = _window_index_for_ts(now)`**.
- Every track with a non-empty buffer: if **`force_all`** or **`win_idx < global_window`**, close that window, clear buffer, pop **`_window_index`**, queue results/drops.

**Idle retirement** (runs in same sweep, after bucket closes):

- **`force_all`:** every key in **`_last_update`** becomes an **idle sweep** candidate.
- Otherwise: keys whose **`now - last_ts >= window_duration_seconds`** retire.
- Any **non-empty** remaining buffer becomes **`pending_drops.append((cam, track, buf))`**; maps pruned.

Then **`_fire_pending`**.

**Returns** the list of **`VoteResult`** that had **`has_majority=True`** appended to `pending_results` (actually it returns **`pending_results`** which includes ties and unanimous — all `VoteResult` objects queued from `_close_window_locked`).

Re-read code: `pending_results.append(result)` whenever `result is not None` — for tie case, **result** is **`VoteResult` with `has_majority=False`**. So the **return list includes tie placeholders** too, but **`on_finalize`** only fires for **`has_majority`**.

---

### `get_winner(cam_id, track_id) -> Optional[str]`

Always returns **`None`**. Stub for API compatibility (“no live interim winner until the window closes”).

---

### `stats() -> Dict[str, Any]`

| Key | Meaning |
|-----|--------|
| `active_tracks` | `len(_observations)` |
| `buffered_observations` | Sum of list lengths |
| `window_duration_seconds` | Bucket width |
| `min_observations` | Threshold |
| `open_windows` | Map `"cam{id}_track{id}" → window_index` |

---

### Internal helpers

| Method | Role |
|--------|------|
| `_window_index_for_ts(ts)` | `floor(ts / window_duration_seconds)` as `int` |
| `_window_bounds(idx)` | `(start, end)` in absolute time units matching the index math |
| `_close_window_locked(key, buf, window_index)` | Runs plurality vote; returns **`(VoteResult or None, drop tuple or None)`** |
| `_fire_pending(results, drops)` | Logs, invokes **`on_finalize`** / **`on_drop`** with exception isolation |
| `_format_counts(dict)` | Pretty string **`'text'=count`** sorted by count descending |
| `_log_result(VoteResult)` | INFO for unified majority wins; skips when **`not has_majority`** |

---

## Window closure rules

| Trigger | Behaviour |
|---------|-----------|
| **`add`** with **`obs_window` > previously stored **`_window_index`** | Finalise prior window first, start new bucket |
| **`collect_finalized`** with **`global_window` > saved `win_idx`** | Bucket considered ended (wall clock moved on) |
| **`collect_finalized(force_all=True)`** | Force-close all open buckets; retire all tracked keys for idle sweep |
| Idle | No new **`ts`** since **`≥ window_duration_seconds`** → buffers dropped via **`on_drop`** |

---

## Tie and short-window behaviour

### Too few observations (`len(buf) < min_observations`)

- Logs INFO: dropped, too few observations.
- Returns **`(None, (cam_id, track_id, buf_copy))`** → **`on_drop`** fires with observations.
- **No** **`VoteResult`**, **no** **`on_finalize`**.

### Tie (≥ `min_observations`, top OCR count shared by ≥ two strings)

- Logs INFO with counts: **tie — “keeping all frames”**.
- **`VoteResult` has `has_majority=False`, `is_tie=True`.**
- **`on_finalize`** is **not** called (**only if `has_majority`**).
- **`on_drop`** is **not** called from this outcome (drop tuple is **`None`).
- Implemented intent: tie windows do **not** drive loser deletion through the majority path; frames are not partitioned into winner/loser lists in **`VoteResult`**.

### Clear majority (`has_majority=True`)

- **`winners` / `losers`** lists filled.
- **`on_finalize`** runs; server typically deletes losers via **`MinioCleaner.request_delete`** and protects/releases winners.

---

## Logging example output

Majority INFO (patterns from **`_log_result`**):

```
[VOTING] cam=11 track=7 window=3 [3.0–4.0) winner='ABC12' (4/6) — ['ABC12'=4, 'XYZ99'=2]
[VOTING] cam=11 track=7 window=3 [3.0–4.0) winner='ABC12' (6/6) UNANIMOUS — ['ABC12'=6]
```

Loser WARN:

```
[VOTING][MISTAKE] cam=11 track=7 window=3 wrong_ocr='XYZ99' conf=0.991 frame=cam_11/…/….jpg lost_to='ABC12'
```

Short window / tie (from **`_close_window_locked`**):

```
[VOTING] cam=… track=… window=… dropped (1 obs < min=2)
[VOTING] cam=… track=… window=… TIE — votes: […] — keeping all frames
```

---

## Integration with the server

In **`LicensePlateServer`** ([`src/aysnc_server.py`](../src/aysnc_server.py)):

1. **`voting.add(...)`** after **`cleaner.register`** for each validated observation (see **`_run_tracking_pipeline`**).
2. **`_voting_loop`** periodically calls **`await asyncio.to_thread(self.voting.collect_finalized)`**.
3. **`on_finalize`** → **`_on_vote_finalized`**: `request_delete` losers, **`mark_winner` + `release`** winners (see **`VoteResult`** fields).
4. **`on_drop`** → **`_on_track_dropped`**: **`release`** for each buffered observation (frames kept in MinIO). **`request_delete`** / rename only from **`_on_vote_finalized`** losers.

Ensure **`vote_window_seconds` / `min_observations`** in **`UploaderConfig`** match product expectations (`README` / **`configs`**).

---

## Time series table

Track `(cam=11, track=7)` with `vote_window_seconds=3`, `min_observations=2`:

| Wall time (s) | Event | Buffer state | Callback |
|---------------|-------|--------------|----------|
| 0.5 | `add("ABC12", conf=0.99, …)` | window 0: 1 obs | — |
| 1.2 | `add("ABC12", …)` | window 0: 2 obs | — |
| 2.0 | `add("XYZ99", …)` | window 0: 3 obs (2×ABC, 1×XYZ) | — |
| 3.0 | `collect_finalized` closes window 0 | — | `on_finalize`: ABC12 wins (2/3) |
| 3.1 | Server deletes XYZ frame, protects ABC frames | — | WebSocket `is_final` |
| 3.5 | `add("ABC12", …)` | window 1: fresh buffer | — |
| 4.0 | `add("ABC12", …)` | window 1: 2 obs | — |
| 6.0 | Window 1 closes | — | `on_finalize` if majority |

If window closes with `< min_observations` → `on_drop` (release refs, keep MinIO objects).

---

## Related files

| File | Role |
|------|------|
| [`src/aysnc_server.py`](../src/aysnc_server.py) | Wires `PlateVotingAggregator`, callbacks, voting loop |
| [`docs/MINIO_CLEANER.md`](MINIO_CLEANER.md) | Reference counting for safe deletes |
| [`src/minio_cleaner.py`](../src/minio_cleaner.py) | `register` / `request_delete` / `mark_winner` / `release` |
| [`src/training.py`](../src/training.py) | May embed similar voting + cleaner flows |

---

*Document aligned with `src/voting.py` as of the repository version containing this file.*
