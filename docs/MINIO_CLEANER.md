# MinIO Cleaner (`src/minio_cleaner.py`)

This document describes **`MinioCleaner`**: why it exists, how reference counting and winner protection work, and what each method does. It sits between **plate voting** and **MinIO storage** so the service never deletes an annotated frame that another track still needs.

**Source:** [`src/minio_cleaner.py`](../src/minio_cleaner.py)

---

## Table of contents

1. [Purpose](#purpose)
2. [Problem it solves](#problem-it-solves)
3. [How it fits in the pipeline](#how-it-fits-in-the-pipeline)
4. [Architecture diagrams](#architecture-diagrams)
5. [Data structures](#data-structures)
6. [Module-level symbols](#module-level-symbols)
7. [Class and API reference](#class-and-api-reference)
8. [Decision flow for `request_delete`](#decision-flow-for-request_delete)
9. [Worked examples](#worked-examples)
10. [Logging and metrics output](#logging-and-metrics-output)
11. [Thread safety](#thread-safety)
12. [Related files](#related-files)

---

## Purpose

**`MinioCleaner`** is a **reference-counted** helper that:

- **Registers** which `(cam_id, track_id)` pairs reference a given MinIO object key (one JPEG path).
- **Deletes** that object from MinIO **only when** no track still references it **and** the key was never marked as a **vote winner** (protected).
- **Protects** keys used by winning votes so they are **never** removed, even after all references are released.

All deletions go through the same MinIO **client** and **bucket** as uploads (typically `MinioFrameStore` in [`src/minio_uplaoder.py`](../src/minio_uplaoder.py)).

---

## Problem it solves

The async server uploads **one annotated JPEG per camera per processing cycle** and assigns the **same MinIO key** to **every** high-confidence plate observation on that frame. Each observation is a distinct `(cam_id, track_id)`.

One image may show **multiple** vehicles (multiple tracks). If track **A** loses the vote for its window but track **B** appears on the **same frame** and wins, you must **not** delete the object when cleaning up A’s losing observation: B still needs that file.

`MinioCleaner` addresses this by:

1. **`register(key, cam_id, track_id)`** — each observation adds a reference to `key`.
2. **`request_delete(...)`** for losers — removes that track’s reference; deletes only if **no references remain** and the key is **not** in `_protected`.
3. **`mark_winner(key)`** — keys that contributed to a **winning** vote are **permanently protected** from deletion.
4. **`release(...)`** for winners — drops the reference without attempting deletion.

---

## How it fits in the pipeline

Typical wiring in **`LicensePlateServer`** ([`src/aysnc_server.py`](../src/aysnc_server.py)):

| Phase | Cleaner calls |
|--------|----------------|
| After upload + OCR, per observation | `register(key, cam_id, track_id)` |
| Vote window finalizes — **losers** | `request_delete(key, cam_id, track_id, reason=...)` |
| Vote window finalizes — **winners** | `mark_winner(key)` then `release(key, cam_id, track_id)` |
| Track dropped / idle | `request_delete` for buffered observations |

```mermaid
sequenceDiagram
    participant Pipe as Tracking pipeline
    participant Vote as PlateVotingAggregator
    participant Clean as MinioCleaner
    participant M as MinIO

    Pipe->>Clean: register(key, cam, track) for each observation
    Note over Pipe,M: JPEG uploaded separately; same key for all plates on that cam frame

    Vote->>Clean: request_delete(key, cam, track) for losing obs
    alt key protected or other refs remain
        Clean-->>Vote: skip delete (log [CLEAN][SKIP])
    else safe to delete
        Clean->>M: remove_object(bucket, key)
        Clean-->>Vote: deleted (log [CLEAN] deleted ...)
    end

    Vote->>Clean: mark_winner(key) for winning obs
    Vote->>Clean: release(key, cam, track) for winning obs
    Note over Clean: Protected keys are never deleted by request_delete
```

---

## Architecture diagrams

### High-level role

```mermaid
flowchart LR
    subgraph Upload
        IMG[Annotated JPEG]
        KEY[MinIO object key]
    end

    subgraph Tracks
        T1["(cam₁, track₁)"]
        T2["(cam₁, track₂)"]
    end

    IMG --> KEY
    T1 -.->|register| REFS[Refs per key]
    T2 -.->|register| REFS

    REFS --> MC[MinioCleaner]
    WIN[mark_winner] --> MC
    REL[release / request_delete] --> MC
    MC -->|remove_object when safe| MINIO[(MinIO bucket)]
```

### References vs protection

```mermaid
flowchart TB
    subgraph Per key
        R["_refs[key] = set of (cam_id, track_id)"]
        P["_protected contains key?"]
    end

    R -->|"empty and not protected"| DEL[Eligible for delete at end of request_delete]
    R -->|"non-empty"| KEEP1[Other tracks still hold the key — skip delete]
    P -->|"yes"| KEEP2[Winner protected — skip delete]
```

---

## Data structures

| Member | Conceptual type | Meaning |
|--------|-----------------|--------|
| `minio_store` | `Any` | Object with `.client` (`Minio`) and `.bucket` (`str`) |
| `_refs` | `dict[str, set[tuple[int,int]]]` | Per key, which `(cam_id, track_id)` pairs reference it |
| `_protected` | `set[str]` | Keys never deleted after `mark_winner` |
| `_lock` | `threading.Lock` | Guards mutations and `stats()` |
| `_deleted_count` | `int` | Successful `remove_object` calls |
| `_suppressed_count` | `int` | Skipped deletes (protected or still referenced) |

---

## Module-level symbols

| Symbol | Role |
|--------|------|
| **`logger`** | `logging.getLogger("MinioCleaner")` — all `[CLEAN]` messages use this logger |

There is **one** class in this module: **`MinioCleaner`**.

---

## Class and API reference

### `MinioCleaner`

Reference-counted MinIO deletion with winner protection.

#### `__init__(self, minio_store: Optional[Any] = None) -> None`

| Parameter | Description |
|-----------|-------------|
| `minio_store` | Optional. Must expose `client` (MinIO SDK) and `bucket` (string) for `_delete`. If `None`, deletes are skipped (`[CLEAN][DRY]`).

Initializes empty `_refs`, `_protected`, counters, and `threading.Lock`.

---

#### `register(self, key: str, cam_id: int, track_id: int) -> None`

| Behavior | Detail |
|----------|--------|
| **Purpose** | Record that `(cam_id, track_id)` references `key`. |
| **Implementation** | Under lock: `_refs.setdefault(key, set()).add((int(cam_id), int(track_id)))`. |
| **Guard** | No-op if `key` is falsy. |

Call **once per observation** when a frame is uploaded and tied to voting.

---

#### `mark_winner(self, key: str) -> None`

| Behavior | Detail |
|----------|--------|
| **Purpose** | Permanently protect `key` from `request_delete`-driven removal. |
| **Implementation** | Under lock: `_protected.add(key)`. |
| **Guard** | No-op if `key` is falsy. |

Call for each winning observation’s `minio_key` when a vote window finalizes.

---

#### `release(self, key: str, cam_id: int, track_id: int) -> None`

| Behavior | Detail |
|----------|--------|
| **Purpose** | Remove `(cam_id, track_id)` from `_refs[key]` without calling MinIO. |
| **Implementation** | `discard` the pair; `pop` key from `_refs` if the set becomes empty. |
| **Guard** | No-op if `key` falsy or key missing from `_refs`. |

Used after **`mark_winner`** for winning observations so reference sets stay accurate without treating winners as losers.

---

#### `request_delete(self, key: str, cam_id: int, track_id: int, reason: str = "vote_loser") -> bool`

| Behavior | Detail |
|----------|--------|
| **Purpose** | Drop this track’s reference; **delete** the object if safe. |
| **Returns** | `True` only if `remove_object` ran and succeeded. |

**Steps (all under lock):**

1. Remove `(cam_id, track_id)` from `_refs[key]`; remove key from dict if set empty.
2. If `key in _protected`: increment `_suppressed_count`, log `[CLEAN][SKIP] ... protected`, return `False`.
3. If any refs remain for `key`: increment `_suppressed_count`, log `[CLEAN][SKIP] ... still held by [...]`, return `False`.
4. Else call `_delete(key, reason)`; on success increment `_deleted_count` and return `True`.

**Guard:** Returns `False` immediately if `key` is falsy.

---

#### `stats(self) -> Dict[str, Any]`

Thread-safe snapshot for metrics (e.g. embedded in `get_fps_metrics()`):

| Key | Meaning |
|-----|--------|
| `tracked_keys` | `len(_refs)` — keys with at least one active reference |
| `protected_keys` | `len(_protected)` |
| `deleted_total` | Cumulative successful deletes |
| `suppressed_total` | Cumulative suppressed delete attempts |

---

#### `_delete(self, key: str, reason: str) -> bool` *(internal)*

| Step | Outcome |
|------|--------|
| No `minio_store` | Log `[CLEAN][DRY]`, return `False` |
| Missing `client` or `bucket` | Log warning, return `False` |
| `client.remove_object(bucket, key)` success | Log `[CLEAN] deleted ... reason=...`, return `True` |
| Exception | Log `[CLEAN] delete failed ...`, return `False` |

---

## Decision flow for `request_delete`

```mermaid
flowchart TD
    A[request_delete] --> B{key empty?}
    B -->|yes| Z[return False]
    B -->|no| C[Remove ref from _refs]
    C --> D{key in _protected?}
    D -->|yes| E[suppressed++; log SKIP protected; return False]
    D -->|no| F{other refs exist?}
    F -->|yes| G[suppressed++; log SKIP still held; return False]
    F -->|no| H[_delete]
    H --> I{success?}
    I -->|yes| J[deleted++; return True]
    I -->|no| K[return False]
```

---

## Worked examples

### A — Single track, loses

1. `register("cam_1/2026-05-20/1000.jpg", 1, 42)`
2. Window finalizes; track loses.
3. `request_delete(..., reason="window=0_lost_to='ABC123'")`
4. No refs left, not protected → **object deleted**.

### B — Two tracks, same JPEG; one loses, one wins

1. `register(key, 1, 10)` and `register(key, 1, 11)`.
2. Track 10 loses first: `request_delete(key, 1, 10, ...)` → ref `(1,11)` remains → **`[CLEAN][SKIP] still held`**.
3. Track 11 wins: `mark_winner(key)`, `release(key, 1, 11)`. Key stays in `_protected`; file **never** removed by cleaner afterward.

### C — Winners only

1. After `register`, finalize with `mark_winner` + `release` for each winning observation.
2. `_protected` retains the key; no successful `request_delete` on that key.

---

## Logging and metrics output

### Example log lines (from implementation)

```
[CLEAN] deleted cam_11/2026-05-18/….jpg reason=window=0_lost_to='ABC123'
[CLEAN][SKIP] key=cam_1/…/….jpg reason=… — protected by another winner
[CLEAN][SKIP] key=cam_1/…/….jpg reason=… — still held by [cam1/track2,cam1/track3]
[CLEAN][DRY] key=… reason=… (no minio_store)
[CLEAN] cannot delete … (missing client/bucket)
[CLEAN] delete failed key=… reason=… err=…
```

### Example `stats()` output

```json
{
  "tracked_keys": 3,
  "protected_keys": 12,
  "deleted_total": 150,
  "suppressed_total": 40
}
```

In **`LicensePlateServer.get_fps_metrics()`**, this appears under **`cleaner`** when exposed via HTTP.

---

## Thread safety

**`threading.Lock`** wraps every public method that mutates or reads shared state (including `stats()`). This matches use from **executor / thread** paths (e.g. uploads, heavy tracking) and **async** voting callbacks that may interleave.

---

## Time series table

Shared MinIO key `cam_11/2026-06-07/123.jpg` referenced by two tracks on the same frame:

| Time | Event | `_refs[key]` | `_protected` | MinIO object |
|------|-------|--------------|--------------|--------------|
| T+0 | `register(key, cam=11, track=7)` | `{7}` | — | exists |
| T+0 | `register(key, cam=11, track=8)` | `{7, 8}` | — | exists |
| T+3 s | Vote: track 7 wins, track 8 loses | — | — | — |
| T+3 s | `mark_winner(key)` for track 7 | `{7, 8}` | `{key}` | exists |
| T+3 s | `request_delete(key, track=8)` | `{7}` | `{key}` | exists (suppressed: still held) |
| T+3 s | `release(key, track=8)` | `{7}` | `{key}` | exists |
| T+6 s | Track 7 window ends, `release(key, track=7)` | `{}` | `{key}` | exists (protected) |

Losers are deleted only when `request_delete` runs with **zero refs** and key **not protected**.

---

## Related files

| File | Role |
|------|------|
| [`src/minio_uplaoder.py`](../src/minio_uplaoder.py) | `MinioFrameStore` — uploads; provides `client` + `bucket` |
| [`src/aysnc_server.py`](../src/aysnc_server.py) | `register` / `mark_winner` / `release` / `request_delete` wiring |
| [`src/voting.py`](../src/voting.py) | Produces winner/loser observations for callbacks |
| [`src/checking.py`](../src/checking.py) | Alternate integration path |
| [`src/training.py`](../src/training.py) | Training integration |
| [`README.md`](../README.md) | Short overview of reference-counted deletes |

---

*Document aligned with `src/minio_cleaner.py` as of the repository version containing this file.*
