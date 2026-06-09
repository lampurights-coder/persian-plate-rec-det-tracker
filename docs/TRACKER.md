# Plate tracker (`src/tracker.py`)

This document describes **`PlateTracker`** and the **standalone CLI** at the bottom of the same file: multi-camera YOLO detection, per-crop OCR, vertical stacking for **one global BotSort** instance, and coordinate mapping back to each camera.

**Source:** [`src/tracker.py`](../src/tracker.py)

---

## Table of contents

1. [Purpose](#purpose)
2. [Design overview](#design-overview)
3. [Architecture diagrams](#architecture-diagrams)
4. [Input and output contract](#input-and-output-contract)
5. [Class `PlateTracker`](#class-platetracker)
6. [Module-level helpers](#module-level-helpers)
7. [Standalone CLI](#standalone-cli)
8. [Dependencies and related files](#dependencies-and-related-files)
9. [Operational notes](#operational-notes)

---

## Purpose

**`PlateTracker`** is the bridge between **synchronised camera frames** and the rest of the pipeline (`LicensePlateServer`, voting, MinIO). It:

- Runs **detection + OCR per camera** (not on a single fused image).
- **Stacks** processable frames into one tall image with configurable **separator strips**.
- Runs **BotSort once** on the stacked image so **`track_id` is unique across all cameras**.
- Maps tracked boxes **back** to **original pixel coordinates** per `cam_id`.
- Leaves **high OCR confidence filtering** to the caller (e.g. server threshold ≈ `0.94`).

---

## Design overview

| Step | What happens |
|------|----------------|
| 1. Filter frames | Keep only `(frame, cam_id)` where `cam_id ∈ self.cam_ids` and frame is not “black” (mean grey ≥ `black_thresh`). |
| 2. Normalise width | Resize each kept frame so all share the **max width** across the batch; record **scale factors** per original frame index. |
| 3. Offsets | Compute **vertical offsets** for stacking (camera index → `y` offset on the synthetic canvas). |
| 4. Detect + OCR | For each resized strip: **`_detect_plates`** → YOLO batches one frame; OCR runs **once per crop** (static TRT batch = 1). Shift detection `y` by that camera’s stack offset. |
| 5. Stack | Build one BGR image from resized strips + `strip_height` gaps. |
| 6. Track | `BotSort.update(combined_dets, stacked_image)` — single tracker, global IDs. |
| 7. Map back | For each track row, find which strip contains `y1`, unscales `(x,y)` to **original resolution**, attach OCR via detection index column. |

**Why stack?** If each camera ran its own tracker, `track_id` would collide across cameras. One BotSort over a partitioned **y-axis** avoids ID clashes.

---

## Architecture diagrams

### End-to-end data flow

```mermaid
flowchart LR
    subgraph Inputs
        F1[cam A frame]
        F2[cam B frame]
    end

    subgraph Filter
        IDS[cam_ids + not black]
    end

    subgraph PerCam["Per camera (resized width W)"]
        YOLO[YOLO infer_batch]
        OCR[OCR per crop]
    end

    subgraph Stack
        CANVAS[Vertical stack + strip gaps]
        DETS[Detections shifted by y-offset]
    end

    BS[BotSort.update]

    F1 --> IDS
    F2 --> IDS
    IDS --> YOLO
    YOLO --> OCR
    YOLO --> DETS
    CANVAS --> BS
    DETS --> BS
    BS --> OUT[List of dicts per track]
```

### `process()` sequence (conceptual)

```mermaid
sequenceDiagram
    participant S as Caller
    participant PT as PlateTracker
    participant LPS as LicensePlateSystem
    participant BS as BotSort

    S->>PT: process([(img, cam_id), ...])
    PT->>PT: filter cam_ids, skip black frames
    PT->>PT: resize to common width, compute offsets
    loop each processable camera
        PT->>LPS: _detect_plates(resized_frame)
        Note over LPS: YOLO then OCR per crop
    end
    PT->>PT: vstack dets, build stacked image
    PT->>BS: update(dets, stacked_image)
    BS-->>PT: tracked rows (global track_id)
    PT->>PT: map boxes + OCR to original coords
    PT-->>S: [ {cam_id, track_id, ocr, confidence, bbox}, ... ]
```

### Coordinate spaces

```mermaid
flowchart TB
    subgraph Original
        O1[cam 0: W0 x H0]
        O2[cam 1: W1 x H1]
    end

    subgraph Resized
        R1[W x H0']
        R2[W x H1']
    end

    subgraph Stacked
        S["Single image W x (H0'+strip+H1'+...)"]
    end

    O1 -->|scale W/W0| R1
    O2 -->|scale W/W1| R2
    R1 --> S
    R2 --> S
    S -->|inverse scale + strip offset| O1
    S -->|inverse scale + strip offset| O2
```

---

## Input and output contract

### Input: `process(frames)`

- **Type:** `List[Tuple[np.ndarray, int]]`
- **Meaning:** BGR `numpy` images paired with **camera id** — same shape as `FrameSynchronizer.get_synchronized()[0]` from [`src/frame_gather.py`](../src/frame_gather.py).
- **Empty / no processable frames:** returns `[]`.

### Output: list of dicts

Each element:

| Field | Type | Description |
|-------|------|-------------|
| `cam_id` | `int` | Camera that owns the detection |
| `track_id` | `int` | BotSort **global** track id |
| `ocr` | `str` | RobustScanner text |
| `confidence` | `float` | OCR confidence (caller may filter, e.g. ≥ 0.94) |
| `bbox` | `[x1, y1, x2, y2]` | Integers in **original** frame pixel coordinates |

**Example:**

```json
[
  {
    "cam_id": 11,
    "track_id": 7,
    "ocr": "44v99399",
    "confidence": 0.9998,
    "bbox": [675, 1087, 845, 1143]
  }
]
```

---

## Class `PlateTracker`

### Constructor

#### `__init__(self, detector_model, recognition_model, cam_ids, *, reid_weights_path=..., device=None, half=False, conf_thresh=0.2, plate_class_id=30, strip_height=50, black_thresh=10)`

| Parameter | Role |
|-----------|------|
| `detector_model` | Path to YOLO TensorRT engine (e.g. `best.engine`) |
| `recognition_model` | Path to RobustScanner TensorRT engine |
| `cam_ids` | Allowed camera ids; others are ignored if present in `frames` |
| `reid_weights_path` | Passed to BotSort constructor; ReID is **disabled** (`with_reid=False`) so heavy ReID use is avoided |
| `device` | `torch.device`; default CUDA if available else CPU |
| `half` | Half precision hint for BotSort |
| `conf_thresh` | Minimum **detection** confidence before a box is cropped and OCR’d |
| `plate_class_id` | Class id stamped on every row passed to BotSort (YOLO-internal plate class id for the tracker) |
| `strip_height` | Black strip height (pixels) between cameras on the stacked canvas |
| `black_thresh` | Mean grey threshold; below → frame treated as black and skipped |

**Side effects:** Builds `LicensePlateSystem` and `BotSort` via `_build_botsort`. Sets `os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")` at module import (helps OpenMP clashes).

---

### ` _build_botsort(self, reid_weights_path, half)`

- Tries **`BotSort(..., with_reid=False)`** first, then falls back without that kwarg if `TypeError` (version compatibility).
- Logs which variant succeeded or raises **`RuntimeError`** if neither works.

---

### `_is_black(self, frame) -> bool`

- Converts BGR to grey and compares **mean intensity** to `black_thresh`.
- Matches server semantics for skipping useless frames.

---

### `_stack_frames(frames, heights, strip_height) -> Optional[np.ndarray]` *(static)*

- Vertically concatenates equally wide frames with **`strip_height`** gaps between strips.
- Returns `None` if `frames` is empty.

---

### `_detect_plates(self, frame) -> Tuple[np.ndarray, List[Tuple[str, float]]]`

- Runs **`infer_batch([frame])`** on the plate detector.
- Filters detections by **plate label** (`plate_system.plate_detector.plate_label`) and **`conf_thresh`**.
- Crops plates, builds **`dets`** as `Nx6` float32: `x1,y1,x2,y2,conf,plate_class_id`.
- OCR: **`process_images([crop])` per crop** — required because TensorRT OCR expects batch size **1**.
- Returns empty `dets` and no OCR pairs if nothing passes filters.
- On OCR exception: logs error and appends `("", 0.0)` for that crop.

---

### `process(self, frames) -> List[Dict[str, Any]]`

Main API used by the server. Increments **`frame_counter`** each call.

**Important implementation details:**

- Only **subset** of indices `proc_idx` is processed; **width `W`** is max width over **all** `input_frames` (including skipped cams), so scaling matches server behaviour when some cams are black or not in `cam_ids`.
- Detections from each resized strip get **`y` shifted** by **`offsets_proc[j]`** before `vstack`.
- **`tracker.update(combined, stacked_proc)`** — `combined` must align with stacked image geometry.
- Each tracked row expects at least 7 elements: `x1,y1,x2,y2,track_id,...`; **`row[7]`** is **`det_idx`** into **`det_ocr`** for OCR text/confidence (if out of range → empty string, 0.0 confidence).
- Matches strip by **`off_p <= y1 < off_p + H_proc[j]`** then inverse-scales coordinates.

On BotSort failure: logs and returns `[]` if no tracks.

---

## Module-level helpers

### `_write_atomic(path, img, quality=90) -> bool` *(CLI only)*

Writes JPEG to a **`.tmp.jpg`** then **renames** to final path for atomic `latest.jpg` updates.

---

### `_draw_results_per_cam(frame, results_for_cam)` *(CLI only)*

Draws green rectangles and labels **`ID:{track_id} {ocr} ({confidence})`** **in-place** on one camera frame, with clamped coordinates.

---

### `main()` *(CLI entry)*

- Parses args: model paths, `config.yaml`, thresholds, **output directory**, live JPEG name, MP4 name, FPS, `--no_video`, `--no_live`.
- Loads **`rtsp_urls`** from config for `cam_ids`.
- Starts **`FrameSynchronizer`**, constructs **`PlateTracker`**, loops:
  - `get_synchronized()` → `tracker.process(frames)`
  - Prints per-track lines; builds **visualisation** stack; optional **`latest.jpg`** and **MP4**.
- On exit: releases writer, logs mean FPS, stops synchroniser.

**Run:** `python -m src.tracker` or `python src/tracker.py` (depending on `PYTHONPATH`).

---

## Time series table

One `process([(cam11_frame, 11), (cam12_frame, 12)])` call:

| Step | Time (rel.) | Action | Output |
|------|-------------|--------|--------|
| 1 | T+0 ms | Filter `cam_ids`, skip black frames | `proc_idx = [0, 1]` |
| 2 | T+1 ms | Resize both frames to common width W | scale factors per cam |
| 3 | T+2 ms | Compute vertical stack offsets | `offsets_proc` |
| 4 | T+3–25 ms | Per cam: YOLO `infer_batch` + OCR per crop | dets + ocr pairs |
| 5 | T+26 ms | Shift detection y by stack offset | global coordinate dets |
| 6 | T+27 ms | Build stacked canvas image | BGR tall image |
| 7 | T+28 ms | `BotSort.update(dets, canvas)` | tracked rows + global IDs |
| 8 | T+30 ms | Map boxes back to original cam coords | `[{cam_id, track_id, ocr, conf, bbox}]` |

OCR is **one TRT call per crop** (static batch=1 engines).

---

## Dependencies and related files

| File / package | Role |
|----------------|------|
| [`src/run_yolo_gpu.py`](../src/run_yolo_gpu.py) | `LicensePlateSystem` — detector + OCR |
| [`src/frame_gather.py`](../src/frame_gather.py) | `FrameSynchronizer` — RTSP + sync (CLI and server) |
| `boxmot.trackers.BotSort` | Multi-object tracker |
| OpenCV | Resize, stack, I/O, drawing |
| PyTorch | Device selection for BotSort |

---

## Operational notes

1. **Detection vs OCR thresholds:** `conf_thresh` applies to **YOLO**; the **server** applies its own **OCR** threshold before voting and upload.
2. **ReID:** Documented as disabled for plates; `reid_weights_path` must still point to a valid path for BotSort init in many versions.
3. **Performance:** OCR is **sequential per crop** by design (static engine batch 1); many plates per frame mean multiple OCR calls.
4. **Frames not in `cam_ids` or black:** Omitted from tracking for that cycle; no results for those cameras.
5. **Environment:** `KMP_DUPLICATE_LIB_OK` reduces risk of duplicate OpenMP runtime errors when mixing native libs.

---

*Document aligned with `src/tracker.py` as of the repository version containing this file.*
