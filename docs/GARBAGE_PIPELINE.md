# Garbage pipeline (low-confidence plate recovery)

This document describes the **garbage pipeline**: a secondary OCR path for plates that are detected and read, but with confidence below the main voting threshold. Those crops are colour-toggled with K-means, re-run through the same TensorRT OCR engine, and — when the second pass is strong enough — saved to a separate MinIO bucket named `garbage` for human review.

**Source files:**

- [`src/aysnc_server.py`](../src/aysnc_server.py) — `_process_garbage_pipeline()`, `_upload_to_garbage()`
- [`src/kmeans_toggler.py`](../src/kmeans_toggler.py) — `KMeansColorToggler`

---

## Table of contents

1. [Why this exists](#why-this-exists)
2. [Where it runs in the server](#where-it-runs-in-the-server)
3. [Confidence routing](#confidence-routing)
4. [End-to-end flow](#end-to-end-flow)
5. [KMeans colour toggling](#kmeans-colour-toggling)
6. [Configuration](#configuration)
7. [MinIO garbage bucket layout](#minio-garbage-bucket-layout)
8. [Logging](#logging)
9. [What the garbage pipeline does not do](#what-the-garbage-pipeline-does-not-do)
10. [Related files](#related-files)

---

## Why this exists

The main server path only accepts OCR results with confidence **≥ `confidence_threshold`** (default **0.94**). Plates that fall just below that bar are often still readable — glare, blur, or low contrast can suppress the first OCR score without making the plate useless.

The garbage pipeline targets that gap:

1. Take plates whose **first** OCR confidence is in **[0.80, 0.94)**.
2. Convert the plate crop to a high-contrast black/white image (K-means toggle).
3. Run **the same** `recognizer_gpu.py` / TensorRT OCR model again on the toggled crop.
4. If the **second** confidence is **> 0.90**, upload the toggled image to the **`garbage`** MinIO bucket.

Nothing from this path enters voting or the live WebSocket dashboard. It is a side channel for recovery and manual inspection.

---

## Where it runs in the server

Inside `_run_tracking_pipeline()`, after `PlateTracker.process()` returns and **before** the main `confidence_threshold` filter:

```text
tracker.process(frames)
        │
        ▼
frames_by_cam = { cam_id → frame }
        │
        ▼
_process_garbage_pipeline(tracked_results, frames_by_cam)   ← garbage path
        │
        ▼
valid = [ r for r in tracked_results if conf >= 0.94 ]      ← main path
        │
        ▼
MinIO upload + voting + WebSocket (unchanged)
```

Every processing cycle that produces tracker results will evaluate the garbage rules on **all** tracks, including those that later fail the main threshold.

---

## Confidence routing

| Original OCR confidence | Action |
|-------------------------|--------|
| **≥ 0.94** (`confidence_threshold`) | Normal pipeline: MinIO upload, voting, WebSocket |
| **0.80 – 0.94** (`garbage_conf_lower` … `confidence_threshold`) | K-means toggle → re-OCR → maybe upload to `garbage` bucket |
| **< 0.80** | Ignored by both pipelines |

After toggling, the **re-run** OCR must exceed **`garbage_conf_upper`** (default **0.90**) to trigger a garbage upload:

```text
orig_conf ∈ [0.80, 0.94)  AND  toggled_conf > 0.90  →  upload to garbage/
```

Both bounds are configurable via `UploaderConfig` (see below).

```mermaid
flowchart TD
    TR["PlateTracker OCR result"]
    TR --> HIGH{"conf ≥ 0.94?"}
    HIGH -->|yes| MAIN["Main pipeline\n(vote + dashboard)"]
    HIGH -->|no| LOW{"conf ≥ 0.80?"}
    LOW -->|no| DROP["Skip"]
    LOW -->|yes| TOG["KMeans toggle crop"]
    TOG --> REOCR["Re-run OCR\n(same TensorRT model)"]
    REOCR --> GOK{"toggled_conf > 0.90?"}
    GOK -->|yes| GUP["Upload toggled JPG\nto MinIO garbage bucket"]
    GOK -->|no| LOG["Log only, no upload"]
```

---

## End-to-end flow

For each entry in `tracked_results`:

1. **Filter by original confidence** — skip if `conf < garbage_conf_lower` or `conf >= confidence_threshold`.
2. **Crop the plate** — use `bbox` on the original camera frame from `frames_by_cam[cam_id]`.
3. **Toggle colours** — `KMeansColorToggler.toggle_array(plate_crop)` returns a pure black/white BGR image.
4. **Re-run OCR** — `self.tracker.plate_system.plate_recognition.process_images([toggled_crop])` (same engine as the first pass).
5. **Upload if strong enough** — when `toggled_conf > garbage_conf_upper`, encode the toggled crop as JPEG and `put_object` into the garbage bucket (async via `run_in_executor`).

Key implementation details:

- The garbage MinIO client is a **separate** `MinioFrameStore` instance (`self.garbage_store`) pointing at bucket `garbage`, using the same endpoint/credentials as the main store from `configs/config.yaml`.
- Uploads are **non-blocking** — same pattern as `_background_minio_upload()`.
- If garbage store init fails in `setup()`, `garbage_store` stays `None` and the pipeline silently no-ops.

---

## KMeans colour toggling

Implemented in [`src/kmeans_toggler.py`](../src/kmeans_toggler.py) as `KMeansColorToggler`.

**Algorithm (k = 2):**

1. Convert the plate crop from BGR to RGB.
2. Flatten all pixels and run K-means with 2 clusters.
3. Measure Euclidean distance from each cluster centroid to white `(255, 255, 255)`.
4. The cluster **closer to white** (typically the plate background) → **black** `(0, 0, 0)`.
5. The other cluster (typically characters) → **white** `(255, 255, 255)`.
6. Convert back to BGR for OpenCV / OCR.

This inverts the usual expectation on purpose: background becomes dark and text becomes light, producing a binary image that often improves OCR on washed-out or reflective plates.

**API:**

```python
toggler = KMeansColorToggler(random_state=42)
toggled_bgr = toggler.toggle_array(plate_crop)  # np.ndarray in, np.ndarray out
```

**Dependency:** `scikit-learn` (see `requirements.txt`).

---

## Configuration

Garbage settings live on `UploaderConfig` in [`src/aysnc_server.py`](../src/aysnc_server.py):

| Field | Default | Meaning |
|-------|---------|---------|
| `confidence_threshold` | `0.94` | Main pipeline cutoff (unchanged) |
| `garbage_bucket` | `"garbage"` | MinIO bucket for recovered toggled plates |
| `garbage_conf_lower` | `0.80` | Minimum **original** OCR confidence to attempt toggle |
| `garbage_conf_upper` | `0.90` | Minimum **toggled** OCR confidence to upload |

Example when starting the service via HTTP (`POST /start` body or nested config):

```json
{
  "confidence_threshold": 0.94,
  "garbage_bucket": "garbage",
  "garbage_conf_lower": 0.80,
  "garbage_conf_upper": 0.90
}
```

MinIO connection for the garbage bucket reuses `endpoint`, `access_key`, and `secret_key` from `configs/config.yaml`. The bucket is created automatically if missing (`MinioFrameStore(create_bucket=True)`).

---

## MinIO garbage bucket layout

Object keys follow:

```text
garbage/cam_{cam_id}/{YYYY-MM-DD}/{timestamp_ms}_{toggled_ocr_text}.jpg
```

Example:

```text
garbage/cam_11/2026-06-07/1749283847123_44v99399.jpg
```

Only the **toggled** (black/white) crop is stored, not the full annotated frame. The OCR text in the filename comes from the **second** (post-toggle) recognition pass.

---

## Logging

Look for these log prefixes:

| Log | When |
|-----|------|
| `[GARBAGE] cam=… orig_conf=… toggled_ocr=… toggled_conf=…` | Every plate that passed the lower bound and completed re-OCR |
| `[GARBAGE UPLOAD SUCCESS] …` | Toggled crop uploaded to MinIO |
| `[GARBAGE] OCR failed …` | Re-OCR threw an exception |
| `[GARBAGE] MinIO upload failed …` | Upload error |
| `Garbage MinIO store initialised: bucket=…` | Successful setup |

On startup, `setup()` also logs the configured lower/upper thresholds.

---

## What the garbage pipeline does not do

- **No voting** — toggled results are not added to `PlateVotingAggregator`.
- **No WebSocket broadcast** — the dashboard does not receive garbage-path results.
- **No main-bucket upload** — low-confidence originals are not stored in `detector-frames`.
- **No automatic promotion** — a high toggled confidence does not move a plate into the main pipeline for that cycle; it only lands in the garbage bucket.

The garbage path is intentionally isolated so uncertain recoveries can be reviewed without polluting production vote data.

---

## Time series table

Plate with original OCR confidence **0.87** (in garbage band):

| Step | Time (rel.) | Action | Result |
|------|-------------|--------|--------|
| 1 | T+0 | Tracker returns `{ocr, conf=0.87, bbox}` | Below main 0.94 threshold |
| 2 | T+1 ms | `_process_garbage_pipeline` selects track | In [0.80, 0.94) |
| 3 | T+2 ms | Crop plate from frame | BGR sub-image |
| 4 | T+8 ms | `KMeansColorToggler.toggle_array` | B/W crop |
| 5 | T+25 ms | `recognizer_gpu.process_images([toggled])` | e.g. `("44v99399", 0.95)` |
| 6 | T+26 ms | `toggled_conf > 0.90`? | Yes → schedule upload |
| 7 | T+27 ms | `run_in_executor(_upload_to_garbage)` | Async |
| 8 | T+80 ms | JPEG in `garbage` bucket | `cam_11/.../..._44v99399.jpg` |

Main pipeline at T+1 ms skips this plate for voting (conf < 0.94).

---

## Related files

| File | Role |
|------|------|
| [`src/aysnc_server.py`](../src/aysnc_server.py) | Orchestration, config, MinIO upload |
| [`src/kmeans_toggler.py`](../src/kmeans_toggler.py) | K-means black/white toggle |
| [`src/recognizer_gpu.py`](../src/recognizer_gpu.py) | TensorRT OCR used for both first and second pass |
| [`src/tracker.py`](../src/tracker.py) | Supplies `plate_system.plate_recognition` |
| [`src/minio_uplaoder.py`](../src/minio_uplaoder.py) | `MinioFrameStore` for garbage bucket client |
| [`docs/ASYNC_SERVER.md`](ASYNC_SERVER.md) | Full async server documentation |
