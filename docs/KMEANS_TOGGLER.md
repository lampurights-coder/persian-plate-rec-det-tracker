# K-means colour toggler (`src/kmeans_toggler.py`)

**Source:** [`src/kmeans_toggler.py`](../src/kmeans_toggler.py)

Binarizes plate crops (black/white) for the garbage OCR recovery path.

---

## UML class diagram

```mermaid
classDiagram
    class KMeansColorToggler {
        +int random_state
        +toggle_array(img_bgr) ndarray
        -_dist_to_white(rgb) float
    }
```

---

## Flowchart

```mermaid
flowchart TD
    BGR["BGR plate crop"] --> RGB["BGR → RGB"]
    RGB --> FLAT["Flatten pixels N×3"]
    FLAT --> KM["KMeans k=2"]
    KM --> DIST["Distance each centroid to white"]
    DIST --> MAP["Closer-to-white cluster → black\nOther cluster → white"]
    MAP --> BGR2["RGB → BGR output"]
```

---

## Time series table

One `toggle_array(crop)` in garbage pipeline:

| Step | Time (rel.) | Operation |
|------|-------------|-----------|
| 1 | T+0 | Validate non-empty crop |
| 2 | T+0.5 ms | BGR→RGB, reshape to pixel list |
| 3 | T+2 ms | `KMeans.fit_predict` (CPU) |
| 4 | T+5 ms | Assign black/white per cluster label |
| 5 | T+5.5 ms | Reshape + RGB→BGR |
| 6 | T+6 ms | Return toggled crop → re-OCR |

**Called from:** `LicensePlateServer._process_garbage_pipeline`.

**Related:** [GARBAGE_PIPELINE.md](GARBAGE_PIPELINE.md), [ASYNC_SERVER.md](ASYNC_SERVER.md)
