# GPU detect+OCR facade (`src/run_yolo_gpu.py`)

**Source:** [`src/run_yolo_gpu.py`](../src/run_yolo_gpu.py)

Composes YOLO detection and TensorRT OCR into one callable `LicensePlateSystem`.

---

## UML class diagram

```mermaid
classDiagram
    class LicensePlateSystem {
        +LicensePlateBatchDetector plate_detector
        +LicensePlateRecognition plate_recognition
        +__init__(detector_model, recognition_model)
        +__call__(car_img) tuple
    }
    LicensePlateSystem --> LicensePlateBatchDetector
    LicensePlateSystem --> LicensePlateRecognition
```

---

## Flowchart

```mermaid
flowchart LR
    IMG["Image path or BGR array"] --> DET["plate_detector.detect_plate_batch"]
    DET --> CROPS["cropped_plates + bboxes"]
    CROPS --> NORM["Normalize to numpy list"]
    NORM --> OCR["plate_recognition.process_images"]
    OCR --> RES["(ocr_results, bbox_plates)"]
```

---

## Time series table

One `LicensePlateSystem(image)` call:

| Step | Time (rel.) | Module | Action |
|------|-------------|--------|--------|
| 1 | T+0 | detector_yolo | YOLO batch detect |
| 2 | T+25 ms | detector_yolo | Crop plate regions |
| 3 | T+26 ms | run_yolo_gpu | Normalize crop types (path vs ndarray) |
| 4 | T+27 ms | recognizer_gpu | OCR each / batched crops |
| 5 | T+45 ms | — | Return `(results, bbox_plates)` |

Used internally by `PlateTracker._detect_plates` (via `plate_system.plate_detector` and `plate_recognition`).

**Related:** [DETECTOR_YOLO.md](DETECTOR_YOLO.md), [RECOGNIZER_GPU.md](RECOGNIZER_GPU.md), [TRACKER.md](TRACKER.md)
