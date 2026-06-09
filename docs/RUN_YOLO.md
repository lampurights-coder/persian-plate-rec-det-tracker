# ONNX detect+OCR facade (`src/run_yolo.py`)

**Source:** [`src/run_yolo.py`](../src/run_yolo.py)

Legacy mirror of `run_yolo_gpu.py` using ONNX recognition instead of TensorRT.

---

## UML class diagram

```mermaid
classDiagram
    class LicensePlateSystem {
        +LicensePlateBatchDetector plate_detector
        +LicensePlateRecognition plate_recognition
        +__call__(car_img) tuple
    }
    note for LicensePlateSystem "recognizer.py (ONNX)\nnot recognizer_gpu.py"
```

---

## Flowchart

```mermaid
flowchart TD
    IMG["Input image"] --> DET["YOLO detect + crop"]
    DET --> OCR["ONNX LicensePlateRecognition"]
    OCR --> OUT["ocr_results, bbox_plates"]
```

---

## Time series table

| Step | Time (rel.) | Backend | Notes |
|------|-------------|---------|-------|
| 1 | T+0 | YOLO TRT/Ultralytics | Same detector as GPU stack |
| 2 | T+25 ms | ONNX Runtime | OCR via `recognizer.py` |
| 3 | T+50 ms | — | Return tuple |

**Used by:** [`server.py`](SERVER_LEGACY.md) only — not the production async server.

**Related:** [RECOGNIZER.md](RECOGNIZER.md), [SERVER_LEGACY.md](SERVER_LEGACY.md)
