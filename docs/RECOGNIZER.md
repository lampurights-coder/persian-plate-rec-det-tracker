# ONNX OCR (`src/recognizer.py`)

**Source:** [`src/recognizer.py`](../src/recognizer.py)

Same RobustScanner API as `recognizer_gpu.py` but backed by **ONNX Runtime** instead of TensorRT. Used by the legacy `run_yolo.py` → `server.py` path.

---

## UML class diagram

```mermaid
classDiagram
    class LicensePlateRecognition {
        +ONNXInferenceSession inference_session
        +SARLabelDecode postprocess_op
        +process_images(img_list) List~tuple~
    }
    class ONNXInferenceSession {
        +run(input_data) List~ndarray~
    }
    LicensePlateRecognition --> ONNXInferenceSession
    LicensePlateRecognition --> SARLabelDecode
```

---

## Flowchart

```mermaid
flowchart LR
    CROPS["Plate crops"] --> PRE["preprocess_images"]
    PRE --> ORT["ONNXInferenceSession.run"]
    ORT --> SAR["SARLabelDecode"]
    SAR --> TXT["(text, confidence)"]
```

---

## Time series table

| Step | Time (rel.) | Action | Notes |
|------|-------------|--------|-------|
| 1 | T+0 | Load / warm session (once at init) | CUDA or CPU provider |
| 2 | T+0 | Sort crops by aspect ratio | Same as GPU variant |
| 3 | T+1 | Preprocess batch | SAR resize + pad to 160 width |
| 4 | T+5 | `session.run` | ONNX Runtime forward pass |
| 5 | T+20 | Decode labels | Mean confidence per sequence |

---

## Production vs legacy

| | `recognizer_gpu.py` | `recognizer.py` |
|--|---------------------|-----------------|
| Backend | TensorRT + CuPy | ONNX Runtime |
| Used by | `run_yolo_gpu`, tracker | `run_yolo`, `server.py` |
| GPU | Required (TRT) | Optional (CUDA EP) |

**Related:** [INFERENCE.md](INFERENCE.md), [RUN_YOLO.md](RUN_YOLO.md), [SERVER_LEGACY.md](SERVER_LEGACY.md)
