# TensorRT OCR (`src/recognizer_gpu.py`)

**Source:** [`src/recognizer_gpu.py`](../src/recognizer_gpu.py)

RobustScanner license-plate OCR via TensorRT. Used by the production pipeline (`run_yolo_gpu` → `tracker` → garbage re-OCR).

---

## Purpose

`LicensePlateRecognition` preprocesses plate crops, runs the TRT engine, and decodes logits into `(text, confidence)` pairs.

---

## UML class diagram

```mermaid
classDiagram
    class LicensePlateRecognition {
        +str model_path
        +TensorRTInferenceSession inference_session
        +SARLabelDecode postprocess_op
        +list rec_image_shape
        +int rec_batch_num
        +__init__(model_path, character_dict_path, use_gpu, gpu_id)
        +resize_norm_img_sar(img, image_shape) tuple
        +preprocess_images(img_list) tuple
        +process_images(img_list) List~tuple~
        +__call__(img_list) List~tuple~
    }
    class TensorRTInferenceSession {
        +run(input_dict) List~ndarray~
    }
    class SARLabelDecode {
        +__call__(preds) List~tuple~
    }
    LicensePlateRecognition --> TensorRTInferenceSession : uses
    LicensePlateRecognition --> SARLabelDecode : postprocess
```

---

## Flowchart

```mermaid
flowchart TD
    IN["img_list: BGR crops"] --> SORT["Sort by aspect ratio"]
    SORT --> BATCH["Chunk by rec_batch_num (6)"]
    BATCH --> PRE["preprocess_images\nresize + normalize + pad"]
    PRE --> TRT["TensorRTInferenceSession.run\nx, data_0, data_1"]
    TRT --> DEC["SARLabelDecode(preds)"]
    DEC --> OUT["List of (text, confidence)"]
```

---

## Time series table

Typical `process_images([crop])` call from tracker (single crop, static batch=1 engine):

| Step | Time (rel.) | Action | Input | Output |
|------|-------------|--------|-------|--------|
| 1 | T+0 ms | Validate inputs | `[crop]` BGR ndarray | — |
| 2 | T+0 ms | Sort by width/height ratio | crop list | sorted indices |
| 3 | T+1 ms | `resize_norm_img_sar` | crop H×W×3 | padded `[1,3,48,160]` float32 |
| 4 | T+2 ms | Build `valid_ratios`, `word_positions` | — | auxiliary tensors |
| 5 | T+3 ms | `inference_session.run` | input dict | logits `[1,T,C]` |
| 6 | T+15 ms | `SARLabelDecode` | logits | `("44v99399", 0.97)` |
| 7 | T+16 ms | Map back to original order | — | `[[text, conf]]` |

*Inference time dominates (~10–50 ms depending on GPU and engine.)*

---

## Key API

| Method | Returns |
|--------|---------|
| `process_images(img_list)` | `List[[str, float]]` per image |
| `resize_norm_img_sar(img, shape)` | Normalized CHW tensor + metadata |

**Dependencies:** `src/trt_loader.py`, `src/decoder.py`

**Related:** [RUN_YOLO_GPU.md](RUN_YOLO_GPU.md), [TRT_LOADER.md](TRT_LOADER.md), [DECODER.md](DECODER.md)
