# YOLO plate detector (`src/detector_yolo.py`)

**Source:** [`src/detector_yolo.py`](../src/detector_yolo.py)

Ultralytics YOLO wrapper for batch plate detection. Shared by GPU and legacy ONNX stacks.

---

## UML class diagram

```mermaid
classDiagram
    class ModelBatch {
        +YOLO model
        +str device
        +int imgsz
        +infer_batch(images, conf, iou) List~dict~
    }
    class LicensePlateBatchDetector {
        +ModelBatch detector
        +int plate_label
        +str output_dir
        +detect_plate_batch(images, thresh) tuple
    }
    LicensePlateBatchDetector *-- ModelBatch
```

---

## Flowchart

```mermaid
flowchart TD
    IN["BGR images or paths"] --> RGB["BGR → RGB"]
    RGB --> PRED["model.predict(batch)"]
    PRED --> PARSE["Parse boxes.xyxy, conf, cls"]
    PARSE --> FILTER{"cls == plate_label\nAND conf >= thresh?"}
    FILTER -->|yes| CROP["Crop plate region"]
    FILTER -->|no| SKIP["Skip"]
    CROP --> OUT["cropped_plates + bboxes"]
```

---

## Time series table

Single-frame `infer_batch([frame])` from tracker:

| Step | Time (rel.) | Event | Output |
|------|-------------|-------|--------|
| 1 | T+0 | Convert BGR→RGB | RGB ndarray |
| 2 | T+1 ms | `YOLO.predict` on GPU | Results object |
| 3 | T+20 ms | Extract xyxy, conf, cls | Raw detections |
| 4 | T+21 ms | Filter by `plate_label` (30) + threshold | Filtered dets |
| 5 | T+22 ms | Return `[{"det": [(x1,y1,x2,y2,conf,cls), ...]}]` | Per-image dict |

Tracker calls `infer_batch` directly; `detect_plate_batch` additionally writes crops to disk when used from CLI.

**Related:** [RUN_YOLO_GPU.md](RUN_YOLO_GPU.md), [TRACKER.md](TRACKER.md)
