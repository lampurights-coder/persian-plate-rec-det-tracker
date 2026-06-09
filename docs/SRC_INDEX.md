# Source module index (`src/`)

Documentation for every Python module under [`src/`](../src/). Each page includes **UML class diagrams**, **flowcharts**, and a **time series table** describing typical execution order.

| Module | Doc | Role |
|--------|-----|------|
| `aysnc_server.py` | [ASYNC_SERVER.md](ASYNC_SERVER.md) | Production orchestrator (async server) |
| `tracker.py` | [TRACKER.md](TRACKER.md) | Multi-camera detect + track + OCR |
| `voting.py` | [VOTING.md](VOTING.md) | Tumbling-window majority vote |
| `frame_gather.py` | [FRAME_GATHER.md](FRAME_GATHER.md) | RTSP capture + frame sync |
| `websocket_manager.py` | [WEBSOCKET_MANAGER.md](WEBSOCKET_MANAGER.md) | WebSocket broadcast |
| `minio_uplaoder.py` | [MINIO_UPLOADER.md](MINIO_UPLOADER.md) | MinIO frame storage |
| `minio_cleaner.py` | [MINIO_CLEANER.md](MINIO_CLEANER.md) | Reference-counted cleanup |
| `run_yolo_gpu.py` | [RUN_YOLO_GPU.md](RUN_YOLO_GPU.md) | GPU detect+OCR facade |
| `run_yolo.py` | [RUN_YOLO.md](RUN_YOLO.md) | ONNX detect+OCR facade (legacy) |
| `detector_yolo.py` | [DETECTOR_YOLO.md](DETECTOR_YOLO.md) | Ultralytics YOLO wrapper |
| `recognizer_gpu.py` | [RECOGNIZER_GPU.md](RECOGNIZER_GPU.md) | TensorRT OCR (RobustScanner) |
| `recognizer.py` | [RECOGNIZER.md](RECOGNIZER.md) | ONNX OCR (legacy) |
| `trt_loader.py` | [TRT_LOADER.md](TRT_LOADER.md) | TensorRT inference session |
| `inference.py` | [INFERENCE.md](INFERENCE.md) | ONNX Runtime session |
| `decoder.py` | [DECODER.md](DECODER.md) | OCR label decode |
| `kmeans_toggler.py` | [KMEANS_TOGGLER.md](KMEANS_TOGGLER.md) | K-means B/W toggle |
| `fps_metrics.py` | [FPS_METRICS.md](FPS_METRICS.md) | Throughput counters |
| `server.py` | [SERVER_LEGACY.md](SERVER_LEGACY.md) | Legacy threaded uploader |
| `checking.py` | [CHECKING.md](CHECKING.md) | Incomplete stub (not used) |

**Cross-cutting:** [GARBAGE_PIPELINE.md](GARBAGE_PIPELINE.md) — garbage recovery path spanning `aysnc_server` + `kmeans_toggler`.

**Production stack:** `plate_server.py` → `aysnc_server` → `tracker` → `run_yolo_gpu` → `detector_yolo` + `recognizer_gpu` + `trt_loader`.

**Legacy stack:** `server.py` → `run_yolo` → `detector_yolo` + `recognizer` + `inference`.
