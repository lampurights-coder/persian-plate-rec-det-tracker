# ONNX inference session (`src/inference.py`)

**Source:** [`src/inference.py`](../src/inference.py)

Thin wrapper around `onnxruntime.InferenceSession` for the legacy OCR stack.

---

## UML class diagram

```mermaid
classDiagram
    class ONNXInferenceSession {
        +str model_path
        +bool use_gpu
        +int gpu_id
        +InferenceSession session
        +input_names
        +__init__(model_path, use_gpu, gpu_id)
        +run(input_data) List~ndarray~
        -_create_session() InferenceSession
        -_get_input_names()
    }
```

---

## Flowchart

```mermaid
flowchart TD
    INIT["__init__"] --> CHK{"use_gpu?"}
    CHK -->|yes| CUDA["CUDAExecutionProvider"]
    CHK -->|no| CPU["CPUExecutionProvider"]
    CUDA --> SESS["InferenceSession"]
    CPU --> SESS
    RUN["run(input_data)"] --> MAP["Build input name → array dict"]
    MAP --> EXEC["session.run(None, input_dict)"]
    EXEC --> OUT["Output list"]
```

---

## Time series table

| Step | When | Action |
|------|------|--------|
| 1 | Init | Validate model file exists |
| 2 | Init | Create ORT session with provider list |
| 3 | Init | Cache input tensor names |
| 4 | Each `run()` | Map dict or list to named inputs |
| 5 | Each `run()` | Synchronous `session.run` |
| 6 | Return | Raw output tensor list |

**Related:** [RECOGNIZER.md](RECOGNIZER.md)
