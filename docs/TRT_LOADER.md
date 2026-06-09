# TensorRT loader (`src/trt_loader.py`)

**Source:** [`src/trt_loader.py`](../src/trt_loader.py)

Low-level TensorRT execution with CuPy pinned memory and async CUDA streams.

---

## UML class diagram

```mermaid
classDiagram
    class HostDeviceMem {
        +ndarray host
        +cupy.ndarray device
        +copy_htod_async(stream)
        +copy_dtoh_async(stream)
    }
    class TensorRTInferenceSession {
        +ICudaEngine engine
        +IExecutionContext context
        +Stream stream
        +dict input_buffers
        +dict output_buffers
        +__init__(engine_path, use_gpu, gpu_id)
        +run(input_dict) List~ndarray~
        -_allocate_buffers()
        -_set_input_shapes()
    }
    TensorRTInferenceSession *-- HostDeviceMem : many
```

---

## Flowchart

```mermaid
flowchart TD
    INIT["__init__(engine_path)"] --> DES["Deserialize TRT engine"]
    DES --> META["Discover input/output tensor names"]
    RUN["run(input_dict)"] --> SHAPE["Set dynamic shapes if needed"]
    SHAPE --> ALLOC["Allocate / resize HostDeviceMem"]
    ALLOC --> H2D["Copy inputs host → device"]
    H2D --> EXEC["context.execute_async_v2"]
    EXEC --> D2H["Copy outputs device → host"]
    D2H --> SYNC["stream.synchronize()"]
    SYNC --> RET["Return numpy outputs"]
```

---

## Time series table

Single `run()` invocation:

| Step | Time (rel.) | Component | Detail |
|------|-------------|-----------|--------|
| 1 | T+0 µs | Shape check | Compare input shapes vs engine |
| 2 | T+50 µs | Buffer alloc | Realloc if dynamic dim changed |
| 3 | T+100 µs | H2D copy | Pinned host → GPU (async) |
| 4 | T+200 µs | TRT execute | Kernel launch on CUDA stream |
| 5 | T+5 ms | D2H copy | Output tensors back to host |
| 6 | T+5.1 ms | Sync | `stream.synchronize()` |
| 7 | T+5.2 ms | Return | List of numpy output arrays |

Supports TRT 8+ (`num_io_tensors`) and legacy binding API.

**Related:** [RECOGNIZER_GPU.md](RECOGNIZER_GPU.md)
