import cupy as cp
import cupyx
import numpy as np
import tensorrt as trt

# ----------------------------------------------------------------------
# Helper for pinned host / device memory (supports multiple buffers)
# ----------------------------------------------------------------------
class HostDeviceMem:
    """Manages a pair of pinned host memory and device memory buffers."""

    def __init__(self, size, dtype):
        self.size = size
        self.dtype = dtype
        self.host = cupyx.zeros_pinned(size, dtype)
        self.device = cp.zeros(size, dtype)

    @property
    def nbytes(self):
        return self.host.nbytes

    @property
    def hostptr(self):
        return self.host.ctypes.data

    @property
    def devptr(self):
        return self.device.data.ptr

    def copy_htod_async(self, stream):
        self.device.data.copy_from_host_async(self.hostptr, self.nbytes, stream)

    def copy_dtoh_async(self, stream):
        self.device.data.copy_to_host_async(self.hostptr, self.nbytes, stream)

# ----------------------------------------------------------------------
# TensorRT Inference Session (supports multiple inputs/outputs)
# ----------------------------------------------------------------------
class TensorRTInferenceSession:
    def __init__(self, engine_path, use_gpu=True, gpu_id=0):
        if not use_gpu:
            raise ValueError("TensorRT requires GPU")
        # cupy automatically uses the correct GPU context (set via CUDA_VISIBLE_DEVICES or cupy.cuda.Device(gpu_id).use())
        cp.cuda.Device(gpu_id).use()

        # Load TRT engine
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            runtime = trt.Runtime(self.logger)
            self.engine = runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError("Failed to load TRT engine")

        self.context = self.engine.create_execution_context()
        self.stream = cp.cuda.Stream(non_blocking=True)

        # Determine TensorRT version style
        self.is_trt10 = hasattr(self.engine, "num_io_tensors")  # TRT 8+
        self.input_names = []
        self.output_names = []
        self.input_buffers = {}  # name -> HostDeviceMem
        self.output_buffers = {}  # name -> HostDeviceMem
        self.bindings = []  # list of device pointers in order required by execute_async_v2

        if self.is_trt10:
            # New API (TRT 8+)
            for i in range(self.engine.num_io_tensors):
                name = self.engine.get_tensor_name(i)
                shape = self.engine.get_tensor_shape(name)
                dtype = trt.nptype(self.engine.get_tensor_dtype(name))
                # For dynamic dimensions, we will resize later; allocate maximum possible?
                # We'll allocate on-the-fly in run() to be safe.
                # Store metadata for now.
                if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                    self.input_names.append(name)
                else:
                    self.output_names.append(name)
                # Store shape info (might be dynamic)
                setattr(self, f"{name}_shape", shape)
        else:
            # Old API (fallback)
            for i in range(self.engine.num_bindings):
                name = self.engine.get_binding_name(i)
                shape = self.engine.get_binding_shape(i)
                dtype = trt.nptype(self.engine.get_binding_dtype(i))
                if self.engine.binding_is_input(i):
                    self.input_names.append(name)
                else:
                    self.output_names.append(name)
                setattr(self, f"{name}_shape", shape)

        # We will allocate buffers on the fly inside run()

    def _allocate_buffers(self, input_shapes):
        """
        Allocate HostDeviceMem buffers for given input shapes.
        Also sets binding addresses and output buffers.
        Returns dict of device pointers for each tensor (for bindings list).
        """
        # Remove old buffers if any
        self.input_buffers.clear()
        self.output_buffers.clear()
        bindings = []

        if self.is_trt10:
            # First allocate input buffers
            for name in self.input_names:
                shape = input_shapes[name]
                size = trt.volume(shape)
                dtype = trt.nptype(self.engine.get_tensor_dtype(name))
                buf = HostDeviceMem(size, dtype)
                self.input_buffers[name] = buf
                bindings.append(buf.devptr)  # order must match engine.get_tensor_name(i)
            # Allocate output buffers (use the engine's output shapes, which may be dynamic)
            for name in self.output_names:
                # Get shape from engine (may contain -1 for dynamic axes)
                shape = self.engine.get_tensor_shape(name)
                # If batch dimension is dynamic, we can infer from input batch size?
                # For simplicity, we assume output shape is determined during inference.
                # We'll allocate with a "maximum" size? Better to reallocate after inference.
                # Simpler: allocate based on the engine shape but replace -1 with 1 (temporary)
                # We will reallocate after the first inference when actual shape is known.
                # However, for RobustScanner the output shape is fixed: [batch, time, classes]
                # Let's assume the shape is fixed; if -1 appears, replace with input batch.
                if -1 in shape:
                    # If batch dim is -1, set it to input batch size
                    batch_size = list(input_shapes.values())[0][0]
                    shape = tuple(s if s != -1 else batch_size for s in shape)
                size = trt.volume(shape)
                dtype = trt.nptype(self.engine.get_tensor_dtype(name))
                buf = HostDeviceMem(size, dtype)
                self.output_buffers[name] = buf
                bindings.append(buf.devptr)
            return bindings
        else:
            # Old API: binding order is fixed
            # We must allocate for all bindings (inputs + outputs) in the same order as engine
            bindings = []
            for name in self.input_names + self.output_names:
                shape = getattr(self, f"{name}_shape", None)
                if name in input_shapes:
                    shape = input_shapes[name]
                elif shape is None:
                    raise RuntimeError(f"Unknown shape for {name}")
                size = trt.volume(shape)
                dtype = trt.nptype(self.engine.get_binding_dtype(self.engine[name]))
                buf = HostDeviceMem(size, dtype)
                if name in self.input_names:
                    self.input_buffers[name] = buf
                else:
                    self.output_buffers[name] = buf
                bindings.append(buf.devptr)
            return bindings

    def run(self, input_dict):
        """
        input_dict: dict {input_name: numpy_array}
        returns list of numpy arrays for outputs (same order as output_names)
        """
        # Prepare input shapes
        input_shapes = {name: arr.shape for name, arr in input_dict.items()}
        # Allocate buffers (if shapes changed, reallocate)
        self.bindings = self._allocate_buffers(input_shapes)

        # Copy inputs to device (asynchronous)
        for name, arr in input_dict.items():
            host_arr = np.ascontiguousarray(arr, dtype=np.float32)
            buf = self.input_buffers[name]
            # Check if allocated size matches; if not, reallocate (simple: just reallocate all)
            if trt.volume(host_arr.shape) != buf.size:
                # Reallocate this buffer
                new_size = trt.volume(host_arr.shape)
                dtype = host_arr.dtype
                new_buf = HostDeviceMem(new_size, dtype)
                self.input_buffers[name] = new_buf
                # Rebuild bindings list
                self.bindings = self._allocate_buffers(input_shapes)
                buf = new_buf
            # Copy to pinned host memory
            buf.host[:host_arr.size] = host_arr.flatten()
            buf.copy_htod_async(self.stream)

        # Set input shapes in context (for TRT 8+)
        if self.is_trt10:
            for name, shape in input_shapes.items():
                self.context.set_input_shape(name, shape)
            # Set tensor addresses
            for i, name in enumerate(self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)):
                self.context.set_tensor_address(name, self.bindings[i])
            # Run inference
            self.context.execute_async_v3(stream_handle=self.stream.ptr)
        else:
            # Old API: set binding shapes
            for i, name in enumerate(self.input_names):
                self.context.set_binding_shape(i, input_shapes[name])
            self.context.execute_async_v2(bindings=self.bindings, stream_handle=self.stream.ptr)

        # Copy outputs back
        for name, buf in self.output_buffers.items():
            buf.copy_dtoh_async(self.stream)

        self.stream.synchronize()

        # Collect results (order according to self.output_names)
        outputs = []
        for name in self.output_names:
            buf = self.output_buffers[name]
            # Reshape to the actual output shape (retrieve from context after inference)
            if self.is_trt10:
                out_shape = self.context.get_tensor_shape(name)
            else:
                out_shape = self.context.get_binding_shape(self.engine[name])
            outputs.append(buf.host[:trt.volume(out_shape)].reshape(out_shape))
        return outputs
