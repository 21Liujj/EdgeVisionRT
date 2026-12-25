"""Minimal TensorRT 10 build/run for static single-batch ONNX (Jetson GPU)."""
import pathlib

import numpy as np
import tensorrt as trt
import torch

_DTYPE = {trt.DataType.FLOAT: torch.float32, trt.DataType.INT64: torch.int64, trt.DataType.INT32: torch.int32}


def static_batch(onnx_path, engine_path):
    """TensorRT static build: pin symbolic input dimensions (batch) to 1 in a side copy."""
    import onnx
    model = onnx.load(str(onnx_path))
    dynamic = False
    for value in model.graph.input:
        for dim in value.type.tensor_type.shape.dim:
            if not dim.HasField('dim_value') or dim.dim_value <= 0:
                dim.dim_value = 1
                dynamic = True
    if not dynamic:
        return pathlib.Path(onnx_path)
    target = pathlib.Path(engine_path).with_suffix('.static.onnx')
    onnx.save(model, str(target))
    return target


def build(onnx_path, engine_path, fp16=True, workspace_mb=1024, log_path=None):
    engine_path = pathlib.Path(engine_path)
    if engine_path.exists():
        return engine_path
    onnx_path = static_batch(onnx_path, engine_path)
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errors = [str(parser.get_error(i)) for i in range(parser.get_num_errors())]
        raise RuntimeError('ONNX_PARSE_FAILED ' + '; '.join(errors[:3]))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb << 20)
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise RuntimeError('ENGINE_BUILD_FAILED')
    engine_path.write_bytes(bytes(blob))
    return engine_path


class Engine:
    """Synchronous single-context runner; returns only after GPU completion."""

    def __init__(self, engine_path):
        runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.engine = runtime.deserialize_cuda_engine(pathlib.Path(engine_path).read_bytes())
        if self.engine is None:
            raise RuntimeError('ENGINE_LOAD_FAILED')
        self.context = self.engine.create_execution_context()
        self.names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.stream = torch.cuda.Stream()
        self.outputs = {}
        for name in self.names:
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                shape = tuple(self.engine.get_tensor_shape(name))
                if any(d < 0 for d in shape):
                    raise RuntimeError(f'DYNAMIC_OUTPUT_UNSUPPORTED {name} {shape}')
                self.outputs[name] = torch.empty(shape, dtype=_DTYPE[self.engine.get_tensor_dtype(name)],
                                                 device='cuda')

    def upload(self, feeds):
        """Host to device copy; the returned tensors must stay alive until the stream is synchronised."""
        held = {}
        for name, value in feeds.items():
            tensor = torch.from_numpy(np.ascontiguousarray(value)).cuda()
            if tuple(tensor.shape) != tuple(self.engine.get_tensor_shape(name)):
                raise ValueError(f'INPUT_SHAPE_MISMATCH {name}')
            held[name] = tensor
        return held

    def enqueue(self, tensors):
        """Bind device tensors and launch on self.stream. Outputs are valid only after that stream
        completes and are overwritten by the next call."""
        for name, tensor in tensors.items():
            self.context.set_tensor_address(name, tensor.data_ptr())
        for name, tensor in self.outputs.items():
            self.context.set_tensor_address(name, tensor.data_ptr())
        self._held = tensors
        if not self.context.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError('ENGINE_EXECUTE_FAILED')
        return self.outputs

    def download(self):
        return {name: tensor.cpu().numpy() for name, tensor in self.outputs.items()}

    def __call__(self, feeds):
        held = self.upload(feeds)
        torch.cuda.synchronize()  # inputs uploaded on the default stream
        self.enqueue(held)
        self.stream.synchronize()
        return self.download()
