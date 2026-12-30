"""Probe that a real gradient, CUDA NMS and ORT CUDA kernels execute. No downloads."""
import json
from pathlib import Path
import tempfile


def main():
    import torch
    import torchvision
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import helper as oh

    torch.manual_seed(1230)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    x = torch.arange(32, device='cuda', dtype=torch.float32).view(8, 4)/32
    target = x.sum(dim=1, keepdim=True)
    net = torch.nn.Linear(4, 1, device='cuda')
    optim = torch.optim.SGD(net.parameters(), lr=0.05)
    values = []
    for _ in range(4):
        optim.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(net(x), target)
        loss.backward()
        optim.step()
        values.append(loss.item())
    kept = torchvision.ops.nms(torch.tensor([[0., 0., 1., 1.]]*2, device='cuda'),
                               torch.tensor([1., 0.5], device='cuda'), 0.5)
    if not values[-1] < values[0] or not kept.is_cuda or kept.tolist() != [0]:
        raise RuntimeError('training or NMS failed')

    def spec(name):
        return oh.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [8, 4])
    model = oh.make_model(oh.make_graph(
        [oh.make_node('Add', ['x','x'], ['y'])], 'cuda-check', [spec('x')], [spec('y')]),
        opset_imports=[oh.make_opsetid('', 17)], ir_version=10)
    with tempfile.TemporaryDirectory() as directory:
        opts = ort.SessionOptions()
        opts.enable_profiling = True
        opts.profile_file_prefix = str(Path(directory) / 'ort')
        session = ort.InferenceSession(model.SerializeToString(), opts, providers=['CUDAExecutionProvider'])
        result = session.run(None, {'x': x.cpu().numpy()})[0]
        np.testing.assert_array_equal(result, (x+x).cpu().numpy())
        providers = {event['args']['provider'] for event in json.loads(Path(session.end_profiling()).read_text())
                     if event.get('args', {}).get('op_name') == 'Add' and 'provider' in event['args']}
        if providers != {'CUDAExecutionProvider'}:
            raise RuntimeError('unexpected Add execution provider: '+str(providers))
    print(json.dumps(dict(torch=torch.__version__, cuda=torch.version.cuda, torchvision=torchvision.__version__,
                          device=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
                          loss=values, cuda_nms=kept.tolist(), ort=ort.__version__, add=sorted(providers)),
                     indent=2))


if __name__ == '__main__':
    main()
