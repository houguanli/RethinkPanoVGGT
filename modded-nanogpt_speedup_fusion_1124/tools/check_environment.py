"""Non-disruptive on-machine environment checks for CANN/TorchNPU."""
import os
import sys
import torch
print('Python', sys.version)
print('Torch', torch.__version__)
try:
    import torch_npu
    print('TorchNPU', torch_npu.__version__)
    print('Device count', torch.npu.device_count())
    if torch.npu.is_available():
        torch.npu.set_device(0)
        x = torch.rand(128, 128, device='npu')
        torch.npu.synchronize()
        print('MatMul NPU', (x @ x).float().mean().item())
        try:
            print('Native HiFloat8 exposed', torch_npu.hifloat8)
        except AttributeError:
            print('Native HiFloat8 dtype not exposed; HiF8 run unsupported')
except Exception as e:
    print('TorchNPU check failed:', repr(e))
    sys.exit(2)
