"""Native HiF8 storage codec, retaining native BF16 anti-quant rounding."""

import math

import torch


def encode(momentum, codec):
    import torch_npu
    if momentum.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError("HiF8 momentum supports FP32 and BF16 gradients")
    x = momentum
    group = codec["group_size"]
    if codec["quant_mode"] == "pertoken" and group is not None:
        x = x.reshape(-1)
        padding = (-x.numel()) % group
        if padding:
            x = torch.nn.functional.pad(x, (0, padding))
        x = x.reshape(-1, group)
    else:
        x = x.reshape(-1, x.shape[-1]) if x.ndim >= 2 else x.reshape(1, -1)
    gamma = codec["gamma"]
    if gamma != 1:
        x = x.float()
        x = x.sign() * x.abs().pow(gamma)
    return torch_npu.npu_dynamic_quant(x.to(torch.bfloat16), dst_type=torch_npu.hifloat8,
                                     quant_mode=codec["quant_mode"], dst_type_max=codec["m"])


def decode(q, scale, shape, codec, dtype=torch.float32):
    import torch_npu
    if q.dtype != torch.uint8 or scale.dtype != torch.float32:
        raise TypeError("checkpoint HiF8 carrier must be uint8 and scale must stay FP32")
    if scale.numel() != 1:
        q = q.reshape(-1, q.shape[-1])
        scale = scale.reshape(-1, 1)
    x = torch_npu.npu_anti_quant(q, scale, dst_dtype=torch.bfloat16, src_dtype=torch_npu.hifloat8)
    if codec["gamma"] != 1:
        x = x.float()
        x = x.sign() * x.abs().pow(1.0 / codec["gamma"])
    count = math.prod(shape)
    return x.reshape(-1)[:count].reshape(shape).to(dtype)
