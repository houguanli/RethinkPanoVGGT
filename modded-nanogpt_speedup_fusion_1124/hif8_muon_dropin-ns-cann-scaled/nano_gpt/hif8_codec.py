# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
"""Native Ascend HiFloat8 groupwise Muon momentum storage.

Stored state:
    muon_buffer_q:     uint8 payload containing genuine HiFloat8 bit patterns
    muon_buffer_scale: float32 per-group scale

Companding is sign(x)*abs(x)**gamma before quantization, and the inverse
is applied after anti-quantization. Both are controlled by the same environment
settings consumed by Muon; this module also provides explicit function args
for deterministic tests.
"""

import math
import os

import torch

if __package__:
    from . import companding_accel as companding_ops
else:
    import companding_accel as companding_ops

HIF8_INPUT_WEIGHT_MAX = 15.0


def _companding_config(companding=None, gamma=None):
    if companding is None:
        flag = os.environ.get("HIF8_MUON_COMPANDING", "0").strip()
        if flag not in ("0", "1"):
            raise ValueError("HIF8_MUON_COMPANDING must be 0 or 1")
        companding = flag == "1"
    if gamma is None:
        gamma = float(os.environ.get("HIF8_MUON_COMPANDING_GAMMA", "2.0"))
    gamma = float(gamma)
    if not math.isfinite(gamma) or gamma <= 0.0:
        raise ValueError("HIF8_MUON_COMPANDING_GAMMA must be finite and > 0")
    return bool(companding), gamma


def _signed_power(x, gamma):
    return x.sign() * x.abs().pow(gamma)


@torch.no_grad()
def quantize_hif8_momentum(exp_avg, group_size=32, *, companding=None, gamma=None,
                           dst_type_max=HIF8_INPUT_WEIGHT_MAX, implementation=None):
    """Encode FP32 momentum into native Ascend HiFloat8 byte payload plus FP32 group scales.

    The FP32 momentum is flattened and padded to [groups, group_size].
    Padded elements are never exposed on dequantization.
    """
    try:
        import torch_npu
    except ImportError as exc:
        raise RuntimeError("HiFloat8 momentum requires torch_npu on an Ascend NPU") from exc

    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size <= 0:
        raise ValueError(f"group_size must be a positive integer, got {group_size}")
    if exp_avg.numel() == 0:
        raise ValueError("Cannot quantize an empty momentum tensor")
    if exp_avg.device.type != "npu":
        raise RuntimeError(f"HiFloat8 momentum must reside on NPU, got {exp_avg.device}")

    companding, gamma = _companding_config(companding, gamma)
    if not math.isfinite(float(dst_type_max)) or float(dst_type_max) <= 0:
        raise ValueError('dst_type_max must be finite and positive')
    flat = exp_avg.detach().float().contiguous().reshape(-1)
    n_groups = (flat.numel() + group_size - 1) // group_size
    pad_numel = n_groups * group_size - flat.numel()
    if pad_numel:
        flat = torch.nn.functional.pad(flat, (0, pad_numel))
    if companding:
        flat = companding_ops.forward(flat, gamma, impl=implementation)
    grouped = flat.reshape(n_groups, group_size).to(torch.bfloat16)

    try:
        q_data, scale = torch_npu.npu_dynamic_quant(
            grouped,
            dst_type=torch_npu.hifloat8,
            quant_mode="pertoken",
            dst_type_max=float(dst_type_max),
        )
    except (TypeError, RuntimeError) as exc:
        raise RuntimeError(
            "Native HiFloat8 npu_dynamic_quant failed. Check torch_npu/CANN, "
            "NPU model (HiFloat8 requires supported hardware), and API version. "
            "Do not silently substitute INT8: that changes the experiment."
        ) from exc
    if q_data.dtype != torch.uint8:
        raise RuntimeError(f"Expected HiFloat8 uint8 payload, got {q_data.dtype}")
    scale = scale.to(torch.float32).reshape(n_groups).contiguous()
    return q_data.contiguous(), scale


@torch.no_grad()
def dequantize_hif8_momentum(
    q_data, scale, original_shape, *, companding=None, gamma=None, implementation=None
):
    """Recreate FP32 momentum from native HiFloat8 uint8 payload and scales."""
    try:
        import torch_npu
    except ImportError as exc:
        raise RuntimeError("HiFloat8 momentum requires torch_npu on an Ascend NPU") from exc

    companding, gamma = _companding_config(companding, gamma)
    shape = tuple(original_shape)
    n_valid = math.prod(shape)
    if q_data.dtype != torch.uint8 or q_data.ndim != 2:
        raise ValueError("q_data must be 2-D uint8 HiFloat8 payload")
    if scale.numel() != q_data.size(0) or n_valid > q_data.numel():
        raise ValueError("HiFloat8 q/scale/original_shape mismatch")

    if companding and companding_ops.mode_for_inverse(gamma, implementation) == "code256_int32":
        return companding_ops.inverse_codes(q_data, scale, shape, gamma, impl=implementation)

    try:
        restored = torch_npu.npu_anti_quant(
            q_data,
            scale.to(device=q_data.device, dtype=torch.float32),
            dst_dtype=torch.bfloat16,
        )
    except (TypeError, RuntimeError) as exc:
        raise RuntimeError("Native HiFloat8 npu_anti_quant failed") from exc
    restored = restored.reshape(-1)[:n_valid]
    if companding:
        restored = companding_ops.inverse(restored, gamma, impl=implementation)
    else:
        restored = restored.float()
    return restored.reshape(shape)

