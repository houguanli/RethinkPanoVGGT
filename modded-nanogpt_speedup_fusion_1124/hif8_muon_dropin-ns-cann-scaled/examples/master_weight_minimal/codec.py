# Reference codec copied from moun_companding/clean_muon/master_weight.py.
# Format v1 is kept unchanged, including its documented zero-cell limitation.
"""HiF8 + INT16 master-weight representation from the unified design, sections 3–4.

Reference tensor operations run on the input NPU. They are for initialization and
numerical checks, not the timed fused implementation. q contains native HiF8 bytes.
Encoding scale multiplies weights; GEMM therefore consumes its reciprocal.
"""

from dataclasses import dataclass
import math

import torch


@dataclass
class MasterWeight:
    q: torch.Tensor
    rho: torch.Tensor
    scale: torch.Tensor
    version: int = 0
    format_version: int = 1

    def storage_bytes(self):
        return sum(t.numel() * t.element_size() for t in (self.q, self.rho, self.scale))


def _mantissa_bits(e):
    mb = torch.where(e.abs() <= 7, 2, 1)
    mb = torch.where(e.abs() <= 3, 3, mb)
    return torch.where((e >= -22) & (e <= -16), 0, mb)


def _floor_log2(a):
    # On this 950 stack frexp falls back to CPU. Reinterpretation is a device
    # view; integer shifts/masks execute on NPU and are checked by golden vectors.
    return ((a.contiguous().view(torch.int32) >> 23) & 255) - 127


def _power_of_two(e):
    # All format/gap powers are normal FP32. Unsupported extreme scales fail validation.
    return ((e.to(torch.int32) + 127) << 23).contiguous().view(torch.float32)


def _with_sign(a, original):
    return torch.where(original < 0, -a, a)


def quant_hif8(x):
    """S1 nearest, ties away from zero; output is FP32 codepoint values."""
    a = x.float().abs()
    safe = torch.where((a >= 2.**-23) & (a < 40960), a, torch.ones_like(a))
    e = _floor_log2(safe)
    e = torch.where(e == -23, -22, e)
    spacing = _power_of_two(e - _mantissa_bits(e))
    rounded = torch.floor(safe / spacing + 0.5) * spacing
    result = torch.where(a < 2.**-23, 0., rounded)
    result = torch.where(a >= 40960, float("inf"), result)
    result = _with_sign(result, x)
    return torch.where(torch.isnan(x), x, result)


def hif8_gaps(positive_codepoint):
    """Exact lower/upper gaps; zero uses a safe temporary and is handled by split/merge."""
    a = torch.where(positive_codepoint > 0, positive_codepoint, 1.)
    e = _floor_log2(a)
    up = _power_of_two(e - _mantissa_bits(e))
    first = a == _power_of_two(e)
    down = torch.where(first, _power_of_two(e - 1 - _mantissa_bits(e - 1)), up)
    return torch.where(e <= -22, a, down), up


def encode_codepoints(values):
    """Pack already-rounded codepoints into native HiF8 carrier bytes, using NPU arithmetic."""
    a = values.abs()
    e = _floor_log2(torch.where((a > 0) & torch.isfinite(a), a, 1.))
    mb = _mantissa_bits(e)
    power = _power_of_two(e)
    fraction = torch.round((a / power - 1) * _power_of_two(mb)).to(torch.int32)
    magnitude = e.abs()
    payload = 8 + fraction
    for lower, prefix, shift, sign_bit in ((1, 16, 3, 1), (2, 32, 3, 2),
                                           (4, 64, 2, 4), (8, 96, 1, 8)):
        layout = prefix + ((magnitude - lower + (e < 0).int() * sign_bit) << shift) + fraction
        payload = torch.where(magnitude >= lower, layout, payload)
    payload = torch.where((e >= -22) & (e <= -16), e + 23, payload)
    payload = torch.where(a == 0, 0, payload)
    payload = torch.where(torch.isinf(a), 0x6f, payload)
    code = payload | ((values < 0).int() * 128)
    return torch.where(torch.isnan(values), 0x80, code).to(torch.uint8)


def decode_codepoints(q):
    """Decode native HiF8 bytes directly to FP32; no BF16 master reconstruction."""
    code = q.int()
    p = code & 127
    e = torch.zeros_like(code)
    mantissa = p - 8
    mb = torch.full_like(code, 3)
    for lower, prefix, shift, sign_bit in ((1, 16, 3, 1), (2, 32, 3, 2),
                                           (4, 64, 2, 4), (8, 96, 1, 8)):
        raw = p - prefix
        ep = raw >> shift
        magnitude = lower + (ep & (sign_bit - 1))
        candidate = torch.where((ep & sign_bit) != 0, -magnitude, magnitude)
        use = p >= prefix
        e = torch.where(use, candidate, e)
        mb = torch.where(use, shift, mb)
        mantissa = torch.where(use, raw & ((1 << shift) - 1), mantissa)
    value = (1. + mantissa.float() / _power_of_two(mb)) * _power_of_two(e)
    value = torch.where(p < 8, _power_of_two(p - 23), value)
    value = torch.where(p == 0, 0., value)
    value = torch.where(p == 0x6f, float("inf"), value)
    value = torch.where((code & 128) != 0, -value, value)
    return torch.where(code == 0x80, float("nan"), value)


def make_scale(weight, target_amax=15.):
    """Device FP32 scalar 2**floor(log2(target_amax / amax)); all-zero -> one."""
    if not math.isfinite(target_amax) or not 0 < target_amax < 40960:
        raise ValueError("target_amax must be finite, positive and below 40960")
    amax = weight.float().abs().amax()
    ratio = target_amax / torch.where(amax > 0, amax, 1.)
    result = _power_of_two(_floor_log2(ratio))
    return torch.where(amax > 0, result, 1.).reshape(1)


def validate_scale(scale, weight):
    """Initialization/configuration check with device synchronization; keep outside timed commits."""
    if (scale.dtype != torch.float32 or scale.numel() != 1
            or scale.device != weight.device or not scale.is_contiguous()):
        raise ValueError("weight scale must be one contiguous FP32 scalar on the weight device")
    mantissa = scale.view(torch.int32) & 0x7fffff
    if not bool(((mantissa == 0) & torch.isfinite(scale) & (scale > 0)).all().item()):
        raise ValueError("weight scale must be a finite positive power of two")


@torch.no_grad()
def split_master(weight, *, scale=None, target_amax=15.):
    """Reference initialization: FP32 weight -> actual 1B q + 2B rho + 4B scalar."""
    if weight.device.type != "npu" or weight.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("master initialization requires NPU FP32/BF16 weights")
    w = weight.float()
    s = make_scale(w, target_amax) if scale is None else scale
    a = (w * s).abs()
    q_abs = quant_hif8(a)
    down, up = hif8_gaps(q_abs)
    d = a - q_abs
    half = torch.where(d >= 0, up, down) * .5
    rho = torch.where(q_abs > 0, torch.round(d / half * 32768).clamp(-32768, 32767), 0.)
    return MasterWeight(encode_codepoints(_with_sign(q_abs, w)).contiguous(),
                        rho.to(torch.int16).contiguous(), s)


@torch.no_grad()
def merge_master(state):
    """Diagnostic FP32 reconstruction. Fused commit performs this tile-locally."""
    q = decode_codepoints(state.q)
    down, up = hif8_gaps(q.abs())
    r=state.rho.float()
    half = torch.where(r >= 0, up, down) * .5
    restored = torch.where(q != 0, q.abs() + r * (1./32768) * half, 0.)
    return _with_sign(restored, q) / state.scale
