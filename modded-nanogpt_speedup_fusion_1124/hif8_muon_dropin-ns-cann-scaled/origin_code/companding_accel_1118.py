"""Gamma-3 companding: pow, cube + BF16 LUT, or direct HiF8 code LUT.
No per-step synchronization, profiling, or accuracy diagnostics.
"""
import os
import torch

_IMPL = None
_TABLES = {}
_ANNOUNCED = False


def implementation():
    global _IMPL
    if _IMPL is None:
        _IMPL = os.environ.get('MUON_COMPANDING_IMPL', 'cube_lut').strip().lower()
        if _IMPL not in ('pow', 'cube_lut', 'code256_int32'):
            raise ValueError('MUON_COMPANDING_IMPL must be pow, cube_lut or code256_int32')
    return _IMPL


def announce(gamma):
    global _ANNOUNCED
    mode = implementation()
    if mode != 'pow' and float(gamma) != 3.0:
        raise ValueError('Accelerated companding requires gamma=3; use GAMMA=3 or MUON_COMPANDING_IMPL=pow')
    if not _ANNOUNCED:
        if os.environ.get('RANK', '0') == '0':
            print(f'[COMPANDING_IMPL] impl={mode} gamma={gamma} '
                  'forward_FP32=1 native_HiF8_quant=1 '
                  f'native_dequant_per_tensor={0 if mode == "code256_int32" else 1} '
                  f'LUT_bytes={1024 if mode == "code256_int32" else (262144 if mode == "cube_lut" else 0)} '
                  f'index_dtype={"int32" if mode == "code256_int32" else "int64/none"}', flush=True)
        _ANNOUNCED = True
    return mode


def forward(x, gamma):
    if announce(gamma) == 'pow':
        return x.sign() * x.abs().pow(gamma)
    return x * x * x


def table_for(device):
    key = str(device)
    if key not in _TABLES:
        bits = torch.arange(65536, dtype=torch.int32, device='cpu').to(torch.int16)
        values = bits.view(torch.bfloat16).float()
        lut = values.sign() * values.abs().pow(1.0/3.0)
        _TABLES[key] = lut.to(device)
    return _TABLES[key]


def inverse(y, gamma):
    mode = announce(gamma)
    if mode == 'code256_int32':
        raise RuntimeError('code256_int32 must receive raw q/scale through inverse_codes')
    if mode == 'pow':
        z = y.float()
        return z.sign() * z.abs().pow(1.0/gamma)
    if y.dtype != torch.bfloat16:
        raise RuntimeError(f'Expected native BF16 anti_quant output, got {y.dtype}')
    lut = table_for(y.device)
    idx = y.contiguous().view(torch.int16).to(torch.int64).bitwise_and(65535)
    return torch.index_select(lut, 0, idx.reshape(-1)).reshape(y.shape)


def mode_for_inverse(gamma):
    return announce(gamma)


def code_table_for(device):
    key = ('hif8_code256', str(device))
    if key not in _TABLES:
        import torch_npu
        codes = torch.arange(256, dtype=torch.int32, device='cpu').to(torch.uint8)
        codes = codes.reshape(2, 128).to(device)
        scales = torch.ones(2, device=device, dtype=torch.float32)
        # One-time native decode to obtain the true HiF8 codebook.
        # No full-size dequant tensor is created in the per-tensor path.
        values = torch_npu.npu_anti_quant(
            codes, scales, dst_dtype=torch.bfloat16).cpu().float().flatten()
        roots = values.double().sign() * values.double().abs().pow(1.0/3.0)
        _TABLES[key] = roots.float().to(device)
        if os.environ.get('RANK', '0') == '0':
            print('[CODE256_TABLE] initialized=1 bytes=1024 native_unit_decode=1 '
                  'cached_per_device=1', flush=True)
    return _TABLES[key]


def inverse_codes(q, scale, original_shape, gamma, *, codec=None):
    if announce(gamma) != 'code256_int32':
        raise RuntimeError('inverse_codes requires code256_int32 mode')
    if q.dtype != torch.uint8 or q.ndim != 2:
        raise ValueError('Expected 2-D uint8 HiF8 codes')
    lut = code_table_for(q.device)
    if codec is None:
        indices = q.to(torch.int32)
        result = torch.index_select(lut, 0, indices.reshape(-1)).reshape(q.shape)
        del indices
        group_root = scale.to(device=q.device, dtype=torch.float32).reshape(-1, 1).pow(1.0/3.0)
        result.mul_(group_root)
    else:
        result = codec.dequantize(q, scale.to(device=q.device, dtype=torch.float32), lut)
    n = 1
    for dim in original_shape:
        n *= int(dim)
    return result.reshape(-1)[:n].reshape(tuple(original_shape))


@torch.no_grad()
def quant_dequant(x, gamma=3.0, *, group_size=128, dst_type_max=15.0, codec=None,
                  return_encoded=False):
    """Round-trip FP32/BF16 momentum through grouped HiF8, returning FP32.

    Pass a built Code256QDQ for the fused code256 path. Optionally return
    the native-format q and FP32 scale alongside the reconstructed tensor.
    """
    import torch_npu

    if x.dtype not in (torch.float32, torch.bfloat16) or x.numel() == 0:
        raise ValueError('expected nonempty FP32 or BF16 momentum')
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size <= 0:
        raise ValueError('group_size must be a positive integer')
    mode = announce(gamma)
    original_shape = x.shape
    values = x.reshape(-1).float()
    padding = (-values.numel()) % group_size
    if padding:
        values = torch.nn.functional.pad(values, (0, padding))
    values = values.reshape(-1, group_size)
    if codec is None:
        q, scale = torch_npu.npu_dynamic_quant(forward(values, gamma).bfloat16(),
            dst_type=torch_npu.hifloat8, quant_mode='pertoken', dst_type_max=dst_type_max)
    else:
        if mode != 'code256_int32':
            raise ValueError('fused quant_dequant requires MUON_COMPANDING_IMPL=code256_int32')
        q, scale, _ = codec.quantize(values, code_table_for(x.device), dst_type_max=dst_type_max)
    if mode == 'code256_int32':
        result = inverse_codes(q, scale, original_shape, gamma, codec=codec)
    else:
        restored = torch_npu.npu_anti_quant(q, scale.reshape(-1, 1),
                                          dst_dtype=torch.bfloat16, src_dtype=torch_npu.hifloat8)
        result = inverse(restored, gamma).reshape(-1)[:x.numel()].reshape(original_shape)
    return (result, q, scale) if return_encoded else result
