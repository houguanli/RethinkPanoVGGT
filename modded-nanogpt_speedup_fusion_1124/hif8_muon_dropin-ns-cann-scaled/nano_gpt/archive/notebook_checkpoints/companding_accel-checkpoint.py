"""Gamma-3 companding: selectable pow reference or cube + BF16 LUT.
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
        if _IMPL not in ('pow', 'cube_lut'):
            raise ValueError('MUON_COMPANDING_IMPL must be pow or cube_lut')
    return _IMPL


def announce(gamma):
    global _ANNOUNCED
    mode = implementation()
    if mode == 'cube_lut' and float(gamma) != 3.0:
        raise ValueError('cube_lut requires gamma=3; use GAMMA=3 or MUON_COMPANDING_IMPL=pow')
    if not _ANNOUNCED:
        if os.environ.get('RANK', '0') == '0':
            print(f'[COMPANDING_IMPL] impl={mode} gamma={gamma} '
                  'forward_FP32=1 native_HiF8_QDQ=1 inverse_input=BF16 '
                  f'LUT_bytes={262144 if mode == "cube_lut" else 0}', flush=True)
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
    if announce(gamma) == 'pow':
        z = y.float()
        return z.sign() * z.abs().pow(1.0/gamma)
    if y.dtype != torch.bfloat16:
        raise RuntimeError(f'Expected native BF16 anti_quant output, got {y.dtype}')
    lut = table_for(y.device)
    idx = y.contiguous().view(torch.int16).to(torch.int64).bitwise_and(65535)
    return torch.index_select(lut, 0, idx.reshape(-1)).reshape(y.shape)
