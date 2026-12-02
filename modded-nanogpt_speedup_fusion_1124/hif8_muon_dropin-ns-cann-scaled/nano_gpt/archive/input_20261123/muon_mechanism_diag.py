"""Muon mechanism v2: paired counterfactual FP32/HiF8/HiF8+gamma3 probe.

No change to optimizer state, parameters, RNG, or gradients. The probes execute
before the FP32 Muon momentum update, using SAME state and gradient. All metrics
refer to the incoming momentum (persistent state) and NS update constructed
from that state. Only rank0 writes the opt-in diagnostic output.
"""
from __future__ import annotations

import math
import os
from datetime import datetime

import torch


def _float(x):
    return float(x.detach().item()) if torch.is_tensor(x) else float(x)


def _rel_l2(ref, x):
    a, b = ref.float(), x.float()
    return _float((a - b).norm() / a.norm().clamp_min(1e-30))


def _cos(a, b):
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    na, nb = a.norm(), b.norm()
    return _float((a * b).sum() / (na * nb).clamp_min(1e-30))


def _rms_diff(a, b):
    return _float((a.float() - b.float()).square().mean().sqrt())


def _group_mask_metrics(reference, restored):
    """Magnitude-bin errors. Cutoff is 1% of max(|momentum|) per tensor."""
    r, z = reference.float(), restored.float()
    abs_r = r.abs()
    cutoff = abs_r.max() * 0.01
    small = abs_r < cutoff
    # Skip zeros at t=1 for a meaningful sign flip metric.
    valid = abs_r > 0
    small_count = _float(small.float().sum())
    large_count = reference.numel() - small_count
    small_abs_err = _float((z-r).abs().masked_fill(~small, 0).sum()) / max(small_count, 1)
    large_abs_err = _float((z-r).abs().masked_fill(small, 0).sum()) / max(large_count, 1)
    sign_flips = _float(((r * z < 0) & valid).float().sum()) / max(_float(valid.float().sum()), 1)
    return {
        'small fraction': small_count / max(reference.numel(), 1),
        'small abs error mean': small_abs_err,
        'large abs error mean': large_abs_err,
        'nonzero sign flip fraction': sign_flips,
    }


def _emit(step, message):
    line = f'[{datetime.now():%Y-%m-%d %H:%M:%S}] muon mechanism | step: {step} | {message} |'
    path = os.environ.get('NANOGPT_LOG_FILE', '').strip()
    if path:
        with open(path, 'a', encoding='utf-8') as f:
            f.write(line + '\n')
    print(line, flush=True)


@torch.no_grad()
def measure_same_gradient(
    *, step, tensor_name, previous_fp32_momentum, gradient, momentum_coeff,
    ns_function, encode_function, decode_function, group_size=128, gamma=3.0,
):
    """One-step comparison from identical FP32 momentum and gradient.

    The actual optimizer updates m <- lerp(m, g, 1-mu), and then runs
    NS(lerp(g,m,mu)). We perturb PERSISTED m before this update.
    """
    m = previous_fp32_momentum.detach().float()
    g = gradient.detach().float()
    mu = float(momentum_coeff)
    if m.shape != g.shape or m.ndim != 2:
        # Original model weight matrices for Muon are exactly 2-D.
        raise ValueError(f'Mechanism requires a 2-D matrix: {tuple(m.shape)}, {tuple(g.shape)}')

    m_next = torch.lerp(m, g, 1.0 - mu)
    u_ref = torch.lerp(g, m_next, mu)
    multiplier = max(1.0, g.size(-2) / g.size(-1)) ** 0.5
    ns_ref = ns_function(u_ref).float() * multiplier
    ns_ref_norm = _float(ns_ref.norm())

    m_norm = _float(m.norm())
    grad_norm = _float(g.norm())
    shared = {
        'momentum norm': m_norm,
        'gradient norm': grad_norm,
        'grad to momentum ratio': grad_norm / max(m_norm, 1e-30),
        'updated momentum norm': _float(m_next.norm()),
        'momentum max abs': _float(m.abs().max()),
        'momentum mean abs': _float(m.abs().mean()),
        'ns reference norm': ns_ref_norm,
    }
    shape = 'x'.join(str(x) for x in m.shape)
    out = {}
    for label, use_companding in (('hif8', False), ('hif8_compand', True)):
        q, scale = encode_function(m, group_size=group_size, companding=use_companding, gamma=gamma)
        restored = decode_function(q, scale, m.shape, companding=use_companding, gamma=gamma).float()
        mq_next = torch.lerp(restored, g, 1.0 - mu)
        u = torch.lerp(g, mq_next, mu)
        ns = ns_function(u).float() * multiplier

        metrics = {
            'momentum rel L2': _rel_l2(m, restored),
            'momentum cosine': _cos(m, restored),
            'nesterov rel L2': _rel_l2(u_ref, u),
            'nesterov cosine': _cos(u_ref, u),
            'NS update rel L2': _rel_l2(ns_ref, ns),
            'NS update cosine': _cos(ns_ref, ns),
            'NS update RMS diff': _rms_diff(ns_ref, ns),
            'NS update norm ratio': _float(ns.norm()) / max(ns_ref_norm, 1e-30),
            'scale mean': _float(scale.float().abs().mean()),
            'scale max': _float(scale.float().abs().max()),
            'codec state bytes': int(q.numel() * q.element_size() + scale.numel() * scale.element_size()),
        }
        metrics['NS error amplification vs Momentum'] = (
            metrics['NS update rel L2'] / max(metrics['momentum rel L2'], 1e-30))
        metrics['NS error amplification vs Nesterov'] = (
            metrics['NS update rel L2'] / max(metrics['nesterov rel L2'], 1e-30))
        metrics.update(_group_mask_metrics(m, restored))
        metrics.update(shared)
        # By design zero momentum at step 1 has no meaningful cosine.
        if m_norm == 0:
            metrics['momentum cosine'] = float('nan')
        for k, v in metrics.items():
            if k != 'momentum cosine' and not math.isfinite(v):
                raise RuntimeError(f'Invalid metric {k}={v}, matrix={tensor_name}, codec={label}')
        out[label] = metrics

        fields = [f'tensor: {tensor_name}', f'shape: {shape}', f'codec: {label}',
                  f'group size: {group_size}', f'gamma: {gamma if use_companding else 1.0}']
        for k, v in metrics.items():
            fields.append(f'{k}: {v}' if k == 'codec state bytes' else f'{k}: {v:.9E}')
        _emit(step, ' | '.join(fields))
    return out
