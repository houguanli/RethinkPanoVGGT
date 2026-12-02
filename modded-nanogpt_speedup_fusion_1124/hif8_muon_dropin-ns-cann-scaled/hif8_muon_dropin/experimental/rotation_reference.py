"""NPU-only mathematical reference, NOT a production optimizer or speed claim.

Changes state coordinates/quantizer. It is not scalar power companding and must
not load existing HiF8 checkpoints. Existing NS callable is supplied by caller.
"""

from dataclasses import dataclass

import torch


def make_rotation64(device, *, seed=20261104):
    device = torch.device(device)
    if device.type != "npu":
        raise ValueError("rotation experiment/reference must run on the NPU")
    h = torch.ones((1, 1), dtype=torch.float32, device=device)
    for _ in range(6):
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    # +/-1/8 is exactly representable; normalized H64 is orthogonal in real arithmetic.
    with torch.random.fork_rng(devices=[device.index], device_type="npu"):
        torch.npu.manual_seed(seed)
        signs = torch.randint(0, 2, (64,), dtype=torch.int32, device=device).float() * 2 - 1
    return (h * .125 * signs[:, None]).contiguous()


def rotate_blocks(value, rotation, *, inverse=False):
    if value.device.type != "npu" or value.device != rotation.device:
        raise ValueError("rotation/value must share the selected NPU")
    if torch.npu.matmul.allow_hf32:
        raise ValueError("disable allow_hf32 for the FP32 rotation reference; never change precision silently")
    if value.numel() % 64:
        raise ValueError("reference requires whole 64-element blocks; it never silently pads")
    # This flat view implements a block-diagonal right rotation without a global
    # tensor permutation when value is contiguous. Any reshape/cast copy is part
    # of the operation and must be included in end-to-end timing/peak memory.
    flat = value.float().reshape(-1, 64)
    return (flat @ (rotation.mT if inverse else rotation)).reshape(value.shape)


@dataclass
class RotatedState:
    q: object = None
    scale: object = None
    fp32: object = None
    basis: str = "signed_hadamard64"
    seed: int = 20261104
    rotation: object = None
    compressed: object = None


@torch.no_grad()
def rotated_momentum(state, gradient, rotation, *, beta=.95, m=15.0, compress=True):
    from hif8_muon_dropin.codec import encode, decode
    if gradient.dtype != torch.float32 or gradient.device.type != "npu":
        raise ValueError("this reference requires FP32 NPU gradients")
    if gradient.numel() % 128:
        raise ValueError("reference uses pertoken/group128 with whole blocks")
    if state.rotation is None:
        state.rotation, state.compressed = rotation, compress
    elif state.rotation is not rotation or state.compressed != compress:
        raise ValueError("use a fresh state per rotation/compression arm; never reset or reinterpret existing state")
    fields = {"gamma": 1.0, "group_size": 128, "quant_mode": "pertoken", "m": m}
    g = rotate_blocks(gradient, rotation)
    if compress:
        momentum = (torch.zeros_like(g) if state.q is None else
                    decode(state.q, state.scale, gradient.shape, fields, dtype=torch.float32))
    else:
        if state.fp32 is None:
            state.fp32 = torch.zeros_like(g)
        momentum = state.fp32
    momentum.mul_(beta).add_(g)
    ns_input = g.add(momentum, alpha=beta).bfloat16()
    if compress:
        state.q, state.scale = encode(momentum, fields)
    return ns_input


@torch.no_grad()
def rotated_muon_reference_step(parameter, gradient, state, rotation, ns_callable,
                                *, beta=.95, m=15., lr=.02, decay=.1, compress=True):
    """Single complete matrix; no distributed routing/packing or fused kernels.

    ns_callable must implement the user's existing 5-round BF16 NS. FP32 master
    remains in original coordinates. Timing must include both rotations.
    """
    if parameter.dim() != 2 or parameter.shape[-1] % 64:
        raise ValueError("reference covers whole matrices with columns divisible by 64")
    value = rotated_momentum(state, gradient, rotation, beta=beta, m=m, compress=compress)
    update_rotated = ns_callable(value, 5)
    update = rotate_blocks(update_rotated, rotation, inverse=True)
    adjusted_lr = lr * max(parameter.shape) ** .5 * .2
    parameter.mul_(1 - lr * decay).add_(update, alpha=-adjusted_lr)
    return update
