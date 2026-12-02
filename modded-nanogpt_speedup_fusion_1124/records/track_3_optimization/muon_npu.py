"""Track 3 Muon mathematics with optional native Ascend HiFloat8 persistent momentum.

Matches Track 3 #36 equations:
 m.lerp_(grad, 1-mu); u=lerp(grad,m,mu); 12 NS iterations with a=2,b=-1.5,c=.5
 and aspect-ratio multiplier; decoupled weight decay.

Difference from original distributed mechanics: broadcast each owner-updated tensor
rather than all_gather lists of differently sized parameters (HCCL compatibility).
Do not confuse this with PanGu's alternative momentum/NS definition.
"""
import math
import os
from typing import Optional
import torch
import torch.distributed as dist

from hif8_codec import quantize_hif8_momentum, dequantize_hif8_momentum


def newton_schulz(G):
    if G.ndim < 2:
        raise ValueError("Muon requires >=2D gradients")
    X = G.bfloat16()
    transposed = G.size(-2) > G.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    a, b, c = 2, -1.5, 0.5
    for _ in range(12):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X


class MuonNPU(torch.optim.Optimizer):
    """Rank-sharded Muon states for matrix parameters, identical among world_size=1,2,4,8.

    `state_mode=fp32` is the reference. Native HiFloat8 relies on torch_npu.
    Persistent state is either FP32 momentum OR uint8 (real hifloat8 pattern) + FP32 scales.
    """
    def __init__(self, params, *, lr=.025, weight_decay=.05, mu=.95,
                 state_mode="fp32", group_size=128, companding=False, gamma=2.0,
                 warmup_steps=0, quant_diag_every=100):
        params = list(params)
        if not params or any(p.ndim < 2 for p in params):
            raise ValueError("Muon must get a non-empty list of 2D+ parameters")
        if state_mode not in ("fp32", "hif8"):
            raise ValueError("Only 'fp32' or genuine native Ascend 'hif8' is supported")
        if group_size <= 0 or gamma <= 0 or warmup_steps < 0:
            raise ValueError("Invalid codec group_size, gamma or warmup")
        params = sorted(params, key=lambda x: x.size(), reverse=True)
        defaults = dict(lr=lr, weight_decay=weight_decay, mu=mu)
        super().__init__(params, defaults)
        self.state_mode = state_mode
        self.group_size = group_size
        self.companding = bool(companding)
        self.gamma = float(gamma)
        self.warmup_steps = int(warmup_steps)
        self.quant_diag_every = int(quant_diag_every)
        self.last_quant_rel_l2 = None
        # Optional controlled study. Disabled by default and never affects training
        # math when disabled. Run only on an FP32 checkpoint reference branch.
        self.mechanism_diag_every = int(os.environ.get("MUON_MECH_DIAG_EVERY", "0"))
        self.mechanism_diag_max_mats = int(os.environ.get("MUON_MECH_MAX_MATS", "4"))
        self.mechanism_diag_gamma = float(os.environ.get("MUON_MECH_GAMMA", "3.0"))
        self.diag_names = {}

    def _encode(self, m):
        return quantize_hif8_momentum(
            m, group_size=self.group_size, companding=self.companding, gamma=self.gamma)

    def _decode(self, st, p):
        return dequantize_hif8_momentum(
            st["momentum_q"], st["momentum_scale"], p.shape,
            companding=self.companding, gamma=self.gamma,
        ).float()

    @torch.no_grad()
    def quantize_loaded_fp32_state(self):
        """For paired-checkpoint branch: encode the original FP32 states BEFORE next step.

        IMPORTANT: only load FP32 checkpoints when branching; do not reinterpret
        existing HiF8 bytes using a different gamma/group_size.
        """
        if self.state_mode != "hif8":
            return
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state[p]
                if "momentum" in st:
                    m = st["momentum"]
                    q, s = self._encode(m)
                    st["momentum_q"], st["momentum_scale"] = q, s
                    del st["momentum"]

    @torch.no_grad()
    def step(self, step_index: int):
        ws = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        self.last_quant_rel_l2 = None
        mechanism_count = 0
        for group in self.param_groups:
            params = group["params"]
            for i, p in enumerate(params):
                owner = i % ws
                if rank == owner:
                    g = p.grad
                    if g is None:
                        raise RuntimeError("Muon gradient absent")
                    st = self.state[p]
                    if (self.mechanism_diag_every > 0 and self.state_mode == "fp32"
                            and "momentum_q" in st):
                        raise RuntimeError("Mechanism probe requires an FP32 momentum checkpoint, not HiF8")
                    if "momentum_q" in st:
                        m = self._decode(st, p)
                    elif "momentum" in st:
                        m = st["momentum"]
                    else:
                        m = torch.zeros_like(p, dtype=torch.float32)
                    if m.dtype != torch.float32:
                        raise RuntimeError("FP32 Muon momentum required for a controlled HiF8 comparison")
                    # OPTIONAL DIAGNOSTICS: BEFORE changing the FP32 momentum.
                    # Both codec branches see the identical m and g on this step.
                    if (self.state_mode == "fp32" and rank == 0
                            and self.mechanism_diag_every > 0
                            and step_index % self.mechanism_diag_every == 0
                            and (self.mechanism_diag_max_mats <= 0
                                 or mechanism_count < self.mechanism_diag_max_mats)):
                        from muon_mechanism_diag import measure_same_gradient
                        measure_same_gradient(
                            step=step_index,
                            tensor_name=self.diag_names.get(id(p), f"matrix_{i}"),
                            previous_fp32_momentum=m,
                            gradient=g,
                            momentum_coeff=group["mu"],
                            ns_function=newton_schulz,
                            encode_function=quantize_hif8_momentum,
                            decode_function=dequantize_hif8_momentum,
                            group_size=self.group_size,
                            gamma=self.mechanism_diag_gamma,
                        )
                        mechanism_count += 1
                    # Original Track 3 EMA momentum and Nesterov expression.
                    m.lerp_(g.float(), 1 - group["mu"])
                    u = g.float().lerp_(m, group["mu"])
                    update = newton_schulz(u)
                    update *= max(1, g.size(-2) / g.size(-1)) ** .5
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                    p.add_(update, alpha=-group["lr"])
                    # Compress the *updated* FP32 momentum; no persistent FP32 copy survives.
                    compress = self.state_mode == "hif8" and step_index >= self.warmup_steps
                    if compress:
                        q, scale = self._encode(m)
                        st["momentum_q"], st["momentum_scale"] = q, scale
                        st.pop("momentum", None)
                        # Relative error only on first Muon parameter managed by rank 0, to limit overhead.
                        if self.quant_diag_every > 0 and step_index % self.quant_diag_every == 0 and self.last_quant_rel_l2 is None and rank == 0:
                            approx = self._decode(st, p)
                            self.last_quant_rel_l2 = float(
                                ((approx - m).norm() / m.norm().clamp_min(1e-12)).item())
                    else:
                        st["momentum"] = m
                        st.pop("momentum_q", None)
                        st.pop("momentum_scale", None)
                if ws > 1:
                    # HCCL compatible: broadcast owner-updated parameter tensor.
                    dist.broadcast(p.data, src=owner)

    def persistent_bytes(self):
        total = 0
        for st in self.state.values():
            for key in ("momentum", "momentum_q", "momentum_scale"):
                if key in st:
                    t = st[key]
                    total += t.numel() * t.element_size()
        return total
