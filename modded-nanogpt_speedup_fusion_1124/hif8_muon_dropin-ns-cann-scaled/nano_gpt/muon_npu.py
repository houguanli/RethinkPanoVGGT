"""Track-3 Muon: FP32/native HiF8/fused EMA, unchanged 12-step BF16 NS.

Owners hold momentum and update parameters; ranks broadcast each updated tensor.
HiF8 and FP32 fused producers implement the original two lerps, not PanGu Muon.
"""
from collections import Counter
from functools import partial
import math
import os

import torch
import torch.distributed as dist

if __package__:
    from . import companding_accel
    from .hif8_codec import quantize_hif8_momentum, dequantize_hif8_momentum
else:
    import companding_accel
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
    return X.mT if transposed else X


class MuonNPU(torch.optim.Optimizer):
    """Same Track-3 equations for all backends; only momentum storage changes."""

    def __init__(self, params, *, lr=.025, weight_decay=.05, mu=.95,
                 state_mode="fp32", group_size=128, companding=False, gamma=2.0,
                 warmup_steps=0, quant_diag_every=100, backend="native",
                 fused_build_dir="", fused_fallback="error", dst_type_max=15.,
                 companding_impl=None):
        params = list(params)
        if not params or any(p.ndim < 2 for p in params):
            raise ValueError("Muon requires a nonempty list of 2D+ parameters")
        if state_mode not in ("fp32", "hif8") or backend not in ("native", "fused"):
            raise ValueError("state_mode must be fp32/hif8; backend must be native/fused")
        if (isinstance(group_size, bool) or not isinstance(group_size, int) or group_size <= 0
                or not math.isfinite(float(gamma)) or gamma <= 0 or warmup_steps < 0
                or not math.isfinite(float(dst_type_max)) or dst_type_max <= 0
                or not math.isfinite(float(mu)) or not 0 <= mu <= 1):
            raise ValueError("invalid momentum/codec configuration")
        if fused_fallback not in ("error", "native"):
            raise ValueError("fused_fallback must be error or native")
        params = sorted(params, key=lambda p: p.size(), reverse=True)
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, mu=mu))
        self.state_mode, self.backend = state_mode, backend
        self.group_size, self.companding = group_size, bool(companding)
        self.gamma, self.dst_type_max = float(gamma), float(dst_type_max)
        self.companding_impl = companding_accel.implementation(companding_impl)
        self.warmup_steps, self.quant_diag_every = int(warmup_steps), int(quant_diag_every)
        self.fused_build_dir, self.fused_fallback = str(fused_build_dir), fused_fallback
        self.last_quant_rel_l2 = None
        self.completed_steps = 0
        self._counts, self._fallbacks, self._producers = Counter(), Counter(), {}
        self.mechanism_diag_every = int(os.environ.get("MUON_MECH_DIAG_EVERY", "0"))
        self.mechanism_diag_max_mats = int(os.environ.get("MUON_MECH_MAX_MATS", "4"))
        self.mechanism_diag_gamma = float(os.environ.get("MUON_MECH_GAMMA", "3.0"))
        self.diag_names = {}
        if backend == "fused":
            if not self.fused_build_dir:
                raise ValueError("fused backend requires fused_build_dir; compile before training")
            if state_mode == "hif8" and (
                    not self.companding or self.gamma != 3. or group_size not in (128, 512)
                    or self.companding_impl != "code256_int32"):
                raise ValueError("fused HiF8 requires companding=True, gamma=3, Code256 and group128/512")
            self.prepare_fused()

    def _codec_spec(self):
        return dict(group_size=self.group_size, companding=self.companding, gamma=self.gamma,
                    implementation=self.companding_impl, dst_type_max=self.dst_type_max)

    def prepare_fused(self):
        """Load each device's library/table once, before training timers."""
        from hif8_muon_dropin.experimental.nanogpt_momentum import NanoGPTMomentum
        ws = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        for group in self.param_groups:
            for i, p in enumerate(group["params"]):
                if i % ws != rank or not p.numel() or p.device in self._producers:
                    continue
                if p.device.type != "npu":
                    raise ValueError("fused Muon requires NPU parameters")
                table = companding_accel.code_table_for(p.device) if self.state_mode == "hif8" else None
                self._producers[p.device] = NanoGPTMomentum(
                    self.fused_build_dir, device=p.device, table=table,
                    group_size=self.group_size if self.state_mode == "hif8" else 128,
                    dst_type_max=self.dst_type_max)

    def _encode(self, momentum):
        return quantize_hif8_momentum(
            momentum, group_size=self.group_size, companding=self.companding, gamma=self.gamma,
            dst_type_max=self.dst_type_max, implementation=self.companding_impl)

    def _decode(self, state, parameter):
        return dequantize_hif8_momentum(
            state["momentum_q"], state["momentum_scale"], parameter.shape,
            companding=self.companding, gamma=self.gamma, implementation=self.companding_impl)

    @torch.no_grad()
    def quantize_loaded_fp32_state(self):
        """Explicit branch conversion before the next step, preserving loaded momentum."""
        if self.state_mode != "hif8":
            return
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                if "momentum" in state:
                    state["momentum_q"], state["momentum_scale"] = self._encode(state["momentum"])
                    del state["momentum"]

    def state_dict(self):
        result = super().state_dict()
        result["nano_muon"] = dict(version=1, rule="track3_lerp_ema_nesterov",
                                  state_mode=self.state_mode, codec=self._codec_spec(),
                                  completed_steps=self.completed_steps,
                                  world_size=dist.get_world_size() if dist.is_initialized() else 1,
                                  rank=dist.get_rank() if dist.is_initialized() else 0)
        return result

    def load_state_dict(self, saved):
        """Protect uint8 q and FP32 scale/momentum from Optimizer's parameter-dtype cast."""
        metadata = saved.get("nano_muon")
        raw = saved["state"]
        compressed = any("momentum_q" in value for value in raw.values())
        if metadata:
            ws = dist.get_world_size() if dist.is_initialized() else 1
            rank = dist.get_rank() if dist.is_initialized() else 0
            if metadata.get("world_size", ws) != ws or metadata.get("rank", rank) != rank:
                raise ValueError("rank-sharded Muon checkpoint requires the same world_size/rank")
        if compressed:
            if not metadata or metadata.get("rule") != "track3_lerp_ema_nesterov":
                raise ValueError("compressed checkpoint lacks Track-3 codec metadata; branch from FP32")
            if self.state_mode == "hif8" and metadata["codec"] != self._codec_spec():
                raise ValueError("HiF8 checkpoint gamma/group/m/implementation differ; convert through FP32")
            for value in raw.values():
                if "momentum_q" in value and (
                        value["momentum_q"].dtype != torch.uint8
                        or value["momentum_scale"].dtype != torch.float32):
                    raise ValueError("checkpoint q/scale dtype is corrupt")
        mapping = list(zip(
            [key for group in saved["param_groups"] for key in group["params"]],
            [p for group in self.param_groups for p in group["params"]]))
        # Keep these buffers out of the generic parameter-dtype cast entirely.
        # In particular, do not allocate a temporary FP32 copy of every uint8 q.
        protected = {"momentum", "momentum_q", "momentum_scale"}
        ordinary = dict(saved)
        ordinary["state"] = {key: {name: value for name, value in state.items() if name not in protected}
                             for key, state in raw.items()}
        super().load_state_dict(ordinary)
        for key, p in mapping:
            source = raw.get(key, {})
            state = self.state[p]
            for name, dtype in (("momentum", torch.float32), ("momentum_q", torch.uint8),
                                ("momentum_scale", torch.float32)):
                if name in source:
                    state[name] = source[name].to(device=p.device, dtype=dtype).contiguous()
            if self.state_mode == "fp32" and "momentum_q" in state:
                codec = metadata["codec"]
                state["momentum"] = dequantize_hif8_momentum(
                    state["momentum_q"], state["momentum_scale"], p.shape,
                    companding=codec["companding"], gamma=codec["gamma"],
                    implementation=codec["implementation"])
                del state["momentum_q"], state["momentum_scale"]
        self.completed_steps = int(metadata.get("completed_steps", 0)) if metadata else 0

    def _prepare_ns(self, state, p, gradient, mu, step_index, rank):
        has_q = "momentum_q" in state
        compress = self.state_mode == "hif8" and (has_q or step_index >= self.warmup_steps)
        sample = (compress and self.quant_diag_every > 0 and rank == 0
                  and step_index % self.quant_diag_every == 0 and self.last_quant_rel_l2 is None)
        producer = self._producers.get(gradient.device)
        if self.backend == "fused" and producer is None:
            self.prepare_fused()
            producer = self._producers[gradient.device]
        # A warmup state completes its FP32 update before transition encoding.
        fast = self.backend == "fused" and (
            self.state_mode == "fp32" or (compress and (has_q or "momentum" not in state)))
        reference = None
        if fast:
            if self.state_mode == "hif8":
                if not has_q:
                    rows = (gradient.numel() + self.group_size - 1) // self.group_size
                    state["momentum_q"] = torch.zeros((rows, self.group_size), device=p.device, dtype=torch.uint8)
                    state["momentum_scale"] = torch.zeros(rows, device=p.device, dtype=torch.float32)
                    has_q = True
                arguments = dict(codes=state["momentum_q"], scales=state["momentum_scale"])
            else:
                if "momentum" not in state:
                    state["momentum"] = torch.zeros_like(gradient, dtype=torch.float32)
                arguments = dict(momentum=state["momentum"])
            if producer.supports(gradient, **arguments):
                if sample:
                    reference = self._decode(state, p)
                    reference.lerp_(gradient, 1 - mu)
                ns = producer.update_(gradient, mu=mu, **arguments)
                self._counts["fused." + self.state_mode] += 1
                if sample:
                    self._quant_error(state, p, reference)
                return ns
            reason = "unsupported shape, alignment or physical NPU format"
            self._fallbacks[reason] += 1
            if self.fused_fallback == "error":
                raise ValueError(reason + "; set fused_fallback='native' for an explicit fallback")
        if has_q:
            momentum = self._decode(state, p)
        else:
            momentum = state.get("momentum")
            if momentum is None:
                momentum = torch.zeros_like(gradient, dtype=torch.float32)
        if momentum.dtype != torch.float32:
            raise RuntimeError("Muon momentum must stay FP32 before encoding")
        momentum.lerp_(gradient, 1 - mu)
        # Out-of-place: do not overwrite p.grad when it already has FP32 dtype.
        ns = gradient.lerp(momentum, mu)
        if compress:
            state["momentum_q"], state["momentum_scale"] = self._encode(momentum)
            state.pop("momentum", None)
            if sample:
                self._quant_error(state, p, momentum)
            self._counts["native.hif8"] += 1
        else:
            state["momentum"] = momentum
            state.pop("momentum_q", None)
            state.pop("momentum_scale", None)
            self._counts["native.fp32"] += 1
        return ns

    def _quant_error(self, state, p, reference):
        approx = self._decode(state, p)
        self.last_quant_rel_l2 = float(((approx - reference).norm()
                                      / reference.norm().clamp_min(1e-12)).item())

    @torch.no_grad()
    def step(self, step_index: int):
        ws = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        self.last_quant_rel_l2 = None
        mechanism_count = 0
        for group in self.param_groups:
            for i, p in enumerate(group["params"]):
                if not p.numel():
                    continue
                owner = i % ws
                if rank == owner:
                    if p.grad is None:
                        raise RuntimeError("Muon gradient absent")
                    gradient = p.grad.detach().float().contiguous()
                    state = self.state[p]
                    probe = (self.state_mode == "fp32" and rank == 0
                             and self.mechanism_diag_every > 0
                             and step_index % self.mechanism_diag_every == 0
                             and (self.mechanism_diag_max_mats <= 0
                                  or mechanism_count < self.mechanism_diag_max_mats))
                    if probe:
                        if __package__:
                            from .muon_mechanism_diag import measure_same_gradient
                        else:
                            from muon_mechanism_diag import measure_same_gradient
                        if "momentum_q" in state:
                            raise RuntimeError("mechanism probe requires an FP32 checkpoint")
                        if "momentum" not in state:
                            state["momentum"] = torch.zeros_like(gradient, dtype=torch.float32)
                        measure_same_gradient(
                            step=step_index, tensor_name=self.diag_names.get(id(p), f"matrix_{i}"),
                            previous_fp32_momentum=state["momentum"], gradient=gradient,
                            momentum_coeff=group["mu"], ns_function=newton_schulz,
                            encode_function=partial(quantize_hif8_momentum, dst_type_max=self.dst_type_max,
                                                    implementation=self.companding_impl),
                            decode_function=partial(dequantize_hif8_momentum,
                                                    implementation=self.companding_impl),
                            group_size=self.group_size, gamma=self.mechanism_diag_gamma)
                        mechanism_count += 1
                    ns_input = self._prepare_ns(state, p, gradient, group["mu"], step_index, rank)
                    update = newton_schulz(ns_input)
                    update *= max(1, gradient.size(-2) / gradient.size(-1)) ** .5
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                    p.add_(update, alpha=-group["lr"])
                if ws > 1:
                    dist.broadcast(p.data, src=owner)
        self.completed_steps = int(step_index)

    def persistent_bytes(self):
        return sum(state[name].numel() * state[name].element_size()
                   for state in self.state.values()
                   for name in ("momentum", "momentum_q", "momentum_scale") if name in state)

    def runtime_report(self):
        return dict(backend=self.backend, state_mode=self.state_mode, codec=self._codec_spec(),
                    completed_steps=self.completed_steps, counts=dict(self._counts),
                    fallback_reasons=dict(self._fallbacks), producer_instances=len(self._producers),
                    libraries={str(device): value.record["library_sha256"]
                               for device, value in self._producers.items()})
