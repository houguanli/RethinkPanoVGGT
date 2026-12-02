"""A two-matrix training model isolating master storage from q-only compute.

All arithmetic is on NPU. Decoding q for ordinary FP32 matmul is intentional:
this is a weight-format/lifecycle demonstration, not a HiF8 GEMM benchmark.
"""

from collections import Counter
from dataclasses import asdict, dataclass
import math

import torch

from codec import MasterWeight, decode_codepoints, encode_codepoints, make_scale, merge_master, quant_hif8, split_master


@dataclass(frozen=True)
class Config:
    lr: float = .002
    weight_decay: float = .01
    momentum: float = .95
    clip: float = 1.
    target_amax: float = 15.
    history_length: int = 16
    scale_interval: int = 10


def forward(x, weights):
    return torch.tanh(x @ weights[0].mT) @ weights[1].mT


def ns_bf16(g):
    """Same BF16 reference NS in both arms; no new NS/HiF8-momentum fusion."""
    x = g.bfloat16()
    transpose = x.size(-2) > x.size(-1)
    if transpose:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for a, b, c in ((4.0848, -6.8946, 2.9270), (3.9505, -6.3029, 2.6377),
                    (3.7418, -5.5913, 2.3037), (2.8769, -3.1427, 1.2046),
                    (2.8366, -3.0525, 1.2012)):
        gram = x @ x.mT
        poly = b * gram + c * gram @ gram
        x = a * x + poly @ x
    return x.mT if transpose else x


class TinyMuon:
    """FP32 momentum, BF16 NS, two choices of persistent master storage."""

    def __init__(self, compact, config):
        self.compact, self.config = compact, config
        self.step_number = 0
        self.layers = []
        self.counts = Counter()

    @classmethod
    @torch.no_grad()
    def from_raw(cls, raw_weights, *, compact, config):
        model = cls(compact, config)
        model.counts["raw_checkpoint_initializations"] += 1
        for raw in raw_weights:
            if raw.device.type != "npu" or raw.dtype != torch.float32:
                raise ValueError("raw master must be FP32 on NPU")
            scale = make_scale(raw, config.target_amax)
            layer = {"scale": scale, "momentum": torch.zeros_like(raw), "version": 0,
                     "history": raw.abs().amax().repeat(config.history_length)}
            if compact:
                packed = split_master(raw, scale=scale)
                layer.update(q=packed.q, rho=packed.rho)
                model.counts["initial_master_splits"] += 1
            else:
                layer.update(fp32=raw.clone(), q=encode_codepoints(quant_hif8(raw * scale)))
            model.counts["initial_amax_calibrations"] += 1
            model.layers.append(layer)
        return model

    def compute_weights(self, *, requires_grad=False):
        # rho and FP32 master are deliberately inaccessible to forward/backward.
        self.counts["forward_q_reads"] += len(self.layers)
        return [(decode_codepoints(layer["q"]) / layer["scale"]).detach().requires_grad_(requires_grad)
                for layer in self.layers]

    def train_step(self, x, target):
        weights = self.compute_weights(requires_grad=True)
        loss = (forward(x, weights) - target).square().mean()
        grads = torch.autograd.grad(loss, weights)
        with torch.no_grad():
            norm = torch.stack([g.square().sum() for g in grads]).sum().sqrt()
            clip = (self.config.clip / (norm + 1e-6)).clamp(max=1.)
            grads = [g * clip for g in grads]  # global clip before all updates
            self._commit(grads)
        return loss.detach()

    @torch.no_grad()
    def _commit(self, grads):
        cfg = self.config
        next_step = self.step_number + 1
        for layer, grad in zip(self.layers, grads):
            # Prepared from old, unquantized-weight statistics. Never bind a new
            # scale to old q/rho. This reference executes the schedule serially.
            refresh = next_step % cfg.scale_interval == 0
            encode_scale = make_scale(layer["history"], cfg.target_amax) if refresh else layer["scale"]
            self.counts["future_scale_preparations"] += int(refresh)
            layer["momentum"].mul_(cfg.momentum).add_(grad, alpha=1. - cfg.momentum)
            nesterov = torch.lerp(grad, layer["momentum"], cfg.momentum)
            update = ns_bf16(nesterov)
            if self.compact:
                master = merge_master(MasterWeight(layer["q"], layer["rho"], layer["scale"]))
                self.counts["master_merges_for_update"] += 1
            else:
                master = layer["fp32"]
            # Keep two FP32 update operations, matching the supplied Muon order.
            master.mul_(1. - cfg.lr * cfg.weight_decay)
            master.add_(update.float(), alpha=-cfg.lr * .2 * math.sqrt(max(master.shape)))
            layer["history"][self.step_number % cfg.history_length].copy_(master.abs().amax())
            if self.compact:
                packed = split_master(master, scale=encode_scale)
                layer["q"], layer["rho"] = packed.q, packed.rho
                self.counts["per_step_master_splits"] += 1
            else:
                layer["q"] = encode_codepoints(quant_hif8(master * encode_scale))
            # Publish the tuple together; next forward reads this q/scale pair.
            layer["scale"], layer["version"] = encode_scale, next_step
        self.step_number = next_step
        self.counts["successful_steps"] += 1

    @torch.no_grad()
    def evaluate(self, x, target):
        return (forward(x, self.compute_weights()) - target).square().mean()

    @torch.no_grad()
    def masters(self):
        return [merge_master(MasterWeight(s["q"], s["rho"], s["scale"])) if self.compact else s["fp32"]
                for s in self.layers]

    def checkpoint(self):
        # CPU transfer here is serialization only; no CPU numerical reference.
        return {"format": "tiny-muon-master-v1", "format_version": 1, "compact": self.compact,
                "config": asdict(self.config), "step": self.step_number,
                "layers": [{k: v.detach().cpu() if isinstance(v, torch.Tensor) else v
                            for k, v in layer.items()} for layer in self.layers]}

    @classmethod
    def restore(cls, checkpoint, *, device):
        if checkpoint["format"] != "tiny-muon-master-v1" or checkpoint["format_version"] != 1:
            raise ValueError("unsupported checkpoint; never silently reset rho or scale")
        model = cls(checkpoint["compact"], Config(**checkpoint["config"]))
        model.step_number = checkpoint["step"]
        model.layers = [{k: v.to(device=device) if isinstance(v, torch.Tensor) else v
                         for k, v in layer.items()} for layer in checkpoint["layers"]]
        expected = {"q", "rho", "scale", "history", "momentum", "version"} if model.compact else {
            "q", "fp32", "scale", "history", "momentum", "version"}
        for layer in model.layers:
            if set(layer) != expected or layer["version"] != model.step_number:
                raise ValueError("incomplete/version-mismatched checkpoint")
            if layer["q"].dtype != torch.uint8 or layer["momentum"].dtype != torch.float32:
                raise ValueError("invalid q or FP32 momentum dtype")
            if model.compact and layer["rho"].dtype != torch.int16:
                raise ValueError("invalid residual dtype")
        model.counts["compact_checkpoint_loads" if model.compact else "fp32_checkpoint_loads"] += 1
        return model

    def storage(self):
        sizes = Counter()
        for layer in self.layers:
            for name, value in layer.items():
                if isinstance(value, torch.Tensor):
                    sizes[name] += value.numel() * value.element_size()
        return {"persistent_tensor_bytes": dict(sizes), "sum_bytes": sum(sizes.values()),
                "parameter_elements": sum(layer["q"].numel() for layer in self.layers),
                "scope": "owned persistent tensors; excludes allocator, intermediates, activations and eviction buffer"}


@torch.no_grad()
def exact_state(a, b):
    """Device comparisons of every saved training tensor, not just weights."""
    if a.step_number != b.step_number or a.config != b.config or a.compact != b.compact:
        return False
    if len(a.layers) != len(b.layers):
        return False
    flags = []
    for left, right in zip(a.layers, b.layers):
        if set(left) != set(right) or left["version"] != right["version"]:
            return False
        flags += [(left[key] == right[key]).all() for key in left if isinstance(left[key], torch.Tensor)]
    return bool(torch.stack(flags).all().item())
