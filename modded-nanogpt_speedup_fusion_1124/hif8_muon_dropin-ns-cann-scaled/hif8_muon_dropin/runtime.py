"""One runtime per optimizer; communication topology remains owned by Pangu."""

from collections import Counter
from copy import deepcopy
import logging
import math

import torch

from . import codec
from .config import codec_config, config_digest, is_compressed, load_config
from .ns import fused_newton_schulz, reference_newton_schulz
from .diagnostics import Diagnostics
from .hardware import runtime_device

META_KEY = "muon_buffer_encoding"
QUANT_KEYS = ("muon_buffer_q", "muon_buffer_scale")


def local_tensor(tensor):
    return tensor.to_local() if hasattr(tensor, "to_local") else tensor


class MuonRuntime:
    def __init__(self, config=None, *, ns_reference=None):
        self.config = load_config(config)
        self.ns_reference = ns_reference or reference_newton_schulz
        self.counts = Counter()
        self._warnings = set()
        self._producer = None
        self._scaled_add = {}
        self._producer_suffix = "_queued" if self.config["runtime"]["submit_mode"] == "native_queue" else ""
        self._devices = {}
        self.diagnostics = Diagnostics(self.config["diagnostics"])
        logging.getLogger(__name__).info("Muon drop-in config=%s %s", config_digest(self.config), self.config)

    @property
    def compressed(self):
        return is_compressed(self.config)

    def report(self):
        return {"config": deepcopy(self.config), "config_sha256": config_digest(self.config),
                "calls": dict(self.counts), "fallback_reasons": sorted(self._warnings),
                "master_storage": "framework_managed_unchanged", "master_compression": False,
                "devices": dict(self._devices),
                "scaled_add_capabilities": [dict(fn.capability_report) for fn in self._scaled_add.values()]}

    def _fallback(self, reason):
        self.counts["fallback:" + reason] += 1
        if self.config["runtime"]["fallback"] == "error":
            raise RuntimeError("Muon fused path unavailable: " + reason)
        if reason not in self._warnings:
            self._warnings.add(reason)
            if self.config["runtime"]["log_fallbacks"]:
                logging.getLogger(__name__).warning("Muon uses native fallback: %s", reason)

    def _module(self, device):
        if self._producer is None:
            from .build import load_library
            hardware = runtime_device(device.index)
            self._devices[str(device)] = hardware
            self._producer = load_library(self.config["runtime"]["build_dir"], hardware["target"])
        return self._producer

    def _record_submission(self, *tensors):
        if self._producer_suffix:
            stream = torch.npu.current_stream(tensors[0].device)
            for tensor in tensors:
                tensor.record_stream(stream)

    def _metadata(self, gradient):
        return {"format_version": 1, "codec": codec_config(self.config),
                "shape": list(gradient.shape), "compute_dtype": str(gradient.dtype)}

    def _validate_state(self, state, gradient, *, check_active_codec=True):
        if not all(key in state for key in QUANT_KEYS):
            raise ValueError("compressed checkpoint must include both q and scale")
        meta = state.get(META_KEY)
        if meta is None:
            if not self.config["checkpoint"]["allow_legacy_compressed"]:
                raise ValueError("legacy compressed checkpoint has no codec metadata; explicitly set "
                                 "checkpoint.allow_legacy_compressed=true only with its exact gamma/group/m")
            meta = state[META_KEY] = self._metadata(gradient)
            logging.getLogger(__name__).warning("Assuming current codec for legacy compressed checkpoint")
        if meta.get("format_version") != 1 or tuple(meta["shape"]) != tuple(gradient.shape):
            raise ValueError("momentum checkpoint format/local shape differs; resharding requires explicit conversion")
        if check_active_codec and meta["codec"] != codec_config(self.config):
            raise ValueError("checkpoint gamma/group/m differs; restore to FP32 baseline before changing the codec")
        q, scale = (local_tensor(state[key]) for key in QUANT_KEYS)
        if q.device != gradient.device or scale.device != gradient.device:
            raise ValueError("momentum checkpoint and local gradient must share a device")
        if q.dtype != torch.uint8 or scale.dtype != torch.float32:
            raise TypeError("q must remain uint8 and scale FP32; use the drop-in load_state_dict")
        fields = meta["codec"]
        group = fields["group_size"]
        if fields["quant_mode"] == "pertensor":
            expected_q, expected_scale = gradient.numel(), 1
        else:
            width = group or (gradient.shape[-1] if gradient.ndim else 1)
            expected_scale = (gradient.numel() + width - 1) // width
            expected_q = expected_scale * width
        if q.numel() != expected_q or scale.numel() != expected_scale:
            raise ValueError("compressed checkpoint shape does not match the configured grouping")
        return meta

    def _encode_updated(self, state, buffer, gradient):
        q, scale = codec.encode(buffer, codec_config(self.config))
        if all(key in state and state[key].shape == tensor.shape for key, tensor in zip(QUANT_KEYS, (q, scale))):
            state[QUANT_KEYS[0]].copy_(q)
            state[QUANT_KEYS[1]].copy_(scale)
        else:
            state[QUANT_KEYS[0]], state[QUANT_KEYS[1]] = q, scale
        state[META_KEY] = self._metadata(gradient)
        state.pop("muon_buffer", None)
        self.diagnostics.state(state, "encoded")

    def _plain_update(self, state, gradient, *, beta, nesterov, allocator=None, template=None,
                      use_fused=False):
        if "muon_buffer_q" in state:
            meta = self._validate_state(state, gradient, check_active_codec=False)
            state["muon_buffer"] = codec.decode(state[QUANT_KEYS[0]], state[QUANT_KEYS[1]],
                                                meta["shape"], meta["codec"], dtype=gradient.dtype)
            for key in QUANT_KEYS + (META_KEY,):
                state.pop(key, None)
        if "muon_buffer" not in state:
            state["muon_buffer"] = allocator.create(template) if allocator is not None else torch.zeros_like(template)
        buffer = local_tensor(state["muon_buffer"])
        if use_fused:
            reason = self._producer_reason(gradient, nesterov)
            if reason is not None or not buffer.is_contiguous() or buffer.dtype != torch.float32:
                self._fallback(reason or "noncontiguous/non-FP32 momentum")
            else:
                output = torch.empty_like(gradient, dtype=torch.bfloat16)
                module = self._module(gradient.device)
                with torch.npu.device(gradient.device):
                    self._record_submission(buffer, gradient, output)
                    getattr(module, "momentum_easyasc_fp32_producer" + self._producer_suffix)(buffer.view(-1, 128), gradient.view(-1, 128),
                                                         buffer.view(-1, 128), output.view(-1, 128),
                                                         gradient.numel() // 128, beta)
                self.counts["momentum.fused_fp32"] += 1
                self.counts["submit." + self.config["runtime"]["submit_mode"]] += 1
                self.diagnostics.check("momentum.updated", buffer, state=state)
                self.diagnostics.check("ns.input", output, state=state)
                return output, buffer
        buffer.mul_(beta).add_(gradient)
        ns_input = gradient.add(buffer, alpha=beta) if nesterov else buffer
        output = ns_input.bfloat16()
        self.counts["momentum.original"] += 1
        self.diagnostics.check("momentum.updated", buffer, state=state)
        self.diagnostics.check("ns.input", output, state=state)
        return output, buffer

    @staticmethod
    def _producer_reason(gradient, nesterov):
        if gradient.device.type != "npu":
            return "EasyASC producer requires an Ascend NPU"
        if gradient.dtype != torch.float32:
            return "producer specialization requires FP32 gradients"
        if not gradient.is_contiguous() or gradient.numel() % 128:
            return "producer specialization requires contiguous gradients and numel divisible by 128"
        if not nesterov:
            return "producer specialization requires nesterov=true"
        return None

    @torch.no_grad()
    def prepare_momentum(self, state, gradient, *, beta, nesterov, step, allocator=None, context=None):
        template = gradient
        gradient = local_tensor(gradient)
        if self.config["diagnostics"]["enabled"]:
            self.diagnostics.context = dict(context or {}, step=step, state_id=hex(id(state)))
            self.diagnostics.capture(state, gradient)
            self.diagnostics.check("gradient.input", gradient, state=state)
            self.diagnostics.state(state, "before")
        if gradient.numel() == 0:
            self.counts["momentum.empty_shard"] += 1
            return gradient.bfloat16()
        backend = self.config["momentum"]["backend"]
        if not self.compressed:
            return self._plain_update(state, gradient, beta=beta, nesterov=nesterov, allocator=allocator,
                                      template=template, use_fused=backend == "fused_fp32")[0]
        if allocator is not None:
            raise ValueError("compressed momentum does not support virtual_allocator")
        if gradient.device.type != "npu" or gradient.dtype not in (torch.float32, torch.bfloat16):
            raise TypeError("HiF8 momentum requires NPU FP32/BF16 gradients")
        fields = self.config["momentum"]
        warmup = fields["warmup_steps"]
        if step <= warmup:
            ns_input, buffer = self._plain_update(state, gradient, beta=beta, nesterov=nesterov, template=template)
            if step == warmup:
                self._encode_updated(state, buffer, gradient)
            return ns_input
        reason = self._producer_reason(gradient, nesterov)
        if fields["gamma"] != 2.5 or fields["quant_mode"] != "pertoken" or fields["group_size"] != 128:
            reason = "HiF8 producer specialization is gamma=2.5, pertoken, group_size=128"
        if backend == "fused_hif8" and reason is not None:
            self._fallback(reason)
        # Initialize/migrate once using the real existing FP32/BF16 momentum.
        # Do not reset a resumed buffer or quantize it before this step's NS input.
        if "muon_buffer_q" not in state:
            ns_input, buffer = self._plain_update(state, gradient, beta=beta, nesterov=nesterov, template=template)
            self._encode_updated(state, buffer, gradient)
            self.counts["momentum.encode_transition"] += 1
            return ns_input
        meta = self._validate_state(state, gradient)
        if backend == "fused_hif8" and reason is None:
            q, scale = (state[key] for key in QUANT_KEYS)
            if not q.is_contiguous() or not scale.is_contiguous():
                self._fallback("compressed state is noncontiguous")
            else:
                output = torch.empty_like(gradient, dtype=torch.bfloat16)
                module = self._module(gradient.device)
                with torch.npu.device(gradient.device):
                    self._record_submission(q, scale, gradient, output)
                    getattr(module, "momentum_easyasc_producer" + self._producer_suffix)(q.view(-1, 128), scale.view(1, -1), gradient.view(-1, 128),
                                                    q.view(-1, 128), scale.view(1, -1), output.view(-1, 128),
                                                    gradient.numel() // 128, beta, fields["m"] or 32768.0)
                self.counts["momentum.fused_hif8"] += 1
                self.counts["submit." + self.config["runtime"]["submit_mode"]] += 1
                self.diagnostics.check("ns.input", output, state=state)
                self.diagnostics.state(state, "fused_after")
                return output
        buffer = codec.decode(state[QUANT_KEYS[0]], state[QUANT_KEYS[1]], meta["shape"],
                              meta["codec"], dtype=gradient.dtype)
        self.diagnostics.check("momentum.decoded", buffer, state=state)
        buffer.mul_(beta).add_(gradient)
        self.diagnostics.check("momentum.updated", buffer, state=state)
        ns_input = (gradient.add(buffer, alpha=beta) if nesterov else buffer).bfloat16()
        self.diagnostics.check("ns.input", ns_input, state=state)
        self._encode_updated(state, buffer, gradient)
        self.counts["momentum.native_hif8"] += 1
        return ns_input

    @torch.no_grad()
    def prepare_newton_schulz(self, gradient, *, probe_call=None):
        """Resolve/probe before timed calls; never substitute a different NS."""
        if self.config["ns"]["backend"] != "cann_scaled":
            return None
        if (gradient.device.type != "npu" or gradient.dtype not in (torch.float16, torch.bfloat16)
                or gradient.ndim < 2 or any(size <= 0 for size in gradient.shape)):
            raise ValueError("cann_scaled NS requires nonempty NPU FP16/BF16 tensors with ndim>=2")
        key = (gradient.device.index, gradient.dtype)
        if probe_call is not None or key not in self._scaled_add:
            from .scaled_matmul import get_scaled_add_matmul
            with torch.npu.device(gradient.device):
                self._scaled_add[key] = get_scaled_add_matmul(gradient.dtype, probe_call=probe_call)
        return self._scaled_add[key]

    @torch.no_grad()
    def newton_schulz(self, gradient, steps):
        check = self.diagnostics.check if self.diagnostics.active() else None
        if self.config["ns"]["backend"] == "cann_scaled":
            from .pangu_ns import zeropower_via_newtonschulz5
            scaled_add = self.prepare_newton_schulz(gradient)
            self.counts["ns.cann_scaled"] += 1
            with torch.npu.device(gradient.device):
                return zeropower_via_newtonschulz5(gradient, steps, scaled_add, check=check,
                    before_matmul=getattr(self, "_on_ns_matmul_ready", None))
        if self.config["ns"]["backend"] == "original":
            self.counts["ns.original"] += 1
            if check:
                return reference_newton_schulz(gradient, steps, check=check)
            return self.ns_reference(gradient, steps)
        reason = None
        if gradient.device.type != "npu" or gradient.dtype != torch.bfloat16 or gradient.ndim not in (2, 3):
            reason = "native NS fusion requires 2D/3D NPU BF16 matrices"
        else:
            import torch_npu
            if not hasattr(torch_npu, "npu_fused_matmul"):
                reason = "installed torch_npu has no npu_fused_matmul"
        if reason:
            self._fallback(reason)
            self.counts["ns.original"] += 1
            return self.ns_reference(gradient, steps)
        # Do not swallow device/runtime failures: a failed NPU context cannot be
        # repaired by silently rerunning the stateful optimizer on another path.
        self.counts["ns.native_fused"] += 1
        self.counts["ns.native_baddbmm" if gradient.ndim == 3 and gradient.shape[0] > 1
                    else "ns.native_fused_matmul"] += 1
        return fused_newton_schulz(gradient, steps, check=check)
