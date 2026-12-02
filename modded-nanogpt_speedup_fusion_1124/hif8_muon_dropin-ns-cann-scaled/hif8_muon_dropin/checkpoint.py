"""Keep quantization bytes/scales intact across Optimizer checkpoint casting."""

from copy import deepcopy
from collections import Counter
import json
import logging

import torch

from . import codec
from . import __version__
from .config import codec_config
from .runtime import META_KEY, QUANT_KEYS, local_tensor

CHECKPOINT_KEY = "hif8_muon_dropin"


class OptimizerStateMixin:
    def _hif8_setup_diagnostics(self):
        diagnostics = self._hif8_runtime.diagnostics
        if diagnostics.config["enabled"]:
            self.register_step_pre_hook(diagnostics.optimizer_before)
            self.register_step_post_hook(diagnostics.optimizer_after)
        if diagnostics.config["path_summary_steps"]:
            self.register_step_post_hook(self._hif8_path_summary)

    def _hif8_path_summary(self, optimizer, args, kwargs):
        """Host metadata only: no isfinite/item/norm, data copies or NPU synchronization."""
        limit = self._hif8_runtime.config["diagnostics"]["path_summary_steps"]
        step = getattr(self, "_hif8_path_summary_calls", 0) + 1
        self._hif8_path_summary_calls = step
        if step > limit:
            return
        counts = dict(self._hif8_runtime.counts)
        previous = getattr(self, "_hif8_path_previous_counts", {})
        delta = {key: value - previous.get(key, 0) for key, value in counts.items()
                 if value != previous.get(key, 0)}
        self._hif8_path_previous_counts = counts
        layouts = Counter()
        for group in self.param_groups:
            if not group.get("use_muon", False):
                continue
            for parameter in group["params"]:
                if parameter.grad is None:
                    layouts[("no_gradient",)] += 1
                    continue
                gradient = local_tensor(parameter.grad)
                layouts[(tuple(gradient.shape), str(gradient.dtype), bool(gradient.is_contiguous()),
                         gradient.numel(), gradient.numel() % 128)] += 1
        report = {"kind": "HIF8_MUON_PATH_SUMMARY", "optimizer_class": type(self).__name__,
                  "package_version": __version__,
                  "optimizer_instance": hex(id(self)), "summary_step": step,
                  "actual_call_delta": delta, "actual_call_total": counts,
                  "fallback_reasons": sorted(self._hif8_runtime._warnings),
                  "config": deepcopy(self._hif8_runtime.config),
                  "producer_library": getattr(self._hif8_runtime._producer, "__file__", None),
                  "gradient_layouts": [{"layout_shape_dtype_contiguous_numel_tail": key, "parameters": count}
                                       for key, count in layouts.items()],
                  "scope": "host metadata and actual runtime counters; diagnostic logging is not a timing result"}
        logging.getLogger(__name__).warning("%s", json.dumps(report, ensure_ascii=False))

    def hif8_runtime_report(self):
        result = self._hif8_runtime.report()
        result["parameter_dtypes"] = sorted({str(local_tensor(p).dtype)
                                              for group in self.param_groups for p in group["params"]})
        return result

    def state_dict(self):
        result = super().state_dict()
        result[CHECKPOINT_KEY] = {"format_version": 1, "config": deepcopy(self._hif8_runtime.config),
                                  "report": self.hif8_runtime_report()}
        return result

    def load_state_dict(self, state_dict):
        runtime = self._hif8_runtime
        incoming = dict(state_dict)
        package = incoming.pop(CHECKPOINT_KEY, None)
        if package is not None and package.get("format_version") != 1:
            raise ValueError("unsupported Muon drop-in checkpoint format")
        incoming["state"] = {}
        protected = {}
        for key, state in state_dict["state"].items():
            if not isinstance(state, dict) or not any(k in state for k in QUANT_KEYS):
                incoming["state"][key] = state
                continue
            if not all(k in state for k in QUANT_KEYS):
                raise ValueError("compressed checkpoint requires both q and scale")
            if state[QUANT_KEYS[0]].dtype != torch.uint8 or state[QUANT_KEYS[1]].dtype != torch.float32:
                raise TypeError("checkpoint q must be uint8 and scale FP32 before optimizer loading")
            meta = deepcopy(state.get(META_KEY))
            if meta is None and not runtime.config["checkpoint"]["allow_legacy_compressed"]:
                raise ValueError("legacy compressed checkpoint needs explicit codec confirmation")
            if meta is not None:
                if meta.get("format_version") != 1:
                    raise ValueError("unsupported momentum encoding format")
                if runtime.compressed and meta["codec"] != codec_config(runtime.config):
                    raise ValueError("checkpoint codec differs from config; restore to FP32 before changing gamma/group/m")
            protected[key] = (state[QUANT_KEYS[0]], state[QUANT_KEYS[1]], meta)
            # Do not let torch.optim cast either tensor through param.dtype:
            # a BF16 parameter would irreversibly round a FP32 scale.
            incoming["state"][key] = {k: v for k, v in state.items() if k not in QUANT_KEYS + (META_KEY,)}
        result = super().load_state_dict(incoming)
        saved_ids = [key for group in state_dict["param_groups"] for key in group["params"]]
        params = [p for group in self.param_groups for p in group["params"]]
        for key, parameter in zip(saved_ids, params):
            if key not in protected:
                continue
            raw_q, raw_scale, meta = protected[key]
            local = local_tensor(parameter)
            q = local_tensor(raw_q).to(device=local.device, dtype=torch.uint8)
            scale = local_tensor(raw_scale).to(device=local.device, dtype=torch.float32)
            if meta is None:
                meta = {"format_version": 1, "codec": codec_config(runtime.config),
                        "shape": list(local.shape), "compute_dtype": str(local.dtype)}
            state = self.state[parameter]
            if runtime.compressed:
                state[QUANT_KEYS[0]], state[QUANT_KEYS[1]], state[META_KEY] = q, scale, meta
                state.pop("muon_buffer", None)
            else:
                dtype = {"torch.float32": torch.float32, "torch.bfloat16": torch.bfloat16}.get(meta["compute_dtype"])
                if dtype is None:
                    raise ValueError("unsupported checkpoint momentum compute dtype")
                state["muon_buffer"] = codec.decode(q, scale, meta["shape"], meta["codec"], dtype=dtype)
                for field in QUANT_KEYS + (META_KEY,):
                    state.pop(field, None)
        return result


def synchronize_replica_momentum(optimizer):
    """Checkpoint-only HSDP synchronization; broadcast q and FP32 scales separately.

    The source's local shapes/dtypes travel as metadata. Scale length is the
    number of groups, never the parameter's element count. No checkpoint sync
    collective is added to the regular optimizer step.
    """
    import torch.distributed as dist
    dtype_map = {"torch.float32": torch.float32, "torch.bfloat16": torch.bfloat16,
                 "torch.uint8": torch.uint8}
    for group_key, group in enumerate(optimizer.param_groups):
        if not group.get("use_muon", False):
            continue
        assignment = optimizer.replicate_param_assignment.get(group_key, {})
        for source in sorted(set(assignment.values())):
            params = [p for p in group["params"] if assignment.get(p) == source]
            if not params:
                continue
            device = local_tensor(params[0]).device
            header = None
            if optimizer.replicate_rank == source:
                try:
                    entries = []
                    for parameter in params:
                        state = optimizer.state.get(parameter, {})
                        quantized = "muon_buffer_q" in state
                        keys = QUANT_KEYS if quantized else (("muon_buffer",) if "muon_buffer" in state else ())
                        if quantized and META_KEY not in state:
                            raise ValueError("compressed checkpoint state has no encoding metadata")
                        entries.append({"parameter_shape": list(parameter.shape),
                                        "encoding": deepcopy(state.get(META_KEY)),
                                        "tensors": {key: {"shape": list(local_tensor(state[key]).shape),
                                                            "dtype": str(local_tensor(state[key]).dtype)}
                                                    for key in keys}})
                    header = {"entries": entries}
                except (ValueError, TypeError, KeyError) as error:
                    header = {"error": str(error)}
            objects = [header]
            dist.broadcast_object_list(objects, group=optimizer.replicate_group, group_src=source, device=device)
            header = objects[0]
            if "error" in header:
                raise ValueError("replica checkpoint metadata: " + header["error"])
            if len(header["entries"]) != len(params):
                raise ValueError("replica parameter assignment differs between ranks")
            buckets = {}
            for parameter, entry in zip(params, header["entries"]):
                if list(parameter.shape) != entry["parameter_shape"]:
                    raise ValueError("replica parameter order/shape differs between ranks")
                state = optimizer.state[parameter]
                for key in ("muon_buffer",) + QUANT_KEYS + (META_KEY,):
                    if key not in entry["tensors"]:
                        state.pop(key, None)
                if entry["encoding"] is not None:
                    state[META_KEY] = entry["encoding"]
                for key, descriptor in entry["tensors"].items():
                    dtype = dtype_map.get(descriptor["dtype"])
                    if dtype is None:
                        raise TypeError("unsupported replicated momentum dtype")
                    existing = local_tensor(state[key]) if key in state else None
                    shape = tuple(descriptor["shape"])
                    if existing is None or existing.shape != shape or existing.dtype != dtype:
                        state[key] = torch.empty(shape, dtype=dtype, device=device)
                    tensor = local_tensor(state[key])
                    buckets.setdefault(dtype, []).append(tensor)
            for dtype, tensors in buckets.items():
                alignment = 512 // torch.empty((), dtype=dtype).element_size()
                offsets, count = [], 0
                for tensor in tensors:
                    padded = ((tensor.numel() + alignment - 1) // alignment) * alignment
                    offsets.append((count, tensor.numel()))
                    count += padded
                if count == 0:
                    continue
                packed = torch.empty(count, dtype=dtype, device=device)
                if optimizer.replicate_rank == source:
                    packed.zero_()
                    for tensor, (offset, size) in zip(tensors, offsets):
                        packed[offset:offset + size].copy_(tensor.reshape(-1))
                dist.broadcast(packed, src=None, group=optimizer.replicate_group, group_src=source)
                for tensor, (offset, size) in zip(tensors, offsets):
                    tensor.copy_(packed[offset:offset + size].view(tensor.shape))
