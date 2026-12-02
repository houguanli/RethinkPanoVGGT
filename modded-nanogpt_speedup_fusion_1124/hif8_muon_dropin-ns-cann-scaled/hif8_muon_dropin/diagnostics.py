"""Opt-in target-device finite checks; never sanitize optimizer state."""

import json
import os
from pathlib import Path
import time


class Diagnostics:
    def __init__(self, config):
        self.config = config
        self.context = {}
        self.sequence = 0
        self.stream = None
        self.optimizer_calls = 0
        self.before = None

    def capture(self, state, gradient):
        self.before = None
        if self.active() and self.config["save_on_error"]:
            self.before = {"gradient": gradient.detach().clone(),
                           "state": {key: value.detach().clone() if hasattr(value, "detach") else value
                                     for key, value in state.items()}}

    def active(self):
        return self.config["enabled"] and (self.config["max_steps"] == 0 or
               self.context.get("step", 1) <= self.config["max_steps"])

    def check(self, stage, tensor, role="float", state=None):
        if not self.active():
            return
        import torch
        from .runtime import local_tensor
        tensor = local_tensor(tensor).detach()
        if tensor.numel() == 0:
            return
        if role == "hif8":
            invalid = (tensor == 0x80) | (tensor == 0x6f) | (tensor == 0xef)
            bad = int(invalid.sum().item())
            extra = {"nan_codes": int((tensor == 0x80).sum().item()),
                     "inf_codes": int(((tensor == 0x6f) | (tensor == 0xef)).sum().item()),
                     "zero_codes": int((tensor == 0).sum().item())}
        else:
            invalid = ~torch.isfinite(tensor)
            if role == "scale":
                invalid = invalid | (tensor < 0)
            bad = int(invalid.sum().item())
            extra = {"zero_count": int((tensor == 0).sum().item())}
            if not bad:
                extra["abs_max"] = float(tensor.abs().max().item())
        self.sequence += 1
        record = dict(self.context, stage=stage, role=role, shape=list(tensor.shape), dtype=str(tensor.dtype),
                      invalid_count=bad, time_ns=time.time_ns(), sequence=self.sequence, **extra)
        directory = Path(self.config["output_dir"]).expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        if self.stream is None:
            rank = os.getenv("RANK", "unknown")
            self.stream = (directory / "rank{}_pid{}_{}.jsonl".format(rank, os.getpid(), time.time_ns())).open("x", buffering=1)
        self.stream.write(json.dumps(record, allow_nan=False) + "\n")
        if bad:
            if self.config["save_on_error"]:
                snapshot = {"record": record, "tensor": tensor.clone(), "state": state or {}, "before": self.before}
                path = directory / "failure_pid{}_{}.pt".format(os.getpid(), time.time_ns())
                torch.save(snapshot, path)
            raise FloatingPointError("Muon first invalid stage: {}; context={}; invalid_count={}; see {}".format(
                stage, self.context, bad, directory))

    def state(self, state, suffix):
        if not self.active():
            return
        for key, role in [("muon_buffer", "float"), ("muon_buffer_q", "hif8"), ("muon_buffer_scale", "scale")]:
            if key in state:
                self.check("state." + key + "." + suffix, state[key], role, state)

    def optimizer_before(self, optimizer, args, kwargs):
        self.optimizer_calls += 1
        self._parameters(optimizer, "before")

    def optimizer_after(self, optimizer, args, kwargs):
        self._parameters(optimizer, "after")

    def _parameters(self, optimizer, suffix):
        self.before = None
        self.context = {"step": self.optimizer_calls}
        if not self.active():
            return
        for group_index, group in enumerate(optimizer.param_groups):
            for index, parameter in enumerate(group["params"]):
                self.context = {"optimizer_call": self.optimizer_calls, "step": self.optimizer_calls,
                                "group": group_index, "parameter": index}
                self.check("parameter." + suffix, parameter)
                if suffix == "before" and parameter.grad is not None:
                    self.check("gradient.before", parameter.grad)
