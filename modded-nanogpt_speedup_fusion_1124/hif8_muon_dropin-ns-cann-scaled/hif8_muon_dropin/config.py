"""Strict, dependency-free configuration; read once per optimizer instance."""

from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path


DEFAULTS = {
    "schema_version": 1,
    "momentum": {"backend": "original", "gamma": 2.5, "group_size": 128,
                 "quant_mode": "pertoken", "m": 15.0, "warmup_steps": 0},
    "ns": {"backend": "original"},
    "communication": {"overlap_allgather_ns": False, "overlap_momentum": False,
                      "momentum_prefetch": "early"},
    "runtime": {"fallback": "native", "build_dir": None, "log_fallbacks": True, "submit_mode": "direct"},
    "checkpoint": {"allow_legacy_compressed": False},
    "master": {"storage": "fp32"},
    "diagnostics": {"enabled": False, "max_steps": 10, "output_dir": "runs/muon_diagnostics",
                    "save_on_error": True, "path_summary_steps": 0},
}


def _merge(default, override, path=""):
    if not isinstance(override, dict):
        raise ValueError("config {} must be an object".format(path or "root"))
    unknown = set(override) - set(default)
    if unknown:
        raise ValueError("unknown config keys at {}: {}".format(path or "root", sorted(unknown)))
    result = deepcopy(default)
    for key, value in override.items():
        result[key] = _merge(default[key], value, path + "." + key) if isinstance(default[key], dict) else value
    return result


def _flag(name, default="0"):
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


def load_config(value=None):
    """Explicit dict/path > HIF8_MUON_CONFIG > legacy env > disabled baseline."""
    if value is None:
        value = os.getenv("HIF8_MUON_CONFIG")
    if isinstance(value, (str, os.PathLike)):
        with Path(value).expanduser().open(encoding="utf-8") as stream:
            value = json.load(stream)
    if value is None:
        value = {}
        if _flag("HIF8_MUON_STATE"):
            gamma = float(os.getenv("HIF8_MUON_COMPANDING_GAMMA", "1.25")) if _flag("HIF8_MUON_COMPANDING") else 1.0
            value = {"momentum": {"backend": "native_hif8", "gamma": gamma,
                     "group_size": int(os.getenv("HIF8_MUON_GROUP_SIZE", "32")),
                     "m": float(os.getenv("HIF8_MUON_M", "0")),
                     "warmup_steps": int(os.getenv("HIF8_MUON_WARMUP_STEPS", "0"))}}
    result = _merge(DEFAULTS, value)
    if type(result["schema_version"]) is not int or result["schema_version"] != 1:
        raise ValueError("only config schema_version=1 is supported")
    momentum = result["momentum"]
    if momentum["backend"] not in {"original", "fused_fp32", "native_hif8", "fused_hif8"}:
        raise ValueError("unsupported momentum.backend: " + repr(momentum["backend"]))
    for name, minimum in [("gamma", 1), ("m", 0)]:
        item = momentum[name]
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item) or item < minimum:
            raise ValueError("momentum.{} must be a finite number >= {}".format(name, minimum))
    if momentum["m"] > 32768:
        raise ValueError("momentum.m must be <= 32768; 0 selects native HiF8 maximum")
    if momentum["quant_mode"] not in {"pertoken", "pertensor"}:
        raise ValueError("momentum.quant_mode must be pertoken or pertensor")
    if momentum["quant_mode"] == "pertensor":
        momentum["group_size"] = None
    group = momentum["group_size"]
    if group is not None and (type(group) is not int or group <= 0):
        raise ValueError("momentum.group_size must be a positive integer or null")
    if type(momentum["warmup_steps"]) is not int or momentum["warmup_steps"] < 0:
        raise ValueError("momentum.warmup_steps must be a non-negative integer")
    if result["ns"]["backend"] not in {"original", "native_fused", "cann_scaled"}:
        raise ValueError("ns.backend must be original, native_fused or cann_scaled")
    if result["runtime"]["fallback"] not in {"native", "error"}:
        raise ValueError("runtime.fallback must be native or error")
    if result["runtime"]["submit_mode"] not in {"direct", "native_queue"}:
        raise ValueError("runtime.submit_mode must be direct or native_queue")
    if result["runtime"]["build_dir"] is not None and not isinstance(result["runtime"]["build_dir"], str):
        raise ValueError("runtime.build_dir must be a path string or null")
    for section, key in [("runtime", "log_fallbacks"), ("communication", "overlap_allgather_ns"),
                         ("communication", "overlap_momentum"),
                         ("checkpoint", "allow_legacy_compressed")]:
        if type(result[section][key]) is not bool:
            raise ValueError("{}.{} must be a JSON boolean".format(section, key))
    if result["communication"]["overlap_momentum"]:
        if result["runtime"]["submit_mode"] != "native_queue":
            raise ValueError("overlap_momentum requires runtime.submit_mode=native_queue")
        if result["communication"]["overlap_allgather_ns"]:
            raise ValueError("overlap_momentum applies to plain Muon; overlap_allgather_ns applies to FsdpMuon")
    prefetch = result["communication"]["momentum_prefetch"]
    if prefetch not in {"early", "ns_ready"}:
        raise ValueError("communication.momentum_prefetch must be early or ns_ready")
    if prefetch == "ns_ready" and (not result["communication"]["overlap_momentum"] or result["ns"]["backend"] != "cann_scaled"):
        raise ValueError("ns_ready prefetch requires overlap_momentum and the same cann_scaled NS")
    for key in ("enabled", "save_on_error"):
        if type(result["diagnostics"][key]) is not bool:
            raise ValueError("diagnostics.{} must be a JSON boolean".format(key))
    if type(result["diagnostics"]["max_steps"]) is not int or result["diagnostics"]["max_steps"] < 0:
        raise ValueError("diagnostics.max_steps must be a non-negative integer; 0 checks every step")
    if type(result["diagnostics"]["path_summary_steps"]) is not int or result["diagnostics"]["path_summary_steps"] < 0:
        raise ValueError("diagnostics.path_summary_steps must be a non-negative integer; 0 disables path summaries")
    if not isinstance(result["diagnostics"]["output_dir"], str) or not result["diagnostics"]["output_dir"]:
        raise ValueError("diagnostics.output_dir must be a nonempty path string")
    if result["master"]["storage"] != "fp32":
        raise ValueError("this drop-in keeps master.storage=fp32; compressed backing is not integrated")
    return result


def is_compressed(config):
    return config["momentum"]["backend"] in {"native_hif8", "fused_hif8"}


def codec_config(config):
    fields = config["momentum"]
    return {key: fields[key] for key in ("gamma", "group_size", "quant_mode", "m")}


def config_digest(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
