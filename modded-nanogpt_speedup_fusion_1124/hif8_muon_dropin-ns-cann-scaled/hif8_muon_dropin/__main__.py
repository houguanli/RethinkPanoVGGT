"""Small entry point for configuration, doctor, build, deployment and validation."""

import argparse
import importlib
import json
import os
from pathlib import Path
import sys

from . import __version__
from .config import config_digest, load_config


def doctor(config):
    result = {"package_version": __version__, "python": sys.version.split()[0],
              "config": config, "config_sha256": config_digest(config),
              "npu_executed": False, "checks": {}, "ready": True}
    for name in ("torch", "torch_npu"):
        try:
            module = importlib.import_module(name)
            result["checks"][name] = {"version": module.__version__, "path": str(Path(module.__file__).resolve())}
        except (ImportError, OSError, RuntimeError) as error:
            result["checks"][name] = {"error": str(error)}
            result["ready"] = False
    if not result["ready"]:
        return result
    import torch_npu
    for name in ("npu_dynamic_quant", "npu_anti_quant", "npu_fused_matmul"):
        needed = (name == "npu_fused_matmul" and config["ns"]["backend"] == "native_fused") or (
            name != "npu_fused_matmul" and config["momentum"]["backend"].endswith("hif8"))
        exists = hasattr(torch_npu, name)
        result["checks"][name] = {"available": exists, "required": needed}
        if needed and not exists:
            result["ready"] = False
    if config["ns"]["backend"] == "cann_scaled":
        try:
            module = importlib.import_module("cann_ops_nn")
            available = callable(getattr(module, "fused_matmul", None))
            result["checks"]["cann_ops_nn"] = {
                "version": getattr(module, "__version__", "unknown"), "available": available,
                "required": True, "scale_add_probe": "pending: run ns-check on the target NPU",
            }
            if not available:
                result["ready"] = False
        except (ImportError, OSError, RuntimeError) as error:
            result["checks"]["cann_ops_nn"] = {"required": True, "error": str(error)}
            result["ready"] = False
    if config["momentum"]["backend"].startswith("fused_"):
        try:
            from .build import load_library
            module = load_library(config["runtime"]["build_dir"])
            result["checks"]["producer_library"] = {"path": module.__file__, "abi_and_hash_verified": True}
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            result["checks"]["producer_library"] = {"error": str(error)}
            result["ready"] = False
    result["checks"]["training_scope"] = "No tensors allocated: run target NPU validation and the actual training A/B."
    return result


def main():
    if len(sys.argv) > 1 and sys.argv[1] in {"build", "install", "validate", "simulate", "ns-check", "install-cann-nn"}:
        name = sys.argv.pop(1).replace("-", "_")
        importlib.import_module("hif8_muon_dropin." + name).main()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["show-config", "doctor"])
    parser.add_argument("--config")
    parser.add_argument("--output")
    args = parser.parse_args()
    config = load_config(args.config)
    result = config if args.command == "show-config" else doctor(config)
    rendered = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        Path(args.output).write_text(rendered)
    print(rendered, end="")
    if args.command == "doctor" and not result["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
