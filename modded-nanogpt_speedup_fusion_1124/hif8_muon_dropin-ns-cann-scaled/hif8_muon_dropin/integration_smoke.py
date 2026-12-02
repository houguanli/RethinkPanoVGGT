"""NPU integration smoke using the delivered class and import-only Pangu stubs.

No distributed collectives are mocked or claimed validated here. Full Muon
steps run in its existing non-distributed mode. FsdpMuon coverage is limited
to its local momentum/routing method; actual FSDP/HSDP needs the training env.
"""

import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
from unittest.mock import patch


def optimizer_module():
    modules = {}
    for name in ("pangu", "pangu.training", "pangu.training.global_vars", "pangu.core",
                 "pangu.core.utils", "pangu.logger"):
        modules[name] = types.ModuleType(name)
    modules["pangu.training.global_vars"].get_args = lambda: types.SimpleNamespace(muon_fsdp_comm_strategy="all_gather")
    modules["pangu.core.utils"].to_local_if_dtensor = lambda value: value.to_local() if hasattr(value, "to_local") else value
    modules["pangu.logger"].log_single_rank = lambda *args, **kwargs: None
    path = Path(__file__).parent / "replacement/moun_companding_complete.py"
    spec = importlib.util.spec_from_file_location("_hif8_muon_integration_smoke", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module


def optimizer_smoke(context, report):
    import torch
    from .runtime import MuonRuntime, QUANT_KEYS
    module = optimizer_module()
    report["integration_scope"] = "real delivered Muon non-distributed steps; import-only Pangu stubs; FsdpMuon local momentum only"
    initial = torch.randn((128, 512), dtype=torch.float32, device="npu:0") * .01
    adam_initial = torch.randn((128,), dtype=torch.float32, device="npu:0") * .01

    def make(momentum, ns):
        p = torch.nn.Parameter(initial.clone())
        adam = torch.nn.Parameter(adam_initial.clone())
        config = {"momentum": {"backend": momentum}, "ns": {"backend": ns}, "runtime": {"fallback": "error"}}
        with tempfile.TemporaryDirectory(prefix="hif8_muon_config_") as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(config))
            with patch.dict(os.environ, {"HIF8_MUON_CONFIG": str(path)}):
                optimizer = module.Muon([{"params": [p], "use_muon": True},
                                         {"params": [adam], "use_muon": False}])
        return optimizer, p, adam

    arms = {"original": make("original", "original"), "fused_fp32": make("fused_fp32", "original"),
            "hif8_native": make("native_hif8", "native_fused"),
            "hif8_fused": make("fused_hif8", "native_fused")}
    for step in range(1, 6):
        gradient = torch.randn_like(initial) * .01
        adam_gradient = torch.randn_like(adam_initial) * .01
        for name, (optimizer, p, adam) in arms.items():
            p.grad, adam.grad = gradient.clone(), adam_gradient.clone()
            context.call("optimizer.step:" + name, optimizer.step)
        fp = context.metrics("metrics:optimizer.fp32", arms["fused_fp32"][1], arms["original"][1])
        hi = context.metrics("metrics:optimizer.hif8", arms["hif8_fused"][1], arms["hif8_native"][1])
        compression = context.metrics("metrics:optimizer.compression", arms["hif8_fused"][1], arms["original"][1])
        adam = context.metrics("metrics:optimizer.adam", arms["hif8_fused"][2], arms["original"][2])
        report["accuracy"].append({"kind": "non_distributed_muon_step", "step": step,
                                   "fp32_fused_vs_original": fp, "hif8_fused_vs_native": hi,
                                   "hif8_vs_fp32_parameter": compression, "adam_unchanged": adam})
        if hi["finite"] and hi["relative_l2"] > .005:
            report.setdefault("precision_gate_failures", []).append({"test": "fused_vs_native_hif8_parameter",
                "step": step, "relative_l2": hi["relative_l2"], "limit": .005})
        if not fp["equal"] or not hi["finite"] or not adam["equal"]:
            raise AssertionError("delivered optimizer step changed backend or AdamW behavior")
    original, p, adam = arms["hif8_fused"]
    # Serialize the actual optimizer checkpoint, not a hand-constructed q pair.
    checkpoint = io.BytesIO()
    context.call("checkpoint:save", lambda: torch.save(original.state_dict(), checkpoint))
    checkpoint.seek(0)
    loaded = context.call("checkpoint:read", lambda: torch.load(checkpoint, weights_only=False))
    resumed, p2, adam2 = make("fused_hif8", "native_fused")
    p2.data.copy_(p.data)
    adam2.data.copy_(adam.data)
    context.call("checkpoint:load", lambda: resumed.load_state_dict(loaded))
    for key in QUANT_KEYS:
        metrics = context.metrics("metrics:checkpoint:" + key, resumed.state[p2][key], original.state[p][key])
        report["accuracy"].append({"kind": "checkpoint_tensor", "field": key, "metrics": metrics})
        if not metrics["equal"] or resumed.state[p2][key].dtype != original.state[p][key].dtype:
            raise AssertionError("checkpoint changed compressed state bytes/scales")
    gradient, adam_gradient = torch.randn_like(initial) * .01, torch.randn_like(adam_initial) * .01
    for name, opt, parameter, adam_parameter in [("continued", original, p, adam), ("resumed", resumed, p2, adam2)]:
        parameter.grad, adam_parameter.grad = gradient.clone(), adam_gradient.clone()
        context.call("checkpoint:next_step:" + name, opt.step)
    resumed_metrics = context.metrics("metrics:checkpoint:next_step", p2, p)
    report["accuracy"].append({"kind": "checkpoint_next_step", "metrics": resumed_metrics})
    if not resumed_metrics["equal"]:
        raise AssertionError("resumed Muon differs from uninterrupted execution")
    # Decode on load when switching to FP32, then preserve that real momentum.
    plain, plain_p, _ = make("original", "original")
    context.call("checkpoint:decode_to_fp32", lambda: plain.load_state_dict(loaded))
    if plain.state[plain_p]["muon_buffer"].dtype != torch.float32 or any(key in plain.state[plain_p] for key in QUANT_KEYS):
        raise AssertionError("FP32 checkpoint migration did not release compressed state")
    report["checkpoint_fp32_migration"] = "passed"
    # Exercise exactly the delivered FsdpMuon local routing method, without
    # pretending this validates process groups, collectives or sharded NS.
    fp_param = torch.nn.Parameter(initial.clone())
    fp_param.grad = gradient.clone()
    fsdp = module.FsdpMuon.__new__(module.FsdpMuon)
    torch.optim.Optimizer.__init__(fsdp, [{"params": [fp_param], "use_muon": True}],
                                  {"momentum": .95, "nesterov": True})
    fsdp._hif8_runtime = MuonRuntime({"momentum": {"backend": "fused_hif8"}, "runtime": {"fallback": "error"}})
    fsdp.replicate_size, fsdp.dp_group = 1, None
    direct_state = {}
    direct_runtime = MuonRuntime({"momentum": {"backend": "fused_hif8"}, "runtime": {"fallback": "error"}})
    for step in (1, 2):
        groups, shards = context.call("fsdp:local_momentum", fsdp._update_muon_momentum)
        expected = context.call("fsdp:reference_local_momentum", lambda: direct_runtime.prepare_momentum(
            direct_state, gradient, beta=.95, nesterov=True, step=step))
        metrics = context.metrics("metrics:fsdp_local", groups[0][fp_param], expected)
        report["accuracy"].append({"kind": "fsdp_local_momentum_only", "step": step, "metrics": metrics})
        if shards or not metrics["equal"]:
            raise AssertionError("FsdpMuon local momentum/routing differs")
    report["runtime_reports"].extend(optimizer.hif8_runtime_report() for optimizer, _, _ in arms.values())
