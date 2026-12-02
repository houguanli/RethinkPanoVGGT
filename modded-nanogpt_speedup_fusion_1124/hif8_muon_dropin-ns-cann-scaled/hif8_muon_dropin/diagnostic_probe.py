"""Exercise first-invalid-stage reporting with deliberately bad NPU tensors."""

def check_diagnostics(context, report):
    import json
    import os
    import tempfile
    from pathlib import Path
    from unittest.mock import patch
    import torch
    from .runtime import META_KEY, MuonRuntime
    report["diagnostic_checks"] = []
    for kind, expected in [("gradient", "gradient.input"), ("q", "state.muon_buffer_q.before"),
                           ("scale", "state.muon_buffer_scale.before"), ("ns", "ns.entry")]:
        runtime = MuonRuntime({"momentum": {"backend": "native_hif8"},
                               "diagnostics": {"enabled": True, "output_dir": str(context.output / ("diagnostics_" + kind))}})
        gradient = torch.zeros((32,128), device="npu:0", dtype=torch.float32)
        state = {}
        if kind == "gradient":
            gradient.fill_(float("nan"))
        elif kind in {"q", "scale"}:
            state = {"muon_buffer_q": torch.zeros((32,128), device="npu:0", dtype=torch.uint8),
                     "muon_buffer_scale": torch.ones(32, device="npu:0", dtype=torch.float32),
                     META_KEY: runtime._metadata(gradient)}
            if kind == "q":
                state["muon_buffer_q"].fill_(0x80)
            else:
                state["muon_buffer_scale"].fill_(float("inf"))
        try:
            if kind == "ns":
                gradient.fill_(float("nan"))
                context.call("diagnostic_probe:ns", lambda: runtime.newton_schulz(gradient.bfloat16(), 5))
            else:
                context.call("diagnostic_probe:" + kind, lambda: runtime.prepare_momentum(
                    state, gradient, beta=.95, nesterov=True, step=3))
        except FloatingPointError as error:
            if expected not in str(error):
                raise AssertionError("wrong first-invalid stage") from error
            report["diagnostic_checks"].append({"injected": kind, "stage": expected, "detected": True})
        else:
            raise AssertionError("diagnostics did not reject injected invalid " + kind)
    # Exercise the delivered class's registered pre/post hooks and per-NS
    # callbacks, not only the backend checks in isolation.
    from .integration_smoke import optimizer_module
    module = optimizer_module()
    parameter = torch.nn.Parameter(torch.zeros((32,128), device="npu:0", dtype=torch.float32))
    parameter.grad = torch.full_like(parameter, .001)
    config = {"momentum": {"backend": "fused_hif8"}, "ns": {"backend": "native_fused"},
              "runtime": {"fallback": "error"},
              "diagnostics": {"enabled": True, "output_dir": str(context.output / "diagnostics_optimizer_hooks")}}
    with tempfile.TemporaryDirectory(prefix="muon_hook_probe_") as directory:
        path = Path(directory) / "config.json"
        path.write_text(json.dumps(config))
        with patch.dict(os.environ, {"HIF8_MUON_CONFIG": str(path)}):
            optimizer = module.Muon([{"params": [parameter], "use_muon": True}])
    for _ in range(2):
        context.call("diagnostic_probe:optimizer_step", optimizer.step)
    parameter.grad.fill_(float("nan"))
    try:
        context.call("diagnostic_probe:optimizer_bad_gradient", optimizer.step)
    except FloatingPointError as error:
        if "gradient.before" not in str(error):
            raise AssertionError("optimizer pre-hook reported wrong stage") from error
        report["diagnostic_checks"].append({"injected": "optimizer_gradient", "stage": "gradient.before", "detected": True,
                                            "finite_steps_with_post_hook_and_ns_checks": 2})
    else:
        raise AssertionError("optimizer pre-hook did not reject invalid gradient")
