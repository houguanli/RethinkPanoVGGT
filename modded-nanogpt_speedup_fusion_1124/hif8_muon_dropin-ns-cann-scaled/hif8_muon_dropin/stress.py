"""Consecutive NPU updates and toy training; not actual model/loss acceptance."""

import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch


def long_run(context, report, steps, *, ns_backend=None, momentum_stress=True, ns_steps=5, submit_mode="direct"):
    import torch
    from .runtime import MuonRuntime
    from .integration_smoke import optimizer_module
    section = report["long_run"] = {"steps_per_case": steps, "momentum": [], "toy_training": [],
                                    "ns_override": ns_backend, "ns_steps": ns_steps,
                                    "scope": "NPU stress and fixed synthetic regression only; not real training loss"}
    for m in ((15.0, 224.0) if momentum_stress else ()):
        for magnitude in (0.0, 1e-30, 1e-18, 1e-15, .01):
            states = [{}, {}]
            runtimes = [MuonRuntime({"momentum": {"backend": backend, "m": m},
                                     "runtime": {"fallback": "error"}})
                        for backend in ("native_hif8", "fused_hif8")]
            gradient = torch.full((32, 128), magnitude, dtype=torch.float32, device="npu:0")
            gradient[::2].neg_()
            for step in range(1, steps + 1):
                # Includes full-zero groups and a gradient sign change while
                # retaining q/scale from the preceding step, without reset.
                if step % 17 == 0:
                    gradient.neg_()
                for backend, runtime, state in zip(("native_hif8", "fused_hif8"), runtimes, states):
                    output = context.call("stress:momentum:" + backend, lambda: runtime.prepare_momentum(
                        state, gradient, beta=.95, nesterov=True, step=step))
                    def inspect():
                        q, scale = state["muon_buffer_q"], state["muon_buffer_scale"]
                        return bool((torch.isfinite(output).all() & torch.isfinite(scale).all() & (scale >= 0).all() &
                                     ~((q == 0x80) | (q == 0x6f) | (q == 0xef)).any()).item())
                    if not context.call("stress:finite:" + backend, inspect):
                        raise FloatingPointError("stateful momentum stress failed: backend={}, m={}, magnitude={}, step={}".format(
                            backend, m, magnitude, step))
            section["momentum"].append({"m": m, "gradient_magnitude": magnitude, "steps": steps, "all_finite": True})
    # Each arm receives identical initial parameters and fixed regression data.
    # The actual backward gradients evolve with its own parameter updates.
    module = optimizer_module()
    torch.npu.manual_seed(20261103)
    inputs = torch.randn((16, 128), dtype=torch.float32, device="npu:0") * .1
    targets = torch.randn((16, 32), dtype=torch.float32, device="npu:0") * .1
    initial = torch.randn((32, 128), dtype=torch.float32, device="npu:0") * .01
    arms = []
    variants = [("baseline", "original", "original"), ("fp32_fused", "fused_fp32", "native_fused"),
                ("native_hif8_original_ns", "native_hif8", "original"),
                ("fused_hif8_original_ns", "fused_hif8", "original"),
                ("fused_hif8", "fused_hif8", "native_fused")]
    for name, momentum, ns in variants:
        if ns_backend is not None and ns == "native_fused":
            ns = ns_backend
        p = torch.nn.Parameter(initial.clone())
        config = {"momentum": {"backend": momentum}, "ns": {"backend": ns},
                  "runtime": {"fallback": "error", "submit_mode": submit_mode}}
        with tempfile.TemporaryDirectory(prefix="hif8_stress_") as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(config))
            with patch.dict(os.environ, {"HIF8_MUON_CONFIG": str(path)}):
                optimizer = module.Muon([{"params": [p], "use_muon": True}], lr=.002, ns_steps=ns_steps)
        if ns == "cann_scaled":
            probe = torch.ones((16, 32), dtype=torch.bfloat16, device=p.device)
            optimizer._hif8_runtime.prepare_newton_schulz(probe, probe_call=context.call)
        arms.append((name, optimizer, p, []))
    for step in range(1, steps + 1):
        for name, optimizer, parameter, samples in arms:
            parameter.grad = None
            def backward():
                loss = (inputs @ parameter.mT - targets).square().mean()
                loss.backward()
                return loss
            loss = context.call("stress:toy_backward:" + name, backward)
            value = context.call("stress:toy_loss:" + name, lambda: float(loss.item()))
            if not context.call("stress:toy_loss_finite:" + name, lambda: bool(torch.isfinite(loss).item())):
                raise FloatingPointError("toy loss failed at {} step {}".format(name, step))
            context.call("stress:toy_step:" + name, optimizer.step)
            def state_finite():
                good = torch.isfinite(parameter).all() & torch.isfinite(parameter.grad).all()
                state = optimizer.state[parameter]
                if "muon_buffer_q" in state:
                    q, scale = state["muon_buffer_q"], state["muon_buffer_scale"]
                    good = good & torch.isfinite(scale).all() & (scale >= 0).all() & ~((q == 0x80) | (q == 0x6f) | (q == 0xef)).any()
                return bool(good.item())
            if not context.call("stress:toy_parameter_finite:" + name, state_finite):
                raise FloatingPointError("toy parameter failed at {} step {}".format(name, step))
            samples.append(value)
        if step % 50 == 0:
            print("CONSECUTIVE_STEPS", step, "/", steps, flush=True)
    for name, optimizer, _, samples in arms:
        section["toy_training"].append({"backend": name, "steps": steps, "loss": samples,
                                        "all_finite": True, "runtime": optimizer.hif8_runtime_report()})
