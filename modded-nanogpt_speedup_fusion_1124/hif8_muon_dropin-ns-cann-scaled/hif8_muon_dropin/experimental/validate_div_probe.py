"""NPU-only 0ULP/1ULP controls: finite edge cases, 500 Muon steps, raw large timing.

Both selectors keep FTZ disabled. This is a research candidate; failed precision
gates are recorded, not weakened. No production config selects this module.
"""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import time
import traceback


def exercise(ctx, module, report, args):
    import torch
    from hif8_muon_dropin import codec
    from hif8_muon_dropin.runtime import MuonRuntime, META_KEY, QUANT_KEYS
    fields = {"gamma": 2.5, "group_size": 128, "quant_mode": "pertoken", "m": 15.}
    torch.npu.manual_seed(20261105)
    operations = {"0ulp": module.momentum_easyasc_producer, "1ulp": module.momentum_easyasc_1ulp_producer}
    for amplitude in (0., 1e-16, 1e-8, .01, 1., 1e5):
        gradient = torch.randn((257, 128), dtype=torch.float32, device="npu:0") * amplitude
        initial = torch.randn_like(gradient) * amplitude
        q, scale = ctx.call("div:edge_encode", lambda: codec.encode(initial, fields))
        states = [(q.clone(), scale.view(1, -1).clone()) for _ in range(2)]
        outputs = [torch.empty_like(gradient, dtype=torch.bfloat16) for _ in range(2)]
        for step in range(1, 4):
            for (name, operation), state, out in zip(operations.items(), states, outputs):
                ctx.call("div:edge:" + name, lambda op=operation, s=state, o=out: op(s[0], s[1], gradient, s[0], s[1], o, 257, .95, 15.))
            metrics = ctx.metrics("div:edge_metrics", outputs[1], outputs[0])
            count = ctx.call("div:edge_q_count", lambda: int((states[0][0] != states[1][0]).sum().item()))
            report.setdefault("edge_cases", []).append({"amplitude": amplitude, "step": step, "ns_input_metrics": metrics, "different_q_bytes": count})
            if not metrics["finite"]: raise AssertionError("1ULP finite edge check failed")
    ns = MuonRuntime({"ns": {"backend": "cann_scaled"}, "runtime": {"fallback": "error"}})
    ns.prepare_newton_schulz(torch.ones((16, 32), dtype=torch.bfloat16, device="npu:0"), probe_call=ctx.call)
    shape = (128, 512)
    gradient = torch.randn(shape, dtype=torch.float32, device="npu:0") * .01
    initial_momentum = torch.randn_like(gradient) * .01
    initial_parameter = torch.randn_like(gradient) * .01
    q, scale = ctx.call("div:state_encode", lambda: codec.encode(initial_momentum, fields))
    native = MuonRuntime({"momentum": {"backend": "native_hif8"}})
    states = {"fp32": {"muon_buffer": initial_momentum.clone()},
              "native": {QUANT_KEYS[0]: q.clone(), QUANT_KEYS[1]: scale.clone(), META_KEY: native._metadata(gradient)},
              **{name: {QUANT_KEYS[0]: q.clone(), QUANT_KEYS[1]: scale.view(1, -1).clone()} for name in operations}}
    parameters = {name: initial_parameter.clone() for name in states}
    outputs = {name: torch.empty_like(gradient, dtype=torch.bfloat16) for name in states}
    def optimizer_step(name, step):
        state = states[name]
        if name == "native":
            outputs[name] = native.prepare_momentum(state, gradient, beta=.95, nesterov=True, step=step)
        elif name == "fp32":
            b = state["muon_buffer"].view(-1, 128)
            module.momentum_easyasc_fp32_producer(b, gradient.view(-1, 128), b, outputs[name].view(-1, 128), gradient.numel() // 128, .95)
        else:
            oldq, olds = (state[key] for key in QUANT_KEYS)
            operations[name](oldq, olds, gradient.view(-1, 128), oldq, olds, outputs[name].view(-1, 128), gradient.numel() // 128, .95, 15.)
        update = ns.newton_schulz(outputs[name], 5)
        parameters[name].mul_(1 - .02 * .1).add_(update, alpha=-.02 * max(shape) ** .5 * .2)
    report["precision_gate"] = {"limit": .005, "candidate_vs_0ulp": True, "candidate_vs_native": True,
                                "scope": "synthetic checks only; not A5 loss/NaN acceptance"}
    for step in range(1, args.steps + 1):
        if step % 17 == 0: gradient.neg_()
        for name in states: ctx.call("div:muon_step:" + name, lambda name=name: optimizer_step(name, step))
        if step <= 5 or step % 50 == 0 or step == args.steps:
            row = {"step": step, "metrics": {}}
            for reference in ("0ulp", "native", "fp32"):
                metrics = {"ns_input": ctx.metrics("div:ns_input_metrics", outputs["1ulp"], outputs[reference]),
                           "parameter": ctx.metrics("div:parameter_metrics", parameters["1ulp"], parameters[reference])}
                row["metrics"]["1ulp_vs_" + reference] = metrics
                if not all(m["finite"] for m in metrics.values()): raise AssertionError("nonfinite state in division probe")
                if reference != "fp32" and any(m["relative_l2"] > .005 for m in metrics.values()):
                    report["precision_gate"]["candidate_vs_" + reference] = False
            row["metrics"]["0ulp_vs_native_parameter"] = ctx.metrics("div:old_native_metrics", parameters["0ulp"], parameters["native"])
            row["different_q_bytes"] = ctx.call("div:q_byte_count", lambda: int((states["0ulp"][QUANT_KEYS[0]] != states["1ulp"][QUANT_KEYS[0]]).sum().item()))
            report.setdefault("state_checks", []).append(row)
            print("DIV_STATE_CHECK", step, row["metrics"]["1ulp_vs_0ulp"]["parameter"]["relative_l2"], row["metrics"]["1ulp_vs_native"]["parameter"]["relative_l2"], flush=True)
    if not args.benchmark: return
    for count in (125829120, 62914560):
        gradient = torch.randn((count // 128, 128), dtype=torch.float32, device="npu:0") * .01
        momentum = torch.randn_like(gradient) * .01
        q0, s0 = ctx.call("div:bench_encode", lambda: codec.encode(momentum, fields))
        s0 = s0.view(1, -1)
        out = torch.empty_like(gradient, dtype=torch.bfloat16)
        arms = []
        b = momentum.clone()
        arms.append(("fp32", lambda: module.momentum_easyasc_fp32_producer(b, gradient, b, out, count // 128, .95), lambda: b.copy_(momentum)))
        for name, operation in operations.items():
            q1, s1 = q0.clone(), s0.clone()
            arms.append((name, lambda op=operation, q=q1, s=s1: op(q, s, gradient, q, s, out, count // 128, .95, 15.),
                         lambda q=q1, s=s1: (q.copy_(q0), s.copy_(s0))))
        for round_id in range(3):
            for name, run, restore in (arms if round_id % 2 == 0 else list(reversed(arms))):
                samples, walls = [], []
                begin, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
                def measure():
                    ctx.stream.synchronize()
                    started = time.perf_counter_ns()
                    begin.record(ctx.stream); run(); end.record(ctx.stream); end.synchronize()
                    return begin.elapsed_time(end) * 1000., (time.perf_counter_ns() - started) / 1000.
                for sample in range(111):
                    restore()
                    elapsed, wall = ctx.call("div:timing:" + name, measure)
                    if sample >= 10: samples.append(elapsed); walls.append(wall)
                report.setdefault("timing", []).append({"numel": count, "backend": name, "round": round_id,
                    "samples_us": samples, "mean_us": sum(samples) / len(samples),
                    "host_wall_samples_us": walls, "host_wall_mean_us": sum(walls) / len(walls),
                    "scope": "same-module raw momentum; synchronized after excluded eviction; no NS/communication"})
                print("DIV_LARGE_TIMING", count, name, round_id, sum(samples) / len(samples), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--physical-card", type=int, required=True)
    p.add_argument("--build", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--wait-timeout", type=int, default=180)
    a = p.parse_args()
    if a.physical_card < 0 or (socket.gethostname() == "aa" and a.physical_card == 0): p.error("invalid/forbidden physical card")
    if a.steps < 500: p.error("division probe requires at least 500 state steps")
    os.environ["ASCEND_RT_VISIBLE_DEVICES"], os.environ["ASCEND_DEVICE_ID"] = str(a.physical_card), "0"
    out = Path(a.output).resolve(); out.mkdir(parents=True, exist_ok=True)
    if (out / "result.json").exists(): p.error("use a new output directory")
    build = json.loads((Path(a.build) / "probe_build.json").read_text())
    package = Path(__file__).resolve().parents[1]
    for relative, expected in build["source_sha256"].items():
        assert hashlib.sha256((package / relative).read_bytes()).hexdigest() == expected, "source changed; rebuild"
    library = Path(build["library"])
    assert hashlib.sha256(library.read_bytes()).hexdigest() == build["library_sha256"]
    report = {"complete": False, "args": vars(a), "build": build, "scope": "experimental division precision/performance; no production or target-A5 acceptance",
              "validator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    ctx = None
    try:
        from hif8_muon_dropin.ns_check import _preload_vendor_binding
        report["vendor_preflight"] = _preload_vendor_binding()
        from hif8_muon_dropin.validate import NpuCalls
        ctx = NpuCalls(a.physical_card, out, a.wait_timeout)
        report["metadata"] = ctx.metadata
        assert ctx.metadata["target"] == build["identity"]["target"]
        spec = importlib.util.spec_from_file_location(library.name.split(".")[0], str(library))
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        exercise(ctx, module, report, a)
        report["complete"] = True
    except BaseException:
        report["error"] = traceback.format_exc(); raise
    finally:
        if ctx:
            ctx.close()
            report.update(counts=dict(ctx.counts), monitors=ctx.monitors, interference_detected=ctx.dirty,
                          flush_call_pairs_equal=all(v == ctx.counts.get(k[:-6] + ":call", 0) for k, v in ctx.counts.items() if k.endswith(":flush")))
            if ctx.dirty: report["complete"] = False
        from hif8_muon_dropin.ns_check import _json_safe
        (out / "result.json").write_text(json.dumps(_json_safe(report), indent=2, allow_nan=False) + "\n")
    if not report["complete"]: raise SystemExit("INVALID_DIV_PROBE")
    print("DIV_PROBE_COMPLETE_NOT_TRAINING_ACCEPTANCE", out)


if __name__ == "__main__": main()
