"""NPU-only finite-BF16 lookup proof, same-state stress and raw-kernel timing."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import time
import traceback


def exercise(ctx, module, report, steps, benchmark):
    import torch
    from hif8_muon_dropin.codec import encode
    # Construct all BF16 bit patterns as device integer bits, not CPU floats or
    # a dtype cast that could itself flush subnormals during table preparation.
    # TorchNPU 2.10 left_shift falls back to CPU. Integer multiply/add are NPU
    # operators, including the sign bit, so input construction stays on device.
    bits = torch.arange(32768, dtype=torch.int32, device="npu:0") * 65536
    table_input = bits.view(torch.float32).reshape(1, -1)
    table = torch.empty_like(table_input)
    ctx.call("lut:populate_original_vf", lambda: module.inverse_reference(table_input, table, 32768))
    safe_bits = torch.arange(1024, dtype=torch.int32, device="npu:0") * (4 * 65536)
    safe = safe_bits.view(torch.float32).reshape(1, -1)
    reference = torch.empty_like(safe)
    ctx.call("lut:safe_reference", lambda: module.inverse_reference(safe, reference, 1024))
    modes = []
    for shift in (16, 14):
        actual = torch.empty_like(safe)
        ctx.call("lut:safe_index_units", lambda: module.inverse_lookup(safe, table, actual, 1024, shift))
        metrics = ctx.metrics("lut:safe_metrics", actual, reference)
        report.setdefault("index_unit_checks", []).append({"shift_bits": shift, "metrics": metrics})
        if metrics["finite"] and metrics["equal"]:
            modes.append(shift)
    if len(modes) != 1:
        raise AssertionError("cannot establish exactly one safe gather index unit")
    shift = report["shift_bits"] = modes[0]
    for sign in (0, -2147483648):
        source_bits = bits[:32640] + sign
        source = source_bits.view(torch.float32).reshape(1, -1)
        expected, actual = torch.empty_like(source), torch.empty_like(source)
        ctx.call("lut:finite_reference", lambda: module.inverse_reference(source, expected, 32640))
        ctx.call("lut:finite_lookup", lambda: module.inverse_lookup(source, table, actual, 32640, shift))
        metrics = ctx.metrics("lut:finite_metrics", actual, expected)
        bit_equal = ctx.call("lut:finite_bits", lambda: bool(torch.equal(actual.view(torch.int32), expected.view(torch.int32))))
        report.setdefault("finite_bf16", []).append({"sign_bit": sign, "patterns": 32640, "metrics": metrics, "bit_equal": bit_equal})
        if not metrics["finite"] or not bit_equal:
            raise AssertionError("lookup changed finite BF16 inverse results")
    print("FINITE_BF16_LOOKUP_BIT_EQUAL", 2 * 32640, "shift", shift, flush=True)
    if not steps:
        return
    fields = {"gamma": 2.5, "group_size": 128, "quant_mode": "pertoken", "m": 15.0}
    gradient = torch.randn((512, 128), dtype=torch.float32, device="npu:0") * .01
    momentum = torch.randn_like(gradient) * .01
    q, s = ctx.call("lut:initial_state", lambda: encode(momentum, fields))
    states = [(q.clone(), s.reshape(1, -1).clone()) for _ in range(2)]
    outputs = [torch.empty_like(gradient, dtype=torch.bfloat16) for _ in range(2)]
    for step in range(1, steps + 1):
        if step % 17 == 0:
            gradient.neg_()
        a, b = states
        ctx.call("lut:state_old", lambda: module.momentum_easyasc_producer(a[0], a[1], gradient, a[0], a[1], outputs[0], 512, .95, 15.0))
        ctx.call("lut:state_lookup", lambda: module.momentum_easyasc_lut_producer(b[0], b[1], gradient, table, b[0], b[1], outputs[1], 512, .95, 15.0, shift))
        if step <= 3 or step % 50 == 0 or step == steps:
            metrics = {name: ctx.metrics("lut:state_metrics", right, left)
                       for name, left, right in (("q", a[0], b[0]), ("scale", a[1], b[1]), ("ns_input", outputs[0], outputs[1]))}
            report.setdefault("state_checks", []).append({"step": step, "metrics": metrics})
            if not all(value["finite"] and value["equal"] for value in metrics.values()):
                raise AssertionError("lookup changed the fused producer state/output")
            print("LOOKUP_STATE_EQUAL", step, flush=True)
    if not benchmark:
        return
    shape = (61440, 2048)
    gradient = torch.randn(shape, dtype=torch.float32, device="npu:0") * .01
    momentum = torch.randn_like(gradient) * .01
    q, s = ctx.call("lut:timing_initial_state", lambda: encode(momentum, fields))
    rows = gradient.numel() // 128
    q0, s0 = q.view(rows, 128), s.view(1, rows)
    g = gradient.view(rows, 128)
    output = torch.empty_like(g, dtype=torch.bfloat16)
    arms = []
    for kind in ("fp32", "old_hif8", "lookup_hif8"):
        if kind == "fp32":
            state, snapshot = momentum.view(rows, 128).clone(), momentum.view(rows, 128).clone()
            run = lambda b=state: module.momentum_easyasc_fp32_producer(b, g, b, output, rows, .95)
            restore = lambda b=state, initial=snapshot: b.copy_(initial)
        else:
            state = q0.clone(), s0.clone()
            if kind == "old_hif8":
                run = lambda b=state: module.momentum_easyasc_producer(b[0], b[1], g, b[0], b[1], output, rows, .95, 15.0)
            else:
                run = lambda b=state: module.momentum_easyasc_lut_producer(b[0], b[1], g, table, b[0], b[1], output, rows, .95, 15.0, shift)
            def restore(b=state):
                b[0].copy_(q0)
                b[1].copy_(s0)
        arms.append((kind, run, restore))
    for round_id in range(3):
        for kind, run, restore in (arms if round_id % 2 == 0 else list(reversed(arms))):
            samples, wall_samples = [], []
            begin, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            def measure():
                # Finish the excluded eviction before starting either timer.
                # Otherwise initial host work may hide underneath the flush.
                ctx.stream.synchronize()
                started = time.perf_counter_ns()
                begin.record(ctx.stream)
                run()
                end.record(ctx.stream)
                end.synchronize()
                wall = (time.perf_counter_ns() - started) / 1000.0
                return begin.elapsed_time(end) * 1000.0, wall
            for sample in range(111):
                restore()
                elapsed, wall = ctx.call("lut:timing:" + kind, measure)
                if sample >= 10:
                    samples.append(elapsed)
                    wall_samples.append(wall)
            report.setdefault("timing", []).append({"shape": list(shape), "backend": kind, "round": round_id,
                "samples_us": samples, "mean_us": sum(samples) / len(samples),
                "host_wall_samples_us": wall_samples, "host_wall_mean_us": sum(wall_samples) / len(wall_samples),
                "scope": "raw NPU-event plus synchronized host wall (event recording/wait included); table load included; table initialization/state restore/eviction excluded; no NS/communication"})
            print("LOOKUP_TIMING", kind, round_id, sum(samples) / len(samples), "host_wall", sum(wall_samples) / len(wall_samples), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--physical-card", type=int, required=True)
    p.add_argument("--build", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--wait-timeout", type=int, default=300)
    a = p.parse_args()
    if a.physical_card < 0 or (socket.gethostname() == "aa" and a.physical_card == 0): p.error("invalid/forbidden physical card")
    if a.steps < 0 or (a.benchmark and a.steps < 500): p.error("benchmark requires at least 500 state steps")
    os.environ["ASCEND_RT_VISIBLE_DEVICES"], os.environ["ASCEND_DEVICE_ID"] = str(a.physical_card), "0"
    out = Path(a.output).resolve(); out.mkdir(parents=True, exist_ok=True)
    if (out / "result.json").exists(): p.error("use a new output directory")
    build = json.loads((Path(a.build) / "probe_build.json").read_text())
    source = Path(__file__).with_name("lut_proto.py")
    assert hashlib.sha256(source.read_bytes()).hexdigest() == build["prototype_sha256"], "prototype source changed; rebuild"
    library = Path(build["library"])
    assert hashlib.sha256(library.read_bytes()).hexdigest() == build["library_sha256"]
    report = {"complete": False, "scope": "experimental LUT vs old fused kernel; no training-loss acceptance", "build": build,
              "steps": a.steps, "validator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    ctx = None
    try:
        from hif8_muon_dropin.validate import NpuCalls
        ctx = NpuCalls(a.physical_card, out, a.wait_timeout)
        report["metadata"] = ctx.metadata
        assert ctx.metadata["target"] == build["identity"]["target"]
        spec = importlib.util.spec_from_file_location(library.name.split(".")[0], str(library))
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        exercise(ctx, module, report, a.steps, a.benchmark)
        report["complete"] = True
    except BaseException:
        report["error"] = traceback.format_exc()
        raise
    finally:
        if ctx:
            ctx.close()
            report.update(counts=dict(ctx.counts), monitors=ctx.monitors, interference_detected=ctx.dirty,
                flush_call_pairs_equal=all(v == ctx.counts.get(k[:-6] + ":call", 0) for k, v in ctx.counts.items() if k.endswith(":flush")))
            if ctx.dirty: report["complete"] = False
        (out / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not report["complete"]: raise SystemExit("INVALID_LOOKUP_RUN; no acceptance")
    print("LOOKUP_CURRENT_DEVICE_CHECK_COMPLETE_NOT_TRAINING_ACCEPTANCE", out)


if __name__ == "__main__": main()
