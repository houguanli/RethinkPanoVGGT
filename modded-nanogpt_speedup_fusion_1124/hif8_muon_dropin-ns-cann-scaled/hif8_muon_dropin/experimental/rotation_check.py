"""NPU-only rotated-coordinate Muon reference experiment, not a fused kernel.

Measures synthetic state/update/parameter drift with the same supplied CANN NS.
No training loss, distributed routing or production checkpoint support is claimed.
"""

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import socket
import time
import traceback


def exercise(ctx, report, args):
    import torch
    from hif8_muon_dropin.runtime import MuonRuntime, META_KEY
    from hif8_muon_dropin.codec import decode
    from hif8_muon_dropin.experimental.rotation_reference import (
        RotatedState, make_rotation64, rotate_blocks, rotated_muon_reference_step,
    )
    if torch.npu.matmul.allow_hf32:
        raise RuntimeError("FP32 rotation control requires allow_hf32=False; do not silently change precision")
    torch.npu.manual_seed(20261104)
    ns = MuonRuntime({"ns": {"backend": "cann_scaled"}, "runtime": {"fallback": "error"}})
    probe = torch.ones((16, 32), dtype=torch.bfloat16, device="npu:0")
    ns.prepare_newton_schulz(probe, probe_call=ctx.call)
    rotation = ctx.call("rotation:basis", lambda: make_rotation64("npu:0"))
    identity = torch.eye(64, dtype=torch.float32, device="npu:0")
    product = ctx.call("rotation:orthogonality", lambda: rotation @ rotation.mT)
    report["orthogonality"] = ctx.metrics("rotation:orthogonality_metrics", product, identity)
    if not report["orthogonality"]["equal"]:
        raise AssertionError("the selected FP32 basis is not exactly orthogonal in this matmul check")

    for shape_index, shape in enumerate(args.shapes):
        initial = torch.randn(shape, dtype=torch.float32, device="npu:0") * .01
        gradient = torch.randn_like(initial) * .01
        # One fixed outlier pattern, shared by every arm; still synthetic data.
        amplitude = torch.ones_like(initial)
        amplitude.view(-1)[::257] = args.outlier_factor
        gradient.mul_(amplitude)
        count = args.steps if shape_index == 0 else min(args.steps, 3)
        arms = []
        for name, backend, gamma, compressed in (
            ("fp32", "fused_fp32", 1., False),
            ("power_hif8", "fused_hif8", 2.5, True),
            ("linear_hif8", "native_hif8", 1., True),
            ("rotated_fp32", None, 1., False),
            ("rotated_hif8", None, 1., True),
        ):
            parameter = initial.clone()
            state = {} if backend else RotatedState()
            runtime = (MuonRuntime({"momentum": {"backend": backend, "gamma": gamma, "m": args.m},
                                   "runtime": {"fallback": "error"}}) if backend else None)
            arms.append({"name": name, "parameter": parameter, "state": state,
                         "runtime": runtime, "compressed": compressed})

        def step(arm, index):
            if arm["runtime"] is None:
                return rotated_muon_reference_step(
                    arm["parameter"], gradient, arm["state"], rotation, ns.newton_schulz,
                    m=args.m, compress=arm["compressed"],
                )
            value = arm["runtime"].prepare_momentum(arm["state"], gradient, beta=.95, nesterov=True, step=index)
            update = ns.newton_schulz(value, 5)
            arm["parameter"].mul_(1 - .02 * .1).add_(update, alpha=-.02 * max(shape) ** .5 * .2)
            return update

        for index in range(1, count + 1):
            if index > 1:
                gradient.mul_(.9).add_(torch.randn_like(gradient) * amplitude, alpha=.0043589)
            updates = [ctx.call("rotation:step:" + arm["name"], lambda a=arm: step(a, index)) for arm in arms]
            if index <= 3 or index % 50 == 0 or index == count:
                baseline_momentum = arms[0]["state"]["muon_buffer"]
                for arm, update in zip(arms, updates):
                    if arm["runtime"] is None:
                        state = arm["state"]
                        def decoded_rotation():
                            value = (decode(state.q, state.scale, shape,
                                            {"gamma": 1., "group_size": 128, "quant_mode": "pertoken", "m": args.m})
                                     if arm["compressed"] else state.fp32)
                            return rotate_blocks(value, rotation, inverse=True)
                        momentum = ctx.call("rotation:decode_for_metrics", decoded_rotation)
                    elif arm["compressed"]:
                        state = arm["state"]
                        meta = state[META_KEY]
                        momentum = ctx.call("rotation:decode_for_metrics", lambda: decode(
                            state["muon_buffer_q"], state["muon_buffer_scale"], shape, meta["codec"]))
                    else:
                        momentum = baseline_momentum
                    metrics = {"parameter": ctx.metrics("rotation:metrics", arm["parameter"], arms[0]["parameter"]),
                               "update": ctx.metrics("rotation:metrics", update, updates[0]),
                               "momentum": ctx.metrics("rotation:metrics", momentum, baseline_momentum)}
                    report.setdefault("accuracy", []).append({"shape": list(shape), "step": index,
                        "backend": arm["name"], "metrics": metrics})
                    if not all(item["finite"] for item in metrics.values()):
                        raise AssertionError("nonfinite synthetic reference: " + str(report["accuracy"][-1]))
                print("ROTATION_SYNTHETIC_CHECK", shape, index, flush=True)

        if not args.benchmark:
            continue
        snapshots = []
        for arm in arms:
            state = arm["state"]
            values = state if isinstance(state, dict) else vars(state)
            snapshot = {key: value.clone() if isinstance(value, torch.Tensor) and key != "rotation" else
                        (value if key == "rotation" else deepcopy(value)) for key, value in values.items()}
            snapshots.append((arm, arm["parameter"].clone(), snapshot))
        for round_id in range(3):
            for arm, weight, snapshot in (snapshots if round_id % 2 == 0 else list(reversed(snapshots))):
                samples, walls = [], []
                begin, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
                def measure():
                    ctx.stream.synchronize()  # excluded eviction finishes before host timer too
                    start = time.perf_counter_ns()
                    begin.record(ctx.stream)
                    step(arm, count + 1)
                    end.record(ctx.stream)
                    end.synchronize()
                    return begin.elapsed_time(end) * 1000., (time.perf_counter_ns() - start) / 1000.
                for sample in range(111):
                    arm["parameter"].copy_(weight)
                    values = arm["state"] if isinstance(arm["state"], dict) else vars(arm["state"])
                    for key, value in snapshot.items():
                        if isinstance(value, torch.Tensor) and key != "rotation":
                            values[key].copy_(value)
                    elapsed, wall = ctx.call("rotation:timing:" + arm["name"], measure)
                    if sample >= 10:
                        samples.append(elapsed); walls.append(wall)
                report.setdefault("timing", []).append({"shape": list(shape), "backend": arm["name"], "round": round_id,
                    "samples_us": samples, "mean_us": sum(samples) / len(samples),
                    "host_wall_samples_us": walls, "host_wall_mean_us": sum(walls) / len(walls),
                    "scope": "unfused rotated reference vs existing producers, same actual CANN NS; both rotations/casts/codec/master update included; no communication/training loss"})
                print("ROTATION_REFERENCE_TIMING", shape, arm["name"], round_id, sum(samples) / len(samples), flush=True)


def main():
    from hif8_muon_dropin.ns_check import _shape
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--physical-card", type=int, required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--shapes", type=_shape, nargs="+", default=[(128, 512), (512, 128), (4096, 2048)])
    p.add_argument("--m", type=float, default=15.)
    p.add_argument("--outlier-factor", type=float, default=32.)
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--wait-timeout", type=int, default=300)
    a = p.parse_args()
    if a.physical_card < 0 or (socket.gethostname() == "aa" and a.physical_card == 0): p.error("invalid/forbidden physical card")
    if a.steps < 3 or any(len(s) != 2 or s[-1] % 64 or (s[0] * s[1]) % 128 for s in a.shapes):
        p.error("requires >=3 steps and whole 2D matrices, columns divisible by64, numel divisible by128")
    os.environ["ASCEND_RT_VISIBLE_DEVICES"], os.environ["ASCEND_DEVICE_ID"] = str(a.physical_card), "0"
    out = Path(a.output).resolve(); out.mkdir(parents=True, exist_ok=True)
    if (out / "result.json").exists(): p.error("use a new output directory")
    report = {"complete": False, "args": vars(a), "scope": "synthetic NPU reference only; not training loss or fused performance acceptance",
              "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in
                                (Path(__file__), Path(__file__).with_name("rotation_reference.py"))}}
    ctx = None
    try:
        from hif8_muon_dropin.ns_check import _preload_vendor_binding
        report["vendor_preflight"] = _preload_vendor_binding()
        from hif8_muon_dropin.validate import NpuCalls
        ctx = NpuCalls(a.physical_card, out, a.wait_timeout)
        report["metadata"] = ctx.metadata
        exercise(ctx, report, a)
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
    if not report["complete"]: raise SystemExit("INVALID_ROTATION_RUN")
    print("ROTATION_REFERENCE_CHECK_COMPLETE_NOT_TRAINING_ACCEPTANCE", out)


if __name__ == "__main__": main()
