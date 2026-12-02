"""NPU-only expert batching of the delivered Muon with the unchanged CANN NS.

Whole-batch FP32 is the latency reference. Expert microbatches are local-only
controls, not a distributed integration, a checkpoint migration, or loss evidence.
One shared FP32 synthetic gradient is clipped over the whole expert group before
every arm's optimizer step. Per-expert NS norms remain independent.
"""

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import socket
import tempfile
import time
import traceback
from unittest.mock import patch


def exercise(ctx, report, args):
    import torch
    from hif8_muon_dropin.integration_smoke import optimizer_module

    torch.npu.manual_seed(20261105)
    module = optimizer_module()
    producer = torch.npu.Stream(device="npu:0")
    # One reusable side stream keeps eviction identical across every arm.
    ctx.register_stream(producer)
    report["scope"] = (
        "actual local Muon.step after synthetic group-wide clip(max_norm=1); "
        "FP32 gradients/master, unchanged BF16 CANN NS, no HCCL/backward or training loss")
    report["precision_failures"] = []

    cases = [] if args.skip_small else [(args.small_shape, args.state_steps, False)]
    if not args.only_small:
        cases.extend((shape, 3, args.benchmark) for shape in args.shapes)
    for shape, steps, benchmark in cases:
        experts = shape[0]
        if any(experts % k for k in args.microbatches):
            raise ValueError("expert count must be divisible by each requested microbatch size")
        initial = torch.randn(shape, dtype=torch.float32, device="npu:0") * .01
        gradient = torch.randn_like(initial) * .01
        gradient.view(-1)[::257].mul_(32.)

        def clip_input():
            before = gradient.norm()
            coefficient = (1. / (before + 1e-6)).clamp(max=1.)
            gradient.mul_(coefficient)
            return {"max_norm": 1., "norm_before": float(before.item()),
                    "coefficient": float(coefficient.item()), "norm_after": float(gradient.norm().item()),
                    "scope": "one synthetic complete expert group, shared by all arms; not actual whole-model norm"}
        clipped = ctx.call("moe:clip_prepare", clip_input)
        section = {"shape": list(shape), "numel": gradient.numel(), "steps": steps,
                   "clip": clipped, "checks": [], "timing": [], "runtime_reports": []}
        report.setdefault("cases", []).append(section)
        arms = []
        specifications = [("fused_fp32", experts, "serial"), ("fused_hif8", experts, "serial")]
        for k in args.microbatches:
            specifications.extend((backend, k, strategy) for backend, strategy in (
                ("fused_fp32", "serial"), ("fused_fp32", "ns_ready"),
                ("fused_hif8", "serial"), ("fused_hif8", "early"), ("fused_hif8", "ns_ready")))
        for backend, k, strategy in specifications:
            weight = initial.clone()
            params = [torch.nn.Parameter(weight[start:start + k]) for start in range(0, experts, k)]
            for parameter, start in zip(params, range(0, experts, k)):
                parameter.grad = gradient[start:start + k]
            config = {"momentum": {"backend": backend, "gamma": 2.5, "m": 15., "group_size": 128},
                      "ns": {"backend": "cann_scaled"},
                      "runtime": {"fallback": "error", "submit_mode": "native_queue"},
                      "communication": {"overlap_momentum": strategy != "serial",
                          "momentum_prefetch": "early" if strategy == "serial" else strategy}}
            with tempfile.TemporaryDirectory(prefix="muon_moe_check_") as directory:
                path = Path(directory) / "config.json"
                path.write_text(json.dumps(config))
                with patch.dict(os.environ, {"HIF8_MUON_CONFIG": str(path)}):
                    optimizer = module.Muon([{"params": params, "use_muon": True}])
            runtime = optimizer._hif8_runtime
            runtime._momentum_stream = producer
            runtime.prepare_newton_schulz(torch.ones((16, 32), dtype=torch.bfloat16, device="npu:0"),
                                         probe_call=ctx.call)
            # Start every arm from exactly zero momentum, without including a
            # first-use native-to-HiF8 transition in the steady-state timing.
            for parameter in params:
                state = optimizer.state[parameter]
                zero = torch.zeros_like(parameter)
                if backend == "fused_hif8":
                    ctx.call("moe:initialize_hif8", lambda s=state, z=zero, g=parameter.grad:
                             runtime._encode_updated(s, z, g))
                else:
                    state["muon_buffer"] = zero
            name = "{}_e{}_{}".format(backend, k, strategy)
            arms.append({"name": name, "backend": backend, "experts_per_batch": k, "strategy": strategy,
                         "optimizer": optimizer, "parameters": params, "weight": weight})

        # Same-batch serial/overlap must remain exactly equal. Full-vs-split
        # CANN batches can select another kernel; preserve measured differences.
        full_by_backend = {arm["backend"]: arm for arm in arms[:2]}
        serial_by_batch = {(arm["backend"], arm["experts_per_batch"]): arm
                           for arm in arms if arm["strategy"] == "serial"}
        for step in range(1, steps + 1):
            if step % 17 == 0:
                gradient.neg_()  # magnitude/norm unchanged after the shared clip
            for arm in arms:
                ctx.call("moe:step:" + arm["name"], arm["optimizer"].step)
            if step <= 3 or step % 50 == 0 or step == steps:
                for arm in arms[2:]:
                    full = full_by_backend[arm["backend"]]
                    metrics = ctx.metrics("moe:batch_parameter_metrics", arm["weight"], full["weight"])
                    row = {"step": step, "backend": arm["name"], "vs_full_batch_parameter": metrics,
                           "state_exact_vs_full": True}
                    for index, parameter in enumerate(arm["parameters"]):
                        start = index * arm["experts_per_batch"]
                        reference = full["optimizer"].state[full["parameters"][0]]
                        for key, value in arm["optimizer"].state[parameter].items():
                            if not isinstance(value, torch.Tensor):
                                continue
                            source = reference[key].reshape(experts, -1)[start:start + parameter.size(0)]
                            equal = ctx.call("moe:batch_state_equal", lambda v=value, s=source:
                                             bool(torch.equal(v.reshape(-1), s.reshape(-1))))
                            row["state_exact_vs_full"] &= equal
                    if not row["state_exact_vs_full"]:
                        raise AssertionError("expert partition changed momentum state: " + arm["name"])
                    if arm["strategy"] != "serial":
                        serial = serial_by_batch[(arm["backend"], arm["experts_per_batch"])]
                        same_batch = ctx.metrics("moe:pipeline_parameter_metrics", arm["weight"], serial["weight"])
                        row["vs_same_batch_serial_parameter"] = same_batch
                        if not same_batch["finite"] or not same_batch["equal"]:
                            raise AssertionError("stream scheduling changed same-batch arithmetic: " + str(row))
                    if not metrics["finite"]:
                        raise AssertionError("nonfinite split-expert parameter: " + str(row))
                    if metrics["relative_l2"] > .005:
                        report["precision_failures"].append({"shape": list(shape), "step": step,
                            "backend": arm["name"], "limit": .005, "relative_l2": metrics["relative_l2"]})
                    section["checks"].append(row)
                # Shared states match exactly within each backend; this is a
                # compression-vs-FP32 diagnostic, never called loss accuracy.
                compression = ctx.metrics("moe:compression_parameter_metrics", arms[1]["weight"], arms[0]["weight"])
                section.setdefault("compression_diagnostics", []).append({"step": step, "parameter": compression})
                if not compression["finite"]:
                    raise AssertionError("nonfinite complete-batch control")
                print("MOE_STATE", shape, step, "batch_partition_checks", len(section["checks"]), flush=True)

        snapshots = []
        if benchmark:
            for arm in arms:
                states = [{key: value.clone() if isinstance(value, torch.Tensor) else deepcopy(value)
                           for key, value in arm["optimizer"].state[p].items()} for p in arm["parameters"]]
                state_bytes = sum(value.numel() * value.element_size() for state in states
                                  for value in state.values() if isinstance(value, torch.Tensor))
                snapshots.append((arm, arm["weight"].clone(), states, state_bytes))
            for round_id in range(3):
                order = snapshots if round_id % 2 == 0 else list(reversed(snapshots))
                for arm, saved_weight, states, state_bytes in order:
                    elapsed_samples, wall_samples = [], []
                    begin, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
                    def measure():
                        ctx.stream.synchronize()  # excluded eviction completes before both timers
                        started = time.perf_counter_ns()
                        begin.record(ctx.stream)
                        arm["optimizer"].step()
                        end.record(ctx.stream)
                        end.synchronize()
                        return begin.elapsed_time(end) * 1000., (time.perf_counter_ns() - started) / 1000.
                    for sample in range(111):
                        arm["weight"].copy_(saved_weight)
                        arm["optimizer"].param_groups[0]["step"] = steps
                        for parameter, state in zip(arm["parameters"], states):
                            for key, value in state.items():
                                if isinstance(value, torch.Tensor):
                                    arm["optimizer"].state[parameter][key].copy_(value)
                        elapsed, wall = ctx.call("moe:timing:" + arm["name"], measure)
                        if sample >= 10:
                            elapsed_samples.append(elapsed)
                            wall_samples.append(wall)
                    section["timing"].append({"backend": arm["name"], "round": round_id,
                        "experts_per_batch": arm["experts_per_batch"], "strategy": arm["strategy"],
                        "momentum_state_bytes": state_bytes, "samples_us": elapsed_samples,
                        "mean_us": sum(elapsed_samples) / len(elapsed_samples),
                        "host_wall_samples_us": wall_samples,
                        "host_wall_mean_us": sum(wall_samples) / len(wall_samples),
                        "scope": "complete local Muon.step after common clip; all producer/state tails included; no HCCL/backward"})
                    print("MOE_TIMING", shape, arm["name"], round_id,
                          sum(elapsed_samples) / len(elapsed_samples), flush=True)
        section["runtime_reports"] = [arm["optimizer"].hif8_runtime_report() for arm in arms]
        # Do not keep all variant snapshots for the following shape. The
        # report contains only host metrics, never these diagnostic tensors.
        snapshots.clear()
        full_by_backend.clear()
        serial_by_batch.clear()
        arms.clear()


def main():
    from hif8_muon_dropin.ns_check import _shape
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical-card", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--small-shape", type=_shape, default=(48, 64, 256))
    parser.add_argument("--shapes", type=_shape, nargs="+", default=[(48, 512, 2560), (48, 2560, 1024)])
    parser.add_argument("--microbatches", type=int, nargs="+", default=[8])
    parser.add_argument("--state-steps", type=int, default=500)
    parser.add_argument("--benchmark", action="store_true")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--only-small", action="store_true", help="separate 500-step synthetic state screen")
    stage.add_argument("--skip-small", action="store_true", help="real-size local checks/timing only; no 500-step claim")
    parser.add_argument("--wait-timeout", type=int, default=120)
    args = parser.parse_args()
    if args.physical_card < 0 or (socket.gethostname() == "aa" and args.physical_card == 0):
        parser.error("invalid/forbidden physical card")
    if args.state_steps < 500 or len(set(args.microbatches)) != len(args.microbatches):
        parser.error("require at least 500 small state steps and distinct microbatch sizes")
    if any(len(shape) != 3 or any(k <= 0 or k >= shape[0] or shape[0] % k for k in args.microbatches)
           or (shape[-2] * shape[-1]) % 128 for shape in [args.small_shape, *args.shapes]):
        parser.error("use 3D expert groups, 128-aligned individual matrices, and proper divisors for microbatches")
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(args.physical_card)
    os.environ["ASCEND_DEVICE_ID"] = "0"
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "result.json").exists():
        parser.error("use a new output directory")
    package = Path(__file__).resolve().parents[1]
    source_paths = [Path(__file__), package / "pipeline.py", package / "runtime.py", package / "pangu_ns.py",
                    package / "replacement/moun_companding_complete.py", package / "scaled_matmul.py",
                    package / "validate.py"]
    report = {"complete": False, "args": vars(args),
              "source_sha256": {str(p.relative_to(package)): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in source_paths}}
    ctx = None
    try:
        from hif8_muon_dropin.ns_check import _preload_vendor_binding
        report["vendor_preflight"] = _preload_vendor_binding()
        from hif8_muon_dropin.validate import NpuCalls
        ctx = NpuCalls(args.physical_card, out, args.wait_timeout)
        report["metadata"] = ctx.metadata
        exercise(ctx, report, args)
        report["complete"] = True
    except BaseException:
        report["error"] = traceback.format_exc()
        raise
    finally:
        if ctx:
            ctx.close()
            report.update(counts=dict(ctx.counts), monitors=ctx.monitors, interference_detected=ctx.dirty,
                flush_call_pairs_equal=all(value == ctx.counts.get(key[:-6] + ":call", 0)
                    for key, value in ctx.counts.items() if key.endswith(":flush")))
            if ctx.dirty:
                report["complete"] = False
        from hif8_muon_dropin.ns_check import _json_safe
        (out / "result.json").write_text(json.dumps(_json_safe(report), indent=2, allow_nan=False) + "\n")
    if not report["complete"]:
        raise SystemExit("INVALID_MOE_PIPELINE_RUN")
    if report["precision_failures"]:
        raise SystemExit("MOE_CHECKS_COMPLETED_PRECISION_SCREEN_FAILED")
    print("MOE_CHECKS_COMPLETE_NOT_TRAINING_ACCEPTANCE", out)


if __name__ == "__main__":
    main()
