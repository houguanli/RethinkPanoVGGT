"""NPU-only rounding screen for a streaming first-Gram scheduling identity.

No performance test: the FP32 reference copies/partials are intentionally not a
production implementation. All comparisons use the actual installed CANN NS.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import traceback


def exercise(ctx, report, args):
    import torch
    from hif8_muon_dropin.pangu_ns import zeropower_via_newtonschulz5
    from hif8_muon_dropin.scaled_matmul import get_scaled_add_matmul
    from hif8_muon_dropin.experimental.gram_reference import first_gram_reordered_ns

    if torch.npu.matmul.allow_hf32:
        raise RuntimeError("disable HF32 explicitly in the reference environment")
    torch.npu.manual_seed(20261105)
    scaled = get_scaled_add_matmul(torch.bfloat16, probe_call=ctx.call)
    report["vendor_capability"] = dict(scaled.capability_report)
    report["rounding_screen"] = {"limit": .005, "full_pass": True, "chunked_pass": True,
        "scope": "NS output relative L2 screen only; not cumulative parameters or training loss"}

    for shape in args.shapes:
        # Create one FP32 source on NPU and share each BF16 NS input across arms.
        source = torch.randn(shape, dtype=torch.float32, device="npu:0")
        source.view(-1)[::257].mul_(32.)
        for amplitude in (0., .001, 1., 1000.):
            value = (source * amplitude).bfloat16()
            captures = {}
            for name, chunk in (("baseline", None), ("full", None), ("chunked", args.chunk_columns)):
                stages = {}
                def capture(stage, tensor):
                    stages[stage] = tensor.clone()
                def run():
                    if name == "baseline":
                        return zeropower_via_newtonschulz5(value, 5, scaled, check=capture)
                    return first_gram_reordered_ns(value, 5, scaled, chunk_columns=chunk, check=capture)
                output = ctx.call("gram:" + name, run)
                captures[name] = (output, stages)
            row = {"shape": list(shape), "amplitude": amplitude, "metrics": {}}
            for name in ("full", "chunked"):
                output, stages = captures[name]
                baseline_output, baseline_stages = captures["baseline"]
                measurements = {"output": ctx.metrics("gram:output_metrics", output, baseline_output),
                    "stages": {stage: ctx.metrics("gram:stage_metrics", tensor, baseline_stages[stage])
                               for stage, tensor in stages.items()}}
                row["metrics"][name] = measurements
                all_metrics = [measurements["output"], *measurements["stages"].values()]
                if not all(item["finite"] for item in all_metrics):
                    raise AssertionError("nonfinite reordered-Gram output: " + str(row))
                if not measurements["stages"]["ns.normalized"]["equal"]:
                    raise AssertionError("the normalized X control changed")
                if measurements["output"]["relative_l2"] > .005:
                    report["rounding_screen"][name + "_pass"] = False
            report.setdefault("cases", []).append(row)
            print("GRAM_ROUNDING", shape, amplitude,
                  row["metrics"]["full"]["output"]["relative_l2"],
                  row["metrics"]["chunked"]["output"]["relative_l2"], flush=True)

    # Isolate NS ordering from the codec: all arms consume the exact same
    # Nesterov input produced by one native gamma=2.5 HiF8 momentum state.
    # Gradients are synthetic and do not depend on each arm's parameters.
    from hif8_muon_dropin.runtime import MuonRuntime
    shape = (128, 512)
    gradient = torch.randn(shape, dtype=torch.float32, device="npu:0") * .01
    amplitude = torch.ones_like(gradient)
    amplitude.view(-1)[::257] = 32.
    gradient.mul_(amplitude)
    initial = torch.randn_like(gradient) * .01
    parameters = {name: initial.clone() for name in ("baseline", "full", "chunked")}
    runtime = MuonRuntime({"momentum": {"backend": "native_hif8", "gamma": 2.5,
                                         "group_size": 128, "m": 15.}})
    state = {}
    report["state_screen"] = {"limit": .005, "steps": args.state_steps, "shape": list(shape),
        "full_pass": True, "chunked_pass": True,
        "shared_momentum": "one native HiF8 state; identical BF16 NS input for every arm",
        "scope": "synthetic FP32 master trajectory with gradients independent of parameters; not training loss"}
    for step in range(1, args.state_steps + 1):
        if step > 1:
            gradient.mul_(.9).add_(torch.randn_like(gradient) * amplitude, alpha=.0043589)
        value = ctx.call("gram:shared_native_momentum", lambda: runtime.prepare_momentum(
            state, gradient, beta=.95, nesterov=True, step=step))
        updates = {}
        for name, chunk in (("baseline", None), ("full", None), ("chunked", args.chunk_columns)):
            def optimizer_update():
                update = (zeropower_via_newtonschulz5(value, 5, scaled) if name == "baseline" else
                          first_gram_reordered_ns(value, 5, scaled, chunk_columns=chunk))
                parameters[name].mul_(1 - .02 * .1).add_(update, alpha=-.02 * max(shape) ** .5 * .2)
                return update
            updates[name] = ctx.call("gram:state:" + name, optimizer_update)
        if step <= 5 or step % 50 == 0 or step == args.state_steps:
            row = {"step": step, "metrics": {}}
            for name in ("full", "chunked"):
                metrics = {"update": ctx.metrics("gram:state_update_metrics", updates[name], updates["baseline"]),
                    "parameter": ctx.metrics("gram:state_parameter_metrics", parameters[name], parameters["baseline"])}
                row["metrics"][name] = metrics
                if not all(item["finite"] for item in metrics.values()):
                    raise AssertionError("nonfinite reordered-Gram state: " + str(row))
                if any(item["relative_l2"] > .005 for item in metrics.values()):
                    report["state_screen"][name + "_pass"] = False
            report.setdefault("state_checks", []).append(row)
            print("GRAM_STATE", step, row["metrics"]["full"]["parameter"]["relative_l2"],
                  row["metrics"]["chunked"]["parameter"]["relative_l2"], flush=True)


def main():
    from hif8_muon_dropin.ns_check import _shape
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical-card", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--shapes", type=_shape, nargs="+", default=[(128, 512), (512, 128), (2, 128, 512)])
    parser.add_argument("--chunk-columns", type=int, default=128)
    parser.add_argument("--state-steps", type=int, default=500)
    parser.add_argument("--wait-timeout", type=int, default=90)
    args = parser.parse_args()
    if args.physical_card < 0 or (socket.gethostname() == "aa" and args.physical_card == 0):
        parser.error("invalid/forbidden physical card")
    if args.chunk_columns <= 0:
        parser.error("chunk-columns must be positive")
    if args.state_steps < 500:
        parser.error("state screen requires at least 500 steps")
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(args.physical_card)
    os.environ["ASCEND_DEVICE_ID"] = "0"
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "result.json").exists():
        parser.error("preserve previous evidence; use a new output directory")
    package = Path(__file__).resolve().parents[1]
    report = {"complete": False, "args": vars(args),
        "scope": "NPU first-Gram rounding exploration; no fused kernel, timing, HCCL, companding or A5 training-loss acceptance",
        "source_sha256": {str(path.relative_to(package)): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in (Path(__file__), Path(__file__).with_name("gram_reference.py"),
                                       package / "pangu_ns.py", package / "ns.py", package / "scaled_matmul.py",
                                       package / "validate.py", package / "runtime.py", package / "codec.py")}}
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
        raise SystemExit("INVALID_GRAM_REFERENCE")
    print("GRAM_REFERENCE_COMPLETE_NOT_TRAINING_ACCEPTANCE", out)


if __name__ == "__main__":
    main()
