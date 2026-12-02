"""NPU momentum PipeUtilization diagnosis; profiler durations are not acceptance timing."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import socket
import traceback


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--physical-card", type=int, required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--shapes", nargs="+", default=["125829120", "62914560"])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--wait-timeout", type=int, default=180)
    a = p.parse_args()
    if a.physical_card < 0 or (socket.gethostname() == "aa" and a.physical_card == 0): p.error("invalid/forbidden physical card")
    if a.repeats < 1: p.error("repeats must be positive")
    os.environ["ASCEND_RT_VISIBLE_DEVICES"], os.environ["ASCEND_DEVICE_ID"] = str(a.physical_card), "0"
    from hif8_muon_dropin.validate import NpuCalls, _momentum_shape
    shapes = [_momentum_shape(s) for s in a.shapes]
    out = Path(a.output).resolve()
    if out.exists(): p.error("use a new output directory")
    out.mkdir(parents=True)
    ctx, monitor_closed = None, False
    report = {"complete": False, "args": vars(a), "scope": "actual fused FP32/HiF8 momentum PipeUtilization; no NS/communication; not latency or loss acceptance",
              "profiler": "Level1, PipeUtilization, data_simplification=False",
              "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    try:
        import torch
        import torch_npu
        from hif8_muon_dropin.runtime import MuonRuntime
        ctx = NpuCalls(a.physical_card, out, a.wait_timeout)
        report["metadata"] = ctx.metadata
        torch.npu.manual_seed(20261105)
        arms = []
        for shape in shapes:
            gradient = torch.randn(shape, dtype=torch.float32, device="npu:0") * .01
            for backend in ("fused_fp32", "fused_hif8"):
                runtime = MuonRuntime({"momentum": {"backend": backend}, "runtime": {"fallback": "error"}})
                state = {}
                for step in (1, 2, 3):
                    ctx.call("pmu:warmup:" + backend, lambda step=step: runtime.prepare_momentum(state, gradient, beta=.95, nesterov=True, step=step))
                snapshot = {key: value.clone() for key, value in state.items() if isinstance(value, torch.Tensor)}
                arms.append((shape, backend, runtime, state, snapshot, gradient))
        with torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
            schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
            experimental_config=torch_npu.profiler._ExperimentalConfig(
                profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization, data_simplification=False),
            record_shapes=False, with_stack=False,
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(out)),
        ) as profiler:
            for shape, backend, runtime, state, snapshot, gradient in arms:
                for repeat in range(a.repeats):
                    for key, value in snapshot.items(): state[key].copy_(value)
                    def run():
                        with torch.autograd.profiler.record_function("MOMENTUM_PMU_" + backend + "_" + "x".join(map(str, shape)) + "_" + str(repeat)):
                            result = runtime.prepare_momentum(state, gradient, beta=.95, nesterov=True, step=4)
                            ctx.stream.synchronize()
                            return result
                    ctx.call("pmu:diagnostic:" + backend, run)
            # All measured device work is synchronized by ctx.call. Freeze
            # occupancy evidence now, before CPU-only trace export/analysis.
            # Jobs that arrive during export are not concurrent with a kernel.
            ctx.close()
            monitor_closed = True
            report["monitor_scope"] = "initialization/warmup/device calls; closed after last synchronized kernel, before CPU export"
            profiler.step()
        report["capture_complete"] = True
        report["runtime_reports"] = [dict(shape=list(shape), **runtime.report()) for shape, _, runtime, _, _, _ in arms]
        report["kernel_tables"] = []
        for path in out.rglob("kernel_details.csv"):
            with path.open(newline="") as stream:
                reader = csv.DictReader(stream)
                rows = [row for row in reader if any("momentum_easyasc" in str(value) for value in row.values())]
                fields = reader.fieldnames
            report["kernel_tables"].append({"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                             "fields": fields, "rows": rows})
        report["complete"] = sum(len(t["rows"]) for t in report["kernel_tables"]) == len(arms) * a.repeats
    except BaseException:
        report["error"] = traceback.format_exc()
        raise
    finally:
        if ctx:
            if not monitor_closed: ctx.close()
            report.update(counts=dict(ctx.counts), monitors=ctx.monitors, interference_detected=ctx.dirty,
                          flush_call_pairs_equal=all(v == ctx.counts.get(k[:-6] + ":call", 0) for k, v in ctx.counts.items() if k.endswith(":flush")))
            if ctx.dirty: report["complete"] = False
        (out / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    if not report["complete"]: raise SystemExit("INVALID_MOMENTUM_PMU_CAPTURE")
    print("MOMENTUM_PMU_CAPTURE_COMPLETE_NOT_LATENCY_ACCEPTANCE", out)


if __name__ == "__main__": main()
