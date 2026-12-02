"""Capture the delivered local Muon bucket path; no HCCL or latency acceptance."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import tempfile
import traceback
from unittest.mock import patch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--physical-card", type=int, required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--backend", choices=["fused_fp32", "fused_hif8"], default="fused_hif8")
    p.add_argument("--serial", action="store_true")
    p.add_argument("--prefetch", choices=["early", "ns_ready"], default="early")
    p.add_argument("--iterations", type=int, default=3)
    p.add_argument("--wait-timeout", type=int, default=180)
    a = p.parse_args()
    if a.physical_card < 0 or (socket.gethostname() == "aa" and a.physical_card == 0): p.error("invalid/forbidden physical card")
    if a.iterations < 1: p.error("iterations must be positive")
    if a.serial and a.prefetch != "early": p.error("ns_ready prefetch requires the pipeline")
    os.environ["ASCEND_RT_VISIBLE_DEVICES"], os.environ["ASCEND_DEVICE_ID"] = str(a.physical_card), "0"
    out = Path(a.output).resolve()
    if out.exists(): p.error("use a new output directory")
    out.mkdir(parents=True)
    report = {"complete": False, "scope": "local actual Muon.step scheduling trace; no HCCL/backward; not latency acceptance",
              "args": vars(a), "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    ctx = None
    try:
        from hif8_muon_dropin.ns_check import _preload_vendor_binding
        report["vendor_preflight"] = _preload_vendor_binding()
        import torch
        import torch_npu
        from hif8_muon_dropin.validate import NpuCalls
        from hif8_muon_dropin.integration_smoke import optimizer_module
        ctx = NpuCalls(a.physical_card, out, a.wait_timeout)
        report["metadata"] = ctx.metadata
        parameters = [torch.nn.Parameter(torch.randn((4096, 2048), dtype=torch.float32, device="npu:0") * .01) for _ in range(4)]
        for parameter in parameters:
            parameter.grad = torch.randn_like(parameter) * .01
        config = {"momentum": {"backend": a.backend}, "ns": {"backend": "cann_scaled"},
                  "runtime": {"fallback": "error", "submit_mode": "native_queue"},
                  "communication": {"overlap_momentum": not a.serial, "momentum_prefetch": a.prefetch}}
        module = optimizer_module()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"; path.write_text(json.dumps(config))
            with patch.dict(os.environ, {"HIF8_MUON_CONFIG": str(path)}):
                optimizer = module.Muon([{"params": parameters, "use_muon": True}])
        if not a.serial:
            stream = optimizer._hif8_runtime._momentum_stream = torch.npu.Stream(device=0)
            ctx.register_stream(stream)
        probe = torch.ones((16, 32), dtype=torch.bfloat16, device="npu:0")
        optimizer._hif8_runtime.prepare_newton_schulz(probe, probe_call=ctx.call)
        for _ in range(3): ctx.call("trace:warmup", optimizer.step)
        with torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
            schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=a.iterations, repeat=1),
            experimental_config=torch_npu.profiler._ExperimentalConfig(
                profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                aic_metrics=torch_npu.profiler.AiCMetrics.AiCoreNone,
                data_simplification=False,
            ),
            record_shapes=False, with_stack=False,
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(out)),
        ) as profiler:
            for iteration in range(a.iterations):
                def run():
                    with torch.autograd.profiler.record_function("MUON_COMPLETE_STEP_" + str(iteration)):
                        optimizer.step()
                        ctx.stream.synchronize()  # include all q/state writes in this diagnostic range
                ctx.call("trace:diagnostic_not_latency_acceptance", run)
                profiler.step()
        report["runtime_report"] = optimizer.hif8_runtime_report()
        report["capture_complete"] = True
        report["device_traces"] = []
        for trace in out.rglob("trace_view.json"):
            data = json.loads(trace.read_text())
            events = data if isinstance(data, list) else data.get("traceEvents", [])
            # CANN26.2 hardware events have no cat="kernel" field. Resolve the
            # actual hardware process metadata; host API spans are not kernels.
            hardware = {e["pid"] for e in events if e.get("name") == "process_name"
                        and e.get("args", {}).get("name") == "Ascend Hardware"}
            count = sum(e.get("ph") == "X" and
                        (e.get("cat") == "kernel" or
                         (e.get("pid") in hardware and e.get("args", {}).get("Task Type") in
                          {"AI_CORE", "AI_VECTOR_CORE", "MIX_AIC", "MIX_AIV"})) for e in events)
            report["device_traces"].append({"path": str(trace), "kernel_events": count,
                                           "sha256": hashlib.sha256(trace.read_bytes()).hexdigest()})
        report["complete"] = any(trace["kernel_events"] > 0 for trace in report["device_traces"])
    except BaseException:
        report["error"] = traceback.format_exc()
        raise
    finally:
        if ctx:
            ctx.close()
            report.update(counts=dict(ctx.counts), monitors=ctx.monitors, interference_detected=ctx.dirty,
                          flush_call_pairs_equal=all(v == ctx.counts.get(k[:-6] + ":call", 0) for k, v in ctx.counts.items() if k.endswith(":flush")))
            if ctx.dirty: report["complete"] = False
        (out / "scope.json").write_text(json.dumps(report, indent=2) + "\n")
    if not report["complete"]: raise SystemExit("INVALID_LOCAL_TRACE")
    print("LOCAL_TRACE_COMPLETE_NOT_LATENCY_ACCEPTANCE", out)


if __name__ == "__main__": main()
