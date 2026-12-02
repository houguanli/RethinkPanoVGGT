"""Same-card cold-cache non-distributed Muon.step microbenchmark."""

from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import math
import time
from unittest.mock import patch


def momentum_benchmark(context, report, *, shapes, synchronized_wall=False, shared_layout_inputs=False):
    """Match the two custom producers; separate raw kernel from runtime wrapper."""
    import torch
    from .runtime import MuonRuntime
    section = report["momentum_only"] = {"timing": [], "raw_vs_wrapper": [], "runtime_reports": []}
    inputs, layout_references = {}, {}
    def exact_metrics(name, actual, expected):
        # Full-device equality is the gate here; avoid multi-GB FP32/norm
        # temporaries just to rediscover zero error between identical outputs.
        def check():
            return (bool((torch.isfinite(actual).all() & torch.isfinite(expected).all()).item()),
                    bool((actual == expected).all().item()))
        finite, equal = context.call(name, check)
        if finite and equal:
            return {"finite": True, "equal": True, "relative_l2": 0., "max_abs": 0.,
                    "gate": "full-device finite and value equality"}
        return context.metrics(name + ":mismatch_details", actual, expected)
    for shape in shapes:
        count = math.prod(shape)
        if shared_layout_inputs:
            if count not in inputs:
                inputs[count] = torch.randn((count,), dtype=torch.float32, device="npu:0") * .01
            gradient = inputs[count].view(shape)
        else:
            gradient = torch.randn(shape, dtype=torch.float32, device="npu:0") * .01
        section.setdefault("layouts", []).append({"shape": list(shape), "numel": count,
            "tail_mod128": count % 128, "groups128": count // 128,
            "contiguous": gradient.is_contiguous(), "shared_by_numel": shared_layout_inputs,
            "storage_pointer": gradient.data_ptr()})
        arms = []
        for backend in ("fused_fp32", "fused_hif8"):
            runtime, state = MuonRuntime({"momentum": {"backend": backend}, "runtime": {"fallback": "error"}}), {}
            for step in (1, 2):
                context.call("momentum_only:init:" + backend,
                    lambda step=step: runtime.prepare_momentum(state, gradient, beta=.95, nesterov=True, step=step))
            snapshot = {key: value.clone() for key, value in state.items() if isinstance(value, torch.Tensor)}
            output = torch.empty_like(gradient, dtype=torch.bfloat16)
            module = runtime._module(gradient.device)
            g, out = gradient.view(-1, 128), output.view(-1, 128)
            rows = gradient.numel() // 128
            if backend == "fused_fp32":
                b = state["muon_buffer"].view(-1, 128)
                raw = lambda m=module, b=b, g=g, out=out, rows=rows: m.momentum_easyasc_fp32_producer(b, g, b, out, rows, .95)
            else:
                q, s = state["muon_buffer_q"].view(-1, 128), state["muon_buffer_scale"].view(1, -1)
                raw = lambda m=module, q=q, s=s, g=g, out=out, rows=rows: m.momentum_easyasc_producer(q, s, g, q, s, out, rows, .95, 15.0)
            def restore(state=state, snapshot=snapshot):
                for key, value in snapshot.items():
                    state[key].copy_(value)
            wrapped = lambda r=runtime, s=state: r.prepare_momentum(s, gradient, beta=.95, nesterov=True, step=3)
            restore()
            context.call("momentum_only:raw_accuracy:" + backend, raw)
            expected = output.clone()
            restore()
            actual = context.call("momentum_only:wrapper_accuracy:" + backend, wrapped)
            metrics = exact_metrics("momentum_only:metrics", actual, expected)
            if not metrics["finite"] or not metrics["equal"]:
                raise AssertionError("raw kernel and runtime wrapper differ: " + backend)
            section["raw_vs_wrapper"].append({"shape": list(shape), "backend": backend, "metrics": metrics})
            if shared_layout_inputs:
                key = (count, backend)
                if key in layout_references:
                    layout_metrics = exact_metrics("momentum_only:layout_metrics", actual.reshape(-1), layout_references[key])
                    section.setdefault("layout_accuracy", []).append({"shape": list(shape), "backend": backend,
                        "same_input_storage": True, "metrics": layout_metrics})
                    if not layout_metrics["finite"] or not layout_metrics["equal"]:
                        raise AssertionError("reshaping changed producer output: " + backend)
                else:
                    layout_references[key] = actual.reshape(-1).clone()
            arms.extend([(backend + "_raw", raw, restore, runtime), (backend + "_wrapper", wrapped, restore, runtime)])
        for round_id in range(3):
            for name, run, restore, runtime in (arms if round_id % 2 == 0 else list(reversed(arms))):
                samples, wall_samples = [], []
                if synchronized_wall:
                    begin, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
                    def measure():
                        context.stream.synchronize()  # Finish excluded eviction before host work.
                        started = time.perf_counter_ns()
                        begin.record(context.stream)
                        run()
                        end.record(context.stream)
                        end.synchronize()
                        wall = (time.perf_counter_ns() - started) / 1000.
                        return begin.elapsed_time(end) * 1000., wall
                for index in range(111):
                    restore()
                    if synchronized_wall:
                        elapsed, wall = context.call("momentum_only:timing:" + name, measure)
                    else:
                        _, elapsed = context.call("momentum_only:timing:" + name, run, timed=True)
                    if index >= 10:
                        samples.append(elapsed)
                        if synchronized_wall:
                            wall_samples.append(wall)
                section["timing"].append({"shape": list(shape), "backend": name, "round": round_id,
                    "samples_us": samples, "mean_us": sum(samples) / len(samples),
                    "host_wall_samples_us": wall_samples,
                    "host_wall_mean_us": sum(wall_samples) / len(wall_samples) if wall_samples else None,
                    "eviction_completed_before_timer": synchronized_wall,
                    "scope": "custom momentum producer only; raw uses preallocated output; wrapper runs metadata/output allocation; NPU event timing does not itself isolate host wall; optional synchronized host wall includes event recording/wait; no NS/comm"})
                print("MOMENTUM_ONLY_TIMING", shape, round_id, name, sum(samples) / len(samples), flush=True)
        section["runtime_reports"].extend(runtime.report() for _, _, _, runtime in arms[::2])


def optimizer_benchmark(context, report, *, ns_backend="native_fused", shapes=None, ns_steps=5,
                        submit_mode="direct", compare_submission=False):
    import torch
    from .integration_smoke import optimizer_module
    module = optimizer_module()
    variants = [("baseline", "original", "original"), ("ns_fused_only", "original", ns_backend),
                ("fp32_fused", "fused_fp32", ns_backend),
                ("hif8_native", "native_hif8", ns_backend), ("hif8_fused", "fused_hif8", ns_backend)]
    variants = [(name, momentum, ns, submit_mode) for name, momentum, ns in variants]
    if compare_submission:
        variants = [(name, momentum, ns, "direct") for name, momentum, ns, _ in variants]
        variants += [("fp32_fused_queue", "fused_fp32", ns_backend, "native_queue"),
                     ("hif8_fused_queue", "fused_hif8", ns_backend, "native_queue")]
    report.setdefault("runtime_reports", [])
    for shape in shapes or [(128, 512), (4096, 2048)]:
        initial = torch.randn(shape, dtype=torch.float32, device="npu:0") * .01
        gradient = torch.randn_like(initial) * .01
        arms = []
        for name, momentum, ns, mode in variants:
            p = torch.nn.Parameter(initial.clone())
            p.grad = gradient.clone()
            fields = {"momentum": {"backend": momentum}, "ns": {"backend": ns},
                      "runtime": {"fallback": "error", "submit_mode": mode}}
            with tempfile.TemporaryDirectory(prefix="hif8_muon_bench_") as directory:
                path = Path(directory) / "config.json"
                path.write_text(json.dumps(fields))
                with patch.dict(os.environ, {"HIF8_MUON_CONFIG": str(path)}):
                    optimizer = module.Muon([{"params": [p], "use_muon": True}], ns_steps=ns_steps)
            if ns == "cann_scaled":
                probe = torch.ones((16, 32), dtype=torch.bfloat16, device=p.device)
                optimizer._hif8_runtime.prepare_newton_schulz(probe, probe_call=context.call)
            context.call("optimizer_benchmark:init:" + name, optimizer.step)
            if not context.call("optimizer_benchmark:finite:" + name, lambda: bool(torch.isfinite(p).all().item())):
                raise AssertionError("nonfinite optimizer output before timing: " + name)
            snapshot = {key: value.clone() if isinstance(value, torch.Tensor) else deepcopy(value)
                        for key, value in optimizer.state[p].items()}
            state_bytes = sum(value.numel() * value.element_size() for value in snapshot.values() if isinstance(value, torch.Tensor))
            arms.append((name, optimizer, p, snapshot, state_bytes))
        for round_id in range(3):
            for name, optimizer, p, snapshot, state_bytes in (arms if round_id % 2 == 0 else list(reversed(arms))):
                samples = []
                for index in range(10 + 101):
                    p.data.copy_(initial)
                    optimizer.param_groups[0]["step"] = 1
                    for key, value in snapshot.items():
                        if isinstance(value, torch.Tensor):
                            optimizer.state[p][key].copy_(value)
                    _, elapsed = context.call("optimizer_benchmark:" + name, optimizer.step, timed=True)
                    if index >= 10:
                        samples.append(elapsed)
                report["timing"].append({"scope": "delivered Muon.step, one FP32 matrix, no distributed collectives or forward/backward",
                                         "shape": list(shape), "backend": name, "round": round_id,
                                         "ns_backend": optimizer._hif8_runtime.config["ns"]["backend"], "ns_steps": ns_steps,
                                         "submit_mode": optimizer._hif8_runtime.config["runtime"]["submit_mode"],
                                         "state_tensor_bytes": state_bytes, "samples_us": samples,
                                         "mean_us": sum(samples) / len(samples)})
        report["runtime_reports"].extend(optimizer.hif8_runtime_report() for _, optimizer, _, _, _ in arms)
        print("OPTIMIZER_BENCHMARK_SHAPE_COMPLETE", shape, ns_backend, flush=True)
