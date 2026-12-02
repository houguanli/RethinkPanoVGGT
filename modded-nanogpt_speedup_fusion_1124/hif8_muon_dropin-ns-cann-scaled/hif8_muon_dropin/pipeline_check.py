"""NPU checks for the real plain-Muon bucket path, without claiming HCCL coverage."""

from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch


def local_pipeline_check(context, report, *, steps=500, shapes=None, buckets=4, benchmark=False):
    import torch
    from .integration_smoke import optimizer_module
    module = optimizer_module()
    section = report["momentum_pipeline"] = {
        "scope": "delivered plain Muon.step on independent local matrices; real CANN NS; no HCCL/backward",
        "buckets": buckets, "steps": steps, "checks": [], "timing": []}
    for shape in shapes or [(128, 512), (4096, 2048)]:
        initials = [torch.randn(shape, dtype=torch.float32, device="npu:0") * .01 for _ in range(buckets)]
        gradients = [torch.randn_like(value) * .01 for value in initials]
        arms = []
        for backend in ("fused_fp32", "fused_hif8"):
            for strategy in ("serial", "early", "ns_ready"):
                overlap = strategy != "serial"
                params = [torch.nn.Parameter(value.clone()) for value in initials]
                for parameter, gradient in zip(params, gradients):
                    parameter.grad = gradient
                config = {"momentum": {"backend": backend}, "ns": {"backend": "cann_scaled"},
                          "runtime": {"fallback": "error", "submit_mode": "native_queue"},
                          "communication": {"overlap_momentum": overlap,
                                            "momentum_prefetch": "early" if strategy == "serial" else strategy}}
                with tempfile.TemporaryDirectory(prefix="muon_pipeline_") as directory:
                    path = Path(directory) / "config.json"
                    path.write_text(json.dumps(config))
                    with patch.dict(os.environ, {"HIF8_MUON_CONFIG": str(path)}):
                        optimizer = module.Muon([{"params": params, "use_muon": True}])
                if overlap:
                    stream = optimizer._hif8_runtime._momentum_stream = torch.npu.Stream(device=params[0].device)
                    context.register_stream(stream)
                probe = torch.ones((16, 32), dtype=torch.bfloat16, device="npu:0")
                optimizer._hif8_runtime.prepare_newton_schulz(probe, probe_call=context.call)
                name = backend + ("_serial" if strategy == "serial" else "_pipeline" if strategy == "early" else "_ns_ready")
                arms.append((name, optimizer, params))
        # The expensive consecutive-step check is on the first requested shape.
        count = steps if shape == (shapes or [(128, 512)])[0] else 3
        for step in range(1, count + 1):
            if step % 17 == 0:
                for gradient in gradients:
                    gradient.neg_()
            for name, optimizer, params in arms:
                if step <= 2:
                    print("PIPELINE_STEP_BEGIN", shape, step, name, flush=True)
                context.call("momentum_pipeline:step:" + name, optimizer.step)
                if step <= 2:
                    print("PIPELINE_STEP_END", shape, step, name, flush=True)
            if step <= 3 or step % 50 == 0 or step == count:
                for serial, pipeline in ((arms[0], arms[1]), (arms[0], arms[2]), (arms[3], arms[4]), (arms[3], arms[5])):
                    metrics = []
                    for index, (left, right) in enumerate(zip(serial[2], pipeline[2])):
                        fields = {"parameter": context.metrics("momentum_pipeline:metrics", right, left)}
                        for key, value in serial[1].state[left].items():
                            other = pipeline[1].state[right][key]
                            if isinstance(value, torch.Tensor):
                                fields[key] = context.metrics("momentum_pipeline:metrics", other, value)
                            elif other != value:
                                raise AssertionError("pipeline checkpoint metadata changed: " + key)
                        if not all(item["finite"] and item["equal"] for item in fields.values()):
                            raise AssertionError("pipeline changed values: " + str(fields))
                        metrics.append({"bucket": index, "fields": fields})
                    if serial[1].param_groups[0]["step"] != pipeline[1].param_groups[0]["step"]:
                        raise AssertionError("pipeline advanced group step more than once")
                    section["checks"].append({"shape": list(shape), "step": step,
                                              "backend": serial[0], "metrics": metrics})
                if step % 50 == 0:
                    print("MOMENTUM_PIPELINE_CHECKPOINT", shape, step, flush=True)
        print("MOMENTUM_PIPELINE_EQUAL", shape, buckets, count, flush=True)
        snapshots = []
        for name, optimizer, params in arms:
            snapshots.append((name, optimizer, params, [p.detach().clone() for p in params],
                [{key: value.clone() if isinstance(value, torch.Tensor) else deepcopy(value)
                  for key, value in optimizer.state[p].items()} for p in params]))
        if benchmark:
            for round_id in range(3):
                for name, optimizer, params, weights, states in (snapshots if round_id % 2 == 0 else list(reversed(snapshots))):
                    samples = []
                    for sample in range(111):
                        optimizer.param_groups[0]["step"] = count
                        for parameter, weight, state in zip(params, weights, states):
                            parameter.data.copy_(weight)
                            for key, value in state.items():
                                if isinstance(value, torch.Tensor):
                                    optimizer.state[parameter][key].copy_(value)
                        _, elapsed = context.call("momentum_pipeline:timing:" + name, optimizer.step, timed=True)
                        if sample >= 10:
                            samples.append(elapsed)
                    section["timing"].append({"shape": list(shape), "buckets": buckets, "backend": name,
                        "round": round_id, "samples_us": samples, "mean_us": sum(samples) / len(samples)})
                    print("PIPELINE_TIMING_ROUND", shape, round_id, name, sum(samples) / len(samples), flush=True)
            print("MOMENTUM_PIPELINE_TIMED", shape, flush=True)
        section.setdefault("runtime_reports", []).extend(optimizer.hif8_runtime_report() for _, optimizer, _ in arms)
