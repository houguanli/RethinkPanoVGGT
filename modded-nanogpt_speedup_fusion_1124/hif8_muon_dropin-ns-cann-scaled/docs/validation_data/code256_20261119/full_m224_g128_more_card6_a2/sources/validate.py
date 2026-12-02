"""Standalone target-NPU backend smoke; no Pangu or model data needed."""

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import threading
import time


def _smi_env():
    # Inventory is a driver tool. Do not interpose a process-local CANN stack
    # on npu-smi or remap its physical device indices.
    env = os.environ.copy()
    roots = [env.get("ASCEND_HOME_PATH"), env.get("ASCEND_TOOLKIT_HOME"),
             "/usr/local/Ascend/cann", "/usr/local/Ascend/ascend-toolkit"]
    env["LD_LIBRARY_PATH"] = os.pathsep.join(part for part in env.get("LD_LIBRARY_PATH", "").split(os.pathsep)
        if part and not any(root and part.startswith(root) for root in roots))
    env.pop("ASCEND_RT_VISIBLE_DEVICES", None)
    env.pop("ASCEND_DEVICE_ID", None)
    return env


def _momentum_shape(value):
    """Momentum may be a flat shard; NS retains its separate matrix parser."""
    try:
        shape = tuple(int(part) for part in value.split(","))
        if not shape or any(size <= 0 for size in shape):
            raise ValueError()
        return shape
    except ValueError as error:
        raise argparse.ArgumentTypeError("momentum shape needs positive comma-separated dimensions") from error


def _processes(card):
    result = subprocess.run(["npu-smi", "info", "-t", "proc-mem", "-i", str(card)],
                            capture_output=True, text=True, timeout=15, env=_smi_env())
    ids = [int(value) for value in re.findall(r"Process id:\s*(\d+)", result.stdout)]
    reported = re.search(r"NPU ID\s*:\s*(\d+)", result.stdout)
    valid = result.returncode == 0 and reported is not None and int(reported.group(1)) == card
    if not ids and "No process in device" not in result.stdout:
        valid = False
    return {"time": time.time(), "physical_card": card, "valid": valid, "pids": ids,
            "other_pids": [pid for pid in ids if pid != os.getpid()], "raw": result.stdout}


class NpuCalls:
    def __init__(self, card, output, timeout, *, require_profile=True):
        import torch
        import torch_npu
        self.torch = torch
        self.card = card
        self.output = output
        self.counts = Counter()
        self.monitors = []
        self.stop = threading.Event()
        self.dirty = False
        started = time.monotonic()
        while True:
            report = _processes(card)
            if report["valid"] and not report["other_pids"]:
                break
            if time.monotonic() - started > timeout:
                raise TimeoutError("no idle window on the selected card; other jobs were not stopped")
            print("WAIT_IDLE", card, report["other_pids"], flush=True)
            time.sleep(2)
        before = subprocess.check_output(["npu-smi", "info"], text=True, env=_smi_env(), timeout=20)
        torch.npu.set_device(0)
        self.stream = torch.npu.current_stream()
        self.evict = torch.zeros(256 * 1024 * 1024 // 4, dtype=torch.float32, device="npu:0")
        self.extra_streams = []
        self.stream.synchronize()
        snapshot = subprocess.check_output(["npu-smi", "info"], text=True, env=_smi_env(), timeout=20)
        mapped = []
        for line in snapshot.splitlines():
            cells = [item.strip() for item in line.split("|")]
            if len(cells) >= 5 and cells[1].isdigit() and cells[2] == str(os.getpid()):
                mapped.append(int(cells[1]))
        # Preserve the actual inventory even when verification fails before
        # metadata is returned. This does not weaken the physical-card gate.
        (output / "device_mapping.json").write_text(json.dumps({
            "requested_physical_card": card, "logical_card": 0, "pid": os.getpid(),
            "visible_devices": os.getenv("ASCEND_RT_VISIBLE_DEVICES"),
            "mapped_physical_cards": sorted(set(mapped)), "npu_smi_snapshot": snapshot,
        }, indent=2) + "\n")
        if set(mapped) != {card}:
            raise RuntimeError("cannot verify logical NPU0 physical mapping: expected {}, observed {}; see device_mapping.json".format(card, sorted(set(mapped))))
        properties = torch.npu.get_device_properties(0)
        from .hardware import runtime_device
        try:
            hardware = runtime_device(0)
        except ValueError:
            if require_profile:
                raise
            # A vendor-only NS check does not select an EasyASC build profile.
            hardware = {"name": torch.npu.get_device_name(0), "target": "unclassified"}
        self.metadata = {"physical_card": card, "logical_card": 0, "properties": str(properties),
                         "runtime_total_memory": properties.total_memory, "npu_smi_before": before,
                         "npu_smi_after_context": snapshot, "pid": os.getpid(), "torch": torch.__version__,
                         "torch_npu": torch_npu.__version__, "eviction_bytes": self.evict.numel() * 4,
                         "stream": self.stream.npu_stream,
                         "allow_hf32": bool(torch.npu.matmul.allow_hf32),
                         "cube_math_type": str(getattr(torch_npu.npu.matmul, "cube_math_type", None)),
                         "target": hardware["target"], "qualification": "current device/stack only",
                         "precision_scope": "NPU backend smoke, not full Pangu/FSDP training or loss acceptance"}
        self.thread = threading.Thread(target=self._monitor, daemon=True)
        self.thread.start()

    def _monitor(self):
        while not self.stop.is_set():
            try:
                report = _processes(self.card)
                self.monitors.append(report)
                if not report["valid"] or report["other_pids"]:
                    self.dirty = True
            except (OSError, subprocess.TimeoutExpired):
                self.dirty = True
            self.stop.wait(.05)

    def call(self, name, function, timed=False):
        torch = self.torch
        if self.dirty:
            raise RuntimeError("NPU interference detected; discard this run and rerun in a new output directory")
        with torch.npu.stream(self.stream):
            self.evict.add_(1.0)
            self.counts[name + ":flush"] += 1
            for stream, buffer in self.extra_streams:
                with torch.npu.stream(stream):
                    buffer.add_(1.0)
                self.stream.wait_stream(stream)
                self.counts[name + ":aux_flush"] += 1
            if timed:
                begin, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
                begin.record(self.stream)
            self.counts[name + ":call"] += 1
            result = function()
            if timed:
                end.record(self.stream)
                end.synchronize()
                return result, begin.elapsed_time(end) * 1000
            self.stream.synchronize()
            return result

    def register_stream(self, stream):
        """Flush every participating stream before the common timed boundary."""
        if stream == self.stream or any(stream == other for other, _ in self.extra_streams):
            return
        with self.torch.npu.stream(stream):
            buffer = self.torch.zeros_like(self.evict)
        stream.synchronize()
        self.extra_streams.append((stream, buffer))
        self.metadata["extra_eviction_streams"] = [other.npu_stream for other, _ in self.extra_streams]

    def metrics(self, name, actual, expected):
        torch = self.torch
        def calculate():
            a, b = actual.float(), expected.float()
            delta = a - b
            return {"finite": bool((torch.isfinite(a).all() & torch.isfinite(b).all()).item()),
                    "relative_l2": float((delta.norm() / (b.norm() + 1e-30)).item()),
                    "max_abs": float(delta.abs().max().item()), "equal": bool((actual == expected).all().item())}
        return self.call(name, calculate)

    def close(self):
        self.stop.set()
        self.thread.join(timeout=20)
        report = _processes(self.card)
        self.monitors.append(report)
        if not report["valid"] or report["other_pids"]:
            self.dirty = True


def validate(args, context, report):
    import torch
    if args.only_momentum:
        from .benchmark import momentum_benchmark
        report["scope"] = "two custom producer kernels and runtime wrappers; no NS, distributed collectives or training loss"
        momentum_benchmark(context, report, shapes=args.momentum_shapes,
                           synchronized_wall=args.synchronized_wall, shared_layout_inputs=args.shared_layout_inputs)
        report["complete"] = True
        return
    from .runtime import MuonRuntime
    from .ns import reference_newton_schulz
    device = "npu:0"
    torch.npu.manual_seed(20261030)
    for shape in [(32, 128), (128, 512)]:
        gradient = torch.randn(shape, dtype=torch.float32, device=device) * .01
        original = MuonRuntime({})
        fp32 = MuonRuntime({"momentum": {"backend": "fused_fp32"}, "runtime": {"fallback": "error"}})
        native = MuonRuntime({"momentum": {"backend": "native_hif8"}})
        fused = MuonRuntime({"momentum": {"backend": "fused_hif8"}, "runtime": {"fallback": "error"}})
        states = [{}, {}, {}, {}]
        for step in (1, 2, 3):
            outputs = []
            for name, runtime, state in zip(("original", "fp32_fused", "hif8_native", "hif8_fused"),
                                             (original, fp32, native, fused), states):
                outputs.append(context.call("momentum:" + name,
                    lambda r=runtime, s=state: r.prepare_momentum(s, gradient, beta=.95, nesterov=True, step=step)))
            fp_metrics = context.metrics("metrics:fp32", outputs[1], outputs[0])
            hi_metrics = context.metrics("metrics:hif8", outputs[3], outputs[2])
            report["accuracy"].append({"kind": "producer", "shape": list(shape), "step": step,
                                       "fp32_fused_vs_original": fp_metrics, "hif8_fused_vs_native": hi_metrics})
            if not fp_metrics["equal"] or not hi_metrics["finite"] or hi_metrics["relative_l2"] > args.implementation_limit:
                raise AssertionError("producer implementation mismatch: " + str(report["accuracy"][-1]))
        report["runtime_reports"].extend(r.report() for r in (original, fp32, native, fused))
    # Native fallback coverage: BF16, tails, no Nesterov, different gamma,
    # group=None, and pertensor. The state shape/dtype contract is also checked.
    cases = [((33, 129), torch.float32, True, {"gamma": 1.0, "group_size": 32}),
             ((32, 128), torch.bfloat16, True, {}),
             ((32, 128), torch.float32, False, {}),
             ((32, 128), torch.float32, True, {"group_size": None}),
             ((32, 128), torch.float32, True, {"quant_mode": "pertensor"})]
    for shape, dtype, nesterov, fields in cases:
        gradient = torch.randn(shape, dtype=dtype, device=device) * .01
        native = MuonRuntime({"momentum": dict(fields, backend="native_hif8")})
        candidate = MuonRuntime({"momentum": dict(fields, backend="fused_hif8")})
        states = [{}, {}]
        for step in (1, 2):
            a = context.call("fallback:native", lambda: native.prepare_momentum(states[0], gradient, beta=.95, nesterov=nesterov, step=step))
            b = context.call("fallback:candidate", lambda: candidate.prepare_momentum(states[1], gradient, beta=.95, nesterov=nesterov, step=step))
            metrics = context.metrics("metrics:fallback", b, a)
            report["accuracy"].append({"kind": "native_fallback", "shape": list(shape), "dtype": str(dtype),
                                       "nesterov": nesterov, "fields": fields, "step": step, "metrics": metrics})
            if not metrics["equal"]:
                raise AssertionError("fallback changed native arithmetic")
        report["runtime_reports"].append(candidate.report())
    for shape in [(128, 512), (512, 128), (1, 128, 512), (2, 128, 512), (2, 512, 128)]:
        ns_input = torch.randn(shape, dtype=torch.bfloat16, device=device)
        runtime = MuonRuntime({"ns": {"backend": "native_fused"}, "runtime": {"fallback": "error"}})
        reference = context.call("ns:original", lambda: reference_newton_schulz(ns_input, 5))
        actual = context.call("ns:fused", lambda: runtime.newton_schulz(ns_input, 5))
        metrics = context.metrics("metrics:ns", actual, reference)
        report["accuracy"].append({"kind": "ns", "shape": list(shape), "metrics": metrics,
                                   "meaning": "matrix-output difference; not training loss"})
        if not metrics["finite"] or metrics["relative_l2"] > args.ns_limit:
            raise AssertionError("NS fused/reference difference exceeds the requested smoke limit")
        report["runtime_reports"].append(runtime.report())
    from .integration_smoke import optimizer_smoke
    optimizer_smoke(context, report)
    from .diagnostic_probe import check_diagnostics
    check_diagnostics(context, report)
    if args.steps:
        from .stress import long_run
        long_run(context, report, args.steps)
    if args.benchmark_optimizer:
        from .benchmark import optimizer_benchmark
        optimizer_benchmark(context, report)
    if args.benchmark:
        # A standalone producer comparison only. This does not time full Muon,
        # Pangu collectives, forward/backward or the entire training iteration.
        for shape in [(128, 512), (4096, 2048), (61440, 2048)]:
            gradient = torch.randn(shape, dtype=torch.float32, device=device) * .01
            arms = []
            for backend in ("original", "fused_fp32", "native_hif8", "fused_hif8"):
                runtime, state = MuonRuntime({"momentum": {"backend": backend}}), {}
                context.call("benchmark:init:" + backend, lambda: runtime.prepare_momentum(
                    state, gradient, beta=.95, nesterov=True, step=1))
                snapshot = {key: value.clone() if isinstance(value, torch.Tensor) else deepcopy(value)
                            for key, value in state.items()}
                arms.append((backend, runtime, state, snapshot))
            for round_id in range(3):
                for backend, runtime, state, snapshot in (arms if round_id % 2 == 0 else list(reversed(arms))):
                    samples = []
                    for index in range(10 + 101):
                        for key, value in snapshot.items():
                            if isinstance(value, torch.Tensor):
                                state[key].copy_(value)  # Restore before eviction.
                        _, elapsed = context.call("benchmark:" + backend, lambda: runtime.prepare_momentum(
                            state, gradient, beta=.95, nesterov=True, step=2), timed=True)
                        if index >= 10:
                            samples.append(elapsed)
                    report["timing"].append({"scope": "momentum producer including HiF8 re-encoding",
                                             "shape": list(shape), "backend": backend, "round": round_id,
                                             "samples_us": samples, "mean_us": sum(samples) / len(samples)})
    report["complete"] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical-card", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--benchmark-optimizer", action="store_true")
    parser.add_argument("--only-momentum", action="store_true", help="only compare the two custom producers, excluding NS/communication/stress")
    parser.add_argument("--momentum-shapes", nargs="+", default=["61440,2048"], help="comma-separated shapes for only-momentum")
    parser.add_argument("--synchronized-wall", action="store_true", help="finish eviction before both host and NPU-event timing")
    parser.add_argument("--shared-layout-inputs", action="store_true", help="reuse one flat input per numel for exact 1D/2D layout controls")
    parser.add_argument("--steps", type=int, default=500, help="consecutive stateful stress steps (default 500; 0 skips)")
    parser.add_argument("--wait-timeout", type=int, default=600)
    parser.add_argument("--implementation-limit", type=float, default=.005)
    parser.add_argument("--ns-limit", type=float, default=.05)
    args = parser.parse_args()
    if args.only_momentum:
        args.momentum_shapes = [_momentum_shape(value) for value in args.momentum_shapes]
        args.steps = 0
    if args.steps < 0:
        parser.error("steps must be >= 0")
    if args.physical_card < 0 or (socket.gethostname() == "aa" and args.physical_card == 0):
        parser.error("invalid/forbidden physical card; physical 0 must never be used on the 238 validation host")
    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "result.json"
    if destination.exists():
        parser.error("use a new output directory; never overwrite an earlier run")
    visible = os.getenv("ASCEND_RT_VISIBLE_DEVICES")
    if visible and visible != str(args.physical_card):
        parser.error("run this single-card probe with ASCEND_RT_VISIBLE_DEVICES set only to the selected physical card")
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(args.physical_card)
    os.environ["ASCEND_DEVICE_ID"] = "0"
    # Device visibility is set before importing torch or torch_npu.
    report = {"complete": False, "accuracy": [], "timing": [], "runtime_reports": [],
              "limits": {"implementation_relative_l2": args.implementation_limit, "ns_relative_l2": args.ns_limit}}
    root = Path(__file__).resolve().parent
    report["runtime_source_sha256"] = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                                       for path in sorted(root.rglob("*.py")) if "__pycache__" not in path.parts}
    context = None
    try:
        context = NpuCalls(args.physical_card, output, args.wait_timeout)
        report["metadata"] = context.metadata
        from .build import identity
        report["build_identity"] = identity(target=context.metadata["target"])
        validate(args, context, report)
    except BaseException as error:
        import traceback
        report["error"] = traceback.format_exc()
        raise
    finally:
        if context is not None:
            context.close()
            report["counts"] = dict(context.counts)
            report["monitors"] = context.monitors
            report["interference_detected"] = context.dirty
            report["flush_call_pairs_equal"] = all(value == context.counts.get(key[:-6] + ":call", 0)
                                                      for key, value in context.counts.items() if key.endswith(":flush"))
            if context.dirty:
                report["complete"] = False
        destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not report["complete"]:
        raise SystemExit("NPU run invalid; see result.json and repeat in a new output directory")
    if report.get("precision_gate_failures"):
        print("CHECKS_COMPLETED; PRECISION_GATE_FAILED; NOT_ACCEPTED", destination)
        raise SystemExit(2)
    print("NPU_BACKEND_SMOKE_PASSED", destination)


if __name__ == "__main__":
    main()
