"""Same-card NS comparison; --contract-shim is interface testing, never vendor acceptance."""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import socket
import sys
import traceback
import types


def _shape(text):
    try:
        shape = tuple(int(value) for value in text.split(","))
        if len(shape) < 2 or any(value <= 0 for value in shape):
            raise ValueError()
        return shape
    except ValueError as error:
        raise argparse.ArgumentTypeError("shape must contain at least two positive comma-separated dimensions") from error


def _json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


def _external_operator_stack():
    """Record the actual provider sources, custom libraries and JIT extension."""
    result = {"custom_opp_path": os.getenv("ASCEND_CUSTOM_OPP_PATH", ""),
              "torch_extensions_dir": os.getenv("TORCH_EXTENSIONS_DIR"), "files_sha256": {}}
    try:
        result["distribution_version"] = importlib.metadata.version("cann_ops_nn")
    except importlib.metadata.PackageNotFoundError:
        result["distribution_version"] = "not_installed"
    spec = importlib.util.find_spec("cann_ops_nn")
    if spec is not None and spec.origin:
        package = Path(spec.origin).resolve().parent
        result["package_path"] = str(package)
        for path in sorted(package.rglob("*")):
            if path.is_file() and path.suffix in {".py", ".cpp", ".h"} and "__pycache__" not in path.parts:
                result["files_sha256"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    for prefix in result["custom_opp_path"].split(os.pathsep):
        if prefix:
            for path in sorted(Path(prefix).rglob("*.so")):
                if path.is_file():
                    result["files_sha256"][str(path.resolve())] = hashlib.sha256(path.read_bytes()).hexdigest()
    builder_module = sys.modules.get("cann_ops_nn.op_builder.builder")
    if builder_module is not None:
        for name, module in builder_module.OpBuilder._loaded_ops.items():
            path = Path(module.__file__).resolve()
            result["files_sha256"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
            result.setdefault("loaded_extensions", {})[name] = str(path)
    manifest = os.getenv("HIF8_MUON_VENDOR_MANIFEST")
    if manifest:
        path = Path(manifest).resolve()
        result["installation_manifest"] = json.loads(path.read_text())
        result["installation_manifest_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def _preload_vendor_binding():
    # Import/JIT the host bridge before waiting for an idle NPU. No tensors or
    # numerical probes here; actual scaling checks remain after eviction.
    import cann_ops_nn
    if not callable(cann_ops_nn.fused_matmul):
        raise RuntimeError("cann_ops_nn.fused_matmul is not callable")
    builders = {id(module.__dict__["fused_matmul_builder"]): module.__dict__["fused_matmul_builder"]
                for name, module in list(sys.modules.items())
                if name.startswith("cann_ops_nn") and module is not None
                and "fused_matmul_builder" in module.__dict__}
    return {"host_extensions": [str(builder.load().__file__) for builder in builders.values()],
            "scope": "host import/build only; no tensors or numerical acceptance"}


def _install_contract_shim(context, report):
    """Deliberately named test double; never used by the training runtime."""
    import torch
    from .scaled_matmul import get_scaled_add_matmul, _resolve_scaled_add_matmul
    module = types.ModuleType("cann_ops_nn")
    module.__version__ = "contract-test-shim-not-vendor"
    module.fused_matmul = lambda x, x2, *, x3, **kwargs: torch.bmm(x, x2) + x3
    sys.modules["cann_ops_nn"] = module
    _resolve_scaled_add_matmul.cache_clear()
    # Reject a bad provider on both fresh validator probes.
    failures = []
    for _ in range(2):
        try:
            get_scaled_add_matmul(torch.bfloat16, probe_call=context.call)
        except RuntimeError as error:
            if "did not implement alpha" not in str(error):
                raise
            failures.append(str(error))
        else:
            raise AssertionError("provider which ignores alpha/beta passed the capability check")
    report["rejected_ignored_scaling"] = failures
    trace = []

    def fused_matmul(x, x2, *, x3, alpha, beta, fused_op_type):
        if fused_op_type != "add":
            raise AssertionError("incorrect fusion kind")
        trace.append({"alpha": alpha, "beta": beta, "shape": list(x.shape),
                      "all_same": x is x2 and x2 is x3, "right_is_addend": x2 is x3})
        return torch.baddbmm(x3, x, x2, alpha=alpha, beta=beta)

    module.fused_matmul = fused_matmul
    return trace


def check(args, context, report):
    import torch
    from .ns import COEFFICIENTS, reference_newton_schulz, fused_newton_schulz
    from .pangu_ns import zeropower_via_newtonschulz5 as traced_ns
    from .replacement.pangu_scaled_ns_reference import zeropower_via_newtonschulz5 as supplied_ns
    from .runtime import MuonRuntime

    trace = _install_contract_shim(context, report) if args.contract_shim else None
    report["scope"] = ("NPU caller/shape/coefficient contract using torch.baddbmm test double; "
                       "NOT cann_ops_nn precision, performance, A5 or training-loss acceptance"
                       if args.contract_shim else
                       "actual installed cann_ops_nn on recorded device/stack; NS inputs only, not training loss")
    runtime = MuonRuntime({"ns": {"backend": "cann_scaled"}, "runtime": {"fallback": "error"}})
    if torch.npu.matmul.allow_hf32:
        raise RuntimeError("Disable torch.npu.matmul.allow_hf32 before this FP32-reference comparison")
    torch.npu.manual_seed(20261104)
    for dtype_name in args.dtypes:
        dtype = getattr(torch, dtype_name)
        probe_input = torch.ones((16, 32), device="npu:0", dtype=dtype)
        scaled_add = runtime.prepare_newton_schulz(probe_input, probe_call=context.call)
        report["actual_vendor_exercised"] = not args.contract_shim
        # Type/layout guards must reject before entering a provider kernel.
        invalid = [(probe_input, probe_input, probe_input),
                   tuple(torch.empty((2, 16, 16), dtype=dtype, device="npu:0").transpose(-1, -2)
                         for _ in range(3))]
        for tensors in invalid:
            try:
                context.call("contract:layout_rejection", lambda: scaled_add(*tensors, alpha=1.0, beta=1.0))
            except ValueError:
                pass
            else:
                raise AssertionError("invalid scaled-add layout was accepted")
        for shape in args.shapes:
            for magnitude in args.magnitudes:
                source = torch.randn(shape, device="npu:0", dtype=torch.float32) * magnitude
                value = source.to(dtype)
                fp32_value = value.float()  # Same initial values: only NS arithmetic differs.
                if trace is not None:
                    trace.clear()
                actual = context.call("ns:cann_scaled", lambda: runtime.newton_schulz(value, args.steps))
                if trace is not None:
                    expected_trace = [pair for a, b, c in COEFFICIENTS[:args.steps]
                                      for pair in ((c, b), (1.0, a))]
                    if [(item["alpha"], item["beta"]) for item in trace] != expected_trace:
                        raise AssertionError("NS did not pass the supplied coefficients unchanged")
                    if not all(item["all_same"] if i % 2 == 0 else item["right_is_addend"]
                               for i, item in enumerate(trace)):
                        raise AssertionError("NS pre-scaled or copied the supplied addends")
                supplied = context.call("ns:supplied_scaled", lambda: supplied_ns(value, args.steps, scaled_add))
                original = context.call("ns:original", lambda: reference_newton_schulz(value, args.steps))
                supplied_original = context.call("ns:supplied_unfused", lambda: supplied_ns(value, args.steps))
                fp32_trace, vendor_trace = {}, {}
                fp32 = context.call("ns:fp32_reference", lambda: reference_newton_schulz(
                    fp32_value, args.steps, check=lambda name, tensor: fp32_trace.__setitem__(name, tensor)))
                traced = context.call("ns:scaled_diagnostics", lambda: traced_ns(
                    value, args.steps, scaled_add, check=lambda name, tensor: vendor_trace.__setitem__(name, tensor)))
                metrics = lambda a, b: context.metrics("ns:metrics", a, b)
                row = {"shape": list(shape), "dtype": dtype_name, "magnitude": magnitude,
                       "steps": args.steps, "runtime_vs_supplied": metrics(actual, supplied),
                       "unfused_vs_original": metrics(supplied_original, original),
                       "diagnostics_vs_plain": metrics(traced, actual),
                       "scaled_vs_original": metrics(actual, original),
                       "scaled_vs_fp32": metrics(actual, fp32),
                       "original_vs_fp32": metrics(original, fp32),
                       "rounds_vs_fp32": {name: metrics(tensor.reshape(fp32_trace[name].shape), fp32_trace[name])
                                          for name, tensor in vendor_trace.items()}}
                if args.include_legacy and dtype == torch.bfloat16 and len(shape) <= 3:
                    legacy = context.call("ns:legacy_native_fused", lambda: fused_newton_schulz(value, args.steps))
                    row["legacy_vs_original"] = metrics(legacy, original)
                    row["legacy_vs_fp32"] = metrics(legacy, fp32)
                report["cases"].append(row)
                for name in ("runtime_vs_supplied", "unfused_vs_original", "diagnostics_vs_plain"):
                    if not row[name]["equal"] or not row[name]["finite"]:
                        report["failures"].append({"case": len(report["cases"]) - 1, "check": name})
                if not row["scaled_vs_fp32"]["finite"]:
                    report["failures"].append({"case": len(report["cases"]) - 1, "check": "nonfinite_NS"})
                if args.reference_limit is not None and (not row["scaled_vs_fp32"]["finite"]
                        or row["scaled_vs_fp32"]["relative_l2"] > args.reference_limit):
                    report["failures"].append({"case": len(report["cases"]) - 1, "check": "explicit_reference_limit"})
                if args.benchmark:
                    if args.contract_shim:
                        raise ValueError("contract shim cannot produce vendor performance measurements")
                    arms = [("original", lambda: reference_newton_schulz(value, args.steps)),
                            ("cann_scaled", lambda: runtime.newton_schulz(value, args.steps))]
                    for round_id in range(3):
                        for backend, function in (arms if round_id % 2 == 0 else list(reversed(arms))):
                            for _ in range(10):
                                context.call("ns:warmup:" + backend, function)
                            samples = [context.call("ns:timing:" + backend, function, timed=True)[1]
                                       for _ in range(101)]
                            report["timing"].append({"shape": list(shape), "dtype": dtype_name,
                                "magnitude": magnitude, "round": round_id, "backend": backend,
                                "samples_us": samples, "mean_us": sum(samples) / len(samples)})
                print("NS_CASE", dtype_name, shape, magnitude, "equal_supplied", row["runtime_vs_supplied"]["equal"],
                      "vs_FP32_L2", row["scaled_vs_fp32"]["relative_l2"], flush=True)
    report["runtime"] = runtime.report()
    if args.check_submission:
        from .submission_check import compare_submissions
        compare_submissions(context, report, args.submission_steps)
    if args.benchmark_momentum:
        from .benchmark import momentum_benchmark
        momentum_benchmark(context, report, shapes=args.momentum_shapes)
    if args.check_pipeline:
        from .pipeline_check import local_pipeline_check
        local_pipeline_check(context, report, steps=args.pipeline_steps, shapes=args.pipeline_shapes,
                             buckets=args.pipeline_buckets, benchmark=args.benchmark_pipeline)
    if args.optimizer_steps:
        from .stress import long_run
        long_run(context, report, args.optimizer_steps, ns_backend="cann_scaled",
                 momentum_stress=False, ns_steps=args.steps, submit_mode=args.submit_mode)
    if args.benchmark_optimizer:
        from .benchmark import optimizer_benchmark
        optimizer_benchmark(context, report, ns_backend="cann_scaled", shapes=args.optimizer_shapes,
                            ns_steps=args.steps, submit_mode=args.submit_mode,
                            compare_submission=args.compare_submission)
    report["complete"] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical-card", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--wait-timeout", type=int, default=600)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--shapes", type=_shape, nargs="+", default=[(16, 32), (64, 16), (2, 16, 32), (2, 2, 16, 32)])
    parser.add_argument("--magnitudes", type=float, nargs="+", default=[.0001, .01, 1.0])
    parser.add_argument("--dtypes", choices=["bfloat16", "float16"], nargs="+", default=["bfloat16", "float16"])
    parser.add_argument("--reference-limit", type=float, help="optional explicit relative-L2 diagnostic gate vs FP32 NS")
    parser.add_argument("--include-legacy", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--benchmark-optimizer", action="store_true", help="time actual delivered Muon.step with matched cann_scaled NS")
    parser.add_argument("--benchmark-momentum", action="store_true", help="compare both custom raw producer kernels and runtime wrappers")
    parser.add_argument("--momentum-shapes", type=_shape, nargs="+", default=[(61440, 2048)])
    parser.add_argument("--optimizer-shapes", type=_shape, nargs="+", default=[(128, 512), (4096, 2048)])
    parser.add_argument("--optimizer-steps", type=int, default=0, help="consecutive synthetic training steps per path before timing (0 skips)")
    parser.add_argument("--submit-mode", choices=["direct", "native_queue"], default="direct")
    parser.add_argument("--check-submission", action="store_true")
    parser.add_argument("--compare-submission", action="store_true", help="benchmark direct and queued producers with identical initial tensors")
    parser.add_argument("--submission-steps", type=int, default=500)
    parser.add_argument("--check-pipeline", action="store_true")
    parser.add_argument("--benchmark-pipeline", action="store_true")
    parser.add_argument("--pipeline-shapes", type=_shape, nargs="+", default=[(128, 512), (4096, 2048)])
    parser.add_argument("--pipeline-steps", type=int, default=500)
    parser.add_argument("--pipeline-buckets", type=int, default=4)
    parser.add_argument("--contract-shim", action="store_true", help="TEST ONLY: use a labeled baddbmm test double, no vendor acceptance")
    args = parser.parse_args()
    if args.physical_card < 0 or (socket.gethostname() == "aa" and args.physical_card == 0):
        parser.error("invalid/forbidden physical card; physical 0 is forbidden on 238")
    if not 0 <= args.steps <= 5:
        parser.error("steps must be 0 through 5, matching the supplied coefficient list")
    if args.optimizer_steps < 0:
        parser.error("optimizer-steps must be >= 0")
    if args.submission_steps < 1:
        parser.error("submission-steps must be >= 1")
    if args.compare_submission and not args.benchmark_optimizer:
        parser.error("compare-submission requires benchmark-optimizer")
    if args.benchmark_pipeline and not args.check_pipeline:
        parser.error("benchmark-pipeline requires check-pipeline")
    if args.pipeline_steps < 1 or args.pipeline_buckets < 2:
        parser.error("pipeline-steps must be positive and pipeline-buckets must be >= 2")
    if any(not math.isfinite(value) or value <= 0 for value in args.magnitudes):
        parser.error("magnitudes must be finite and positive")
    if args.reference_limit is not None and (not math.isfinite(args.reference_limit) or args.reference_limit < 0):
        parser.error("reference-limit must be finite and >= 0")
    if args.contract_shim and (args.benchmark or args.benchmark_optimizer or args.benchmark_momentum or args.optimizer_steps
                              or args.check_submission or args.check_pipeline):
        parser.error("contract-shim cannot benchmark or run vendor optimizer acceptance")
    visible = os.getenv("ASCEND_RT_VISIBLE_DEVICES")
    if visible and visible != str(args.physical_card):
        parser.error("ASCEND_RT_VISIBLE_DEVICES must contain only the selected physical card")
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(args.physical_card)
    os.environ["ASCEND_DEVICE_ID"] = "0"
    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "result.json"
    if destination.exists():
        parser.error("use a new output directory")
    root = Path(__file__).resolve().parent
    report = {"complete": False, "contract_shim": args.contract_shim, "vendor_acceptance": False,
              "cases": [], "timing": [], "failures": [], "args": vars(args),
              "source_sha256": {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in sorted(root.rglob("*.py")) if "__pycache__" not in path.parts}}
    context = None
    try:
        if not args.contract_shim:
            report["vendor_preflight"] = _preload_vendor_binding()
        from .validate import NpuCalls
        context = NpuCalls(args.physical_card, output, args.wait_timeout, require_profile=False)
        report["metadata"] = context.metadata
        from .build import cann_root
        cann = cann_root()
        report["cann"] = {"path": str(cann), "components": {
            name: {"sha256": hashlib.sha256((cann / name).read_bytes()).hexdigest(),
                   "text": (cann / name).read_text(errors="replace")}
            for name in ("share/info/runtime/version.info", "share/info/asc-devkit/version.info",
                         "share/info/ops_nn/version.info", "share/info/opbase/version.info", "share/info/ops_math/version.info",
                         "share/info/bisheng-compiler/version.info", "version.cfg") if (cann / name).is_file()}}
        check(args, context, report)
    except BaseException:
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
        if not args.contract_shim:
            try:
                report["external_operator_stack"] = _external_operator_stack()
            except Exception:
                report["external_operator_metadata_error"] = traceback.format_exc()
                report["complete"] = False
        destination.write_text(json.dumps(_json_safe(report), indent=2, allow_nan=False) + "\n")
    if not report["complete"]:
        raise SystemExit("NS run invalid; rerun in a new directory")
    if report["failures"]:
        raise SystemExit("NS_CHECK_FAILED: " + str(destination))
    print("NS_CONTRACT_TEST_PASSED_NOT_VENDOR_ACCEPTANCE" if args.contract_shim else
          "NS_CURRENT_STACK_CHECK_COMPLETE_NOT_TRAINING_ACCEPTANCE", destination)


if __name__ == "__main__":
    main()
