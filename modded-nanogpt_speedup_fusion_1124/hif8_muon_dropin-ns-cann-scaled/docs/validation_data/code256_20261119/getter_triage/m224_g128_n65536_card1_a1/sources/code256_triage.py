"""Same-input Code256 split encode/decode diagnosis for the supplied integration."""

import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys
import time
import traceback


def run(context, args, report):
    import torch
    import torch_npu

    name = "hif8_muon_dropin.experimental.code256_under_test"
    spec = importlib.util.spec_from_file_location(name, args.runtime_source)
    runtime = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    started = time.perf_counter()
    codec = runtime.Code256QDQ(args.build, device=torch.device("npu:0"))
    report["constructor_host_ms"] = (time.perf_counter() - started) * 1000.
    report["build"] = codec.record
    report["constructor_count"] = 1
    device = torch.device("npu:0")
    torch.npu.manual_seed(20261119)
    os.environ["HIF8_MUON_CODE256_BUILD_DIR"] = str(args.build)
    codecs = {(str(device), str(args.build)): codec}

    def integration_getter(selected_device):
        selected_device = torch.device(selected_device)
        directory = os.environ.get("HIF8_MUON_CODE256_BUILD_DIR", "").strip()
        directory = os.path.realpath(directory)
        return codecs[(str(selected_device), directory)]

    cached_getter = lru_cache(maxsize=16)(integration_getter)
    cached_getter(device)
    host_checks = {}
    for label, getter in (("current_getter", integration_getter), ("cached_getter", cached_getter)):
        elapsed = []
        for repeat in range(5):
            started = time.perf_counter_ns()
            for call in range(2000):
                getter(device)
            elapsed.append((time.perf_counter_ns() - started) / 1e6)
        host_checks[label] = {"calls_per_repeat": 2000, "samples_ms": elapsed,
                              "median_ms": statistics.median(elapsed)}
    report["factory_host_diagnostic"] = host_checks

    def table_for():
        codes = torch.arange(256, dtype=torch.int32, device=device).to(torch.uint8).reshape(1, 256)
        scale = torch.ones(1, dtype=torch.float32, device=device)
        decoded = torch_npu.npu_anti_quant(codes, scale, dst_dtype=torch.bfloat16).float().flatten()
        explicit = torch_npu.npu_anti_quant(codes, scale, dst_dtype=torch.bfloat16,
                                           src_dtype=torch_npu.hifloat8).float().flatten()
        table = decoded.sign() * decoded.abs().pow(1. / 3.)
        return table.contiguous(), bool(torch.equal(decoded.view(torch.int32), explicit.view(torch.int32)))

    table, inferred_equal = context.call("triage:table_initialization", table_for)
    report["table"] = {"initializations": 1, "root_compute": "NPU FP32",
                       "inferred_vs_explicit_hif8_bits_equal": inferred_equal}
    if not inferred_equal:
        raise AssertionError("implicit native table decode does not match HiF8")

    def native_encode(values):
        cubed = values * values * values
        return torch_npu.npu_dynamic_quant(cubed.bfloat16(), dst_type=torch_npu.hifloat8,
                                           quant_mode="pertoken", dst_type_max=args.target)

    def fused_encode(values):
        codes, scales, _ = codec.quantize(values, table, dst_type_max=args.target,
                                          reconstruct_in_kernel=False)
        return codes, scales

    def native_decode(codes, scales):
        indices = codes.reshape(-1).to(torch.int32)
        restored = torch.index_select(table, 0, indices).reshape_as(codes)
        restored.mul_(scales.pow(1. / 3.).reshape(-1, 1))
        return restored

    def fused_decode(codes, scales):
        return codec.dequantize(codes, scales, table)

    def integration_encode(values, getter):
        codes, scales, _ = getter(values.device).quantize(values, table, dst_type_max=args.target,
                                                          reconstruct_in_kernel=False)
        return codes, scales

    def integration_decode(codes, scales, getter):
        return getter(codes.device).dequantize(codes, scales, table)

    def checks(expected, actual):
        expected_codes, expected_scales, expected_values = expected
        codes, scales, values = actual
        difference = values - expected_values
        return {"q_equal": bool(torch.equal(codes, expected_codes)),
                "scale_bits_equal": bool(torch.equal(scales.view(torch.int32), expected_scales.view(torch.int32))),
                "output_bits_equal": bool(torch.equal(values.view(torch.int32), expected_values.view(torch.int32))),
                "finite": bool(torch.isfinite(values).all().item()),
                "relative_l2": float((difference.norm() / (expected_values.norm() + 1e-30)).item()),
                "max_abs": float(difference.abs().max().item())}

    report["accuracy"] = []
    report["timing"] = []
    for width in args.groups:
        for count in sorted(set([width * 257, *args.numels])):
            if count % width:
                raise ValueError("diagnostic shapes must contain complete groups")
            values = torch.randn((count // width, width), dtype=torch.float32, device=device) * .02
            values[0].zero_()
            expected_codes, expected_scales = context.call("triage:reference_encode", lambda: native_encode(values))
            expected_values = context.call("triage:reference_decode", lambda: native_decode(expected_codes, expected_scales))
            actual_codes, actual_scales = context.call("triage:candidate_encode", lambda: fused_encode(values))
            actual_values = context.call("triage:candidate_decode", lambda: fused_decode(actual_codes, actual_scales))
            metrics = context.call("triage:accuracy", lambda: checks(
                (expected_codes, expected_scales, expected_values), (actual_codes, actual_scales, actual_values)))
            row = {"numel": count, "group_size": width, "target": args.target, **metrics}
            report["accuracy"].append(row)
            print("CODE256_TRIAGE_ACCURACY", json.dumps(row), flush=True)
            if not all(metrics[field] for field in ("q_equal", "scale_bits_equal", "output_bits_equal", "finite")):
                raise AssertionError("Code256 compiled candidate differs from the supplied native baseline")
            if count not in args.numels:
                continue

            def full(encode, decode):
                codes, scales = encode(values)
                return decode(codes, scales)

            arms = {
                "native_encode_native_decode": lambda: full(native_encode, native_decode),
                "fused_encode_native_decode": lambda: full(fused_encode, native_decode),
                "native_encode_fused_decode": lambda: full(native_encode, fused_decode),
                "fused_encode_fused_decode": lambda: full(fused_encode, fused_decode),
                "component_native_encode": lambda: native_encode(values),
                "component_fused_encode": lambda: fused_encode(values),
                "component_native_decode": lambda: native_decode(expected_codes, expected_scales),
                "component_fused_decode": lambda: fused_decode(expected_codes, expected_scales),
                "user_getter_fused_both": lambda: full(
                    lambda values: integration_encode(values, integration_getter),
                    lambda codes, scales: integration_decode(codes, scales, integration_getter)),
                "cached_getter_fused_both": lambda: full(
                    lambda values: integration_encode(values, cached_getter),
                    lambda codes, scales: integration_decode(codes, scales, cached_getter)),
            }
            sink = [None]

            def measure(function):
                context.stream.synchronize()
                begin, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
                started = time.perf_counter_ns()
                begin.record(context.stream)
                sink[0] = function()
                end.record(context.stream)
                end.synchronize()
                return begin.elapsed_time(end) * 1000., (time.perf_counter_ns() - started) / 1000.

            for round_id in range(args.rounds):
                samples = defaultdict(list)
                walls = defaultdict(list)
                order = list(arms)
                if round_id % 2:
                    order.reverse()
                for sample in range(args.warmup + args.samples):
                    offset = sample % len(order)
                    for arm in order[offset:] + order[:offset]:
                        elapsed, wall = context.call("triage:timing:" + arm, lambda: measure(arms[arm]))
                        if sample >= args.warmup:
                            samples[arm].append(elapsed)
                            walls[arm].append(wall)
                    if sample % 10 == 0:
                        print("CODE256_TRIAGE_PROGRESS", count, width, round_id, sample, flush=True)
                for arm in arms:
                    row = {"numel": count, "group_size": width, "target": args.target, "round": round_id,
                           "arm": arm, "samples_us": samples[arm], "host_wall_samples_us": walls[arm],
                           "mean_us": statistics.mean(samples[arm]), "host_wall_mean_us": statistics.mean(walls[arm])}
                    report["timing"].append(row)
                    print("CODE256_TRIAGE_TIMING", count, width, arm, round_id, row["mean_us"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical-card", type=int, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--runtime-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--groups", type=int, nargs="+", choices=(128, 512), default=[128, 512])
    parser.add_argument("--numels", type=int, nargs="*", default=[65536, 1048576, 62914560, 125829120])
    parser.add_argument("--target", type=float, default=224.)
    parser.add_argument("--samples", type=int, default=31)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.physical_card <= 0 or min([args.samples, args.rounds, *args.numels]) <= 0:
        parser.error("use a nonzero physical card and positive shapes/sample counts")
    args.output = args.output.resolve()
    args.runtime_source = args.runtime_source.resolve()
    args.build = args.build.resolve()
    if args.output.exists():
        parser.error("use a new evidence directory")
    args.output.mkdir(parents=True)
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(args.physical_card)
    os.environ["ASCEND_DEVICE_ID"] = "0"
    from hif8_muon_dropin.validate import NpuCalls
    import hif8_muon_dropin.validate as validation

    sources = [Path(__file__).resolve(), args.runtime_source,
               args.runtime_source.with_name("gamma3_code256_kernels.py"), Path(validation.__file__).resolve()]
    snapshots = args.output / "sources"
    snapshots.mkdir()
    for path in sources:
        (snapshots / path.name).write_bytes(path.read_bytes())
    report = {"complete": False, "args": {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items()},
              "scope": "reconstruction of user-supplied cached split code256 hot paths; no model/NS/HCCL or A5 acceptance",
              "source_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}}
    context = None
    try:
        context = NpuCalls(args.physical_card, args.output, 120)
        report["metadata"] = context.metadata
        run(context, args, report)
        report["complete"] = True
    except BaseException:
        report["error"] = traceback.format_exc()
        raise
    finally:
        if context:
            context.close()
            paired = all(value == context.counts.get(name[:-6] + ":call", 0)
                         for name, value in context.counts.items() if name.endswith(":flush"))
            report.update(counts=dict(context.counts), monitors=context.monitors, interference_detected=context.dirty,
                          flush_call_pairs_equal=paired)
            if not paired or context.dirty:
                report["complete"] = False
        (args.output / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not report["complete"]:
        raise SystemExit("INVALID_CODE256_TRIAGE")
    print("CODE256_TRIAGE_COMPLETE_NOT_WHOLE_NETWORK_ACCEPTANCE", args.output, flush=True)


if __name__ == "__main__":
    main()
