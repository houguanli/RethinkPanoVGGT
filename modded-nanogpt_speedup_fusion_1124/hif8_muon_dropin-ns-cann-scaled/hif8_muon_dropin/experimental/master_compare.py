"""Same-card FP32+HiF8 versus compressed-master and BF16 dynamic-quant controls."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import statistics
import time
import traceback


def load_control(directory, target):
    from ..build import identity
    directory = Path(directory).resolve()
    manifest = json.loads((directory / "fp32_control_build.json").read_text())
    if manifest["identity"] != identity(target=target):
        raise RuntimeError("FP32 control ABI/CANN identity differs")
    package = Path(__file__).resolve().parents[1]
    for relative, expected in manifest["source_sha256"].items():
        if hashlib.sha256((package / relative).read_bytes()).hexdigest() != expected:
            raise RuntimeError("FP32 control source changed: " + relative)
    library = directory / manifest["library"]
    if hashlib.sha256(library.read_bytes()).hexdigest() != manifest["library_sha256"]:
        raise RuntimeError("FP32 control library changed")
    name = library.name.split(".")[0]
    spec = importlib.util.spec_from_file_location(name, library)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, manifest


def exercise(context, args, report):
    import torch
    import torch_npu
    from ..master_codec import MasterCodec, choose_scale, TILE
    from ..master_reference import decode_native
    from ..delayed_scaling import DelayedScaleSchedule

    torch.npu.manual_seed(20261118)
    codec = MasterCodec(device=torch.device("npu:0"), build_dir=args.master_build,
                        chunk_elements=args.chunk_elements)
    module, report["fp32_control_build"] = load_control(args.control_build, report["metadata"]["target"])

    def fused_update(weight, update, partials):
        for tensor in (weight, update, partials):
            tensor.record_stream(context.stream)
        module.fp32_master_update_stats_queued(weight.reshape(1, -1), update.reshape(1, -1),
                                               weight.reshape(1, -1), partials,
                                               weight.numel(), partials.shape[0], .998, -.01)
        return weight

    def quantize(weight, scale):
        return torch_npu.npu_quantize(weight.reshape(1, -1), scale.reshape(1), None,
                                      torch_npu.hifloat8, axis=-1, div_mode=False).reshape_as(weight)

    def dynamic(weight, layout="flat_tensor"):
        shaped = weight.reshape(-1, 2048) if layout == "rows2048" else weight.reshape(1, -1)
        mode = "pertoken" if layout == "single_token" else "pertensor"
        quantized, scale = torch_npu.npu_dynamic_quant(shaped, dst_type=torch_npu.hifloat8,
                                                      quant_mode=mode, dst_type_max=15.)
        return quantized.reshape_as(weight), scale.reshape(1)

    probe = torch.randn(8193, dtype=torch.float32, device="npu:0") * .02
    report["dynamic_api_probe"] = []
    for dtype in (torch.float32, torch.bfloat16):
        tensor = probe.to(dtype)
        try:
            result = context.call("compare:dynamic_probe", lambda: dynamic(tensor))
            record = context.call("compare:dynamic_probe_metadata", lambda: {
                "input_dtype": str(dtype), "accepted": True, "q_dtype": str(result[0].dtype),
                "scale": float(result[1].item())})
        except RuntimeError as error:
            record = {"input_dtype": str(dtype), "accepted": False, "error": str(error)}
        report["dynamic_api_probe"].append(record)
        print("MASTER_COMPARE_DYNAMIC_API", record, flush=True)
    if not report["dynamic_api_probe"][1]["accepted"]:
        raise RuntimeError("native BF16 HiF8 per-tensor dynamic quant is unavailable")

    report["fp32_update_checks"] = []
    for count in (1, 63, 64, 65, 8191, 8192, 8193, 32769):
        original = torch.randn(count, dtype=torch.float32, device="npu:0") * .02
        expected, actual = original.clone(), original.clone()
        update = torch.randn(count, dtype=torch.bfloat16, device="npu:0") * .001
        partials = torch.empty(((count + TILE - 1) // TILE, 8), dtype=torch.float32, device="npu:0")
        steps = args.state_steps if count == 32769 else 1
        for step in range(steps):
            context.call("compare:fp32_reference_update", lambda: expected.mul_(.998).add_(update, alpha=-.01))
            context.call("compare:fp32_fused_update", lambda: fused_update(actual, update, partials))
        metrics = context.metrics("compare:fp32_update_metrics", actual, expected)
        scale = context.call("compare:fp32_fused_scale", lambda: codec.scale_from_partials(partials))
        reference_scale = context.call("compare:fp32_reference_scale", lambda: choose_scale(expected))
        scales_equal = context.call("compare:fp32_scale_equal", lambda: bool(torch.equal(scale, reference_scale)))
        amax_equal = context.call("compare:fp32_amax_equal", lambda: bool(torch.equal(partials[:, 0].amax(), expected.abs().amax())))
        if not metrics["equal"] or not metrics["finite"] or not scales_equal or not amax_equal:
            diagnostic = context.call("compare:fp32_failure_diagnostic", lambda: {
                "numel": count, "scale_equal": scales_equal, "amax_equal": amax_equal,
                "actual_scale": float(scale.item()), "expected_scale": float(reference_scale.item()),
                "actual_amax": float(partials[:, 0].amax().item()),
                "expected_amax": float(expected.abs().amax().item()), "metrics": metrics})
            raise AssertionError("FP32 fused control changed update/statistics: " + str(diagnostic))
        report["fp32_update_checks"].append({"numel": count, "steps": steps, "metrics": metrics,
                                              "scale_equal": scales_equal, "amax_equal": amax_equal})
        print("MASTER_COMPARE_FP32_UPDATE_EQUAL", count, steps, flush=True)

    report["master_tail_statistics"] = []
    tail_cases = [(cycle, count) for cycle in range(16) for count in (127, 65, 129, 8191, 9 * TILE)]
    for cycle, count in tail_cases:
        tail_input = torch.full((count,), .02, dtype=torch.float32, device="npu:0")
        tail_input[TILE + 31 if count > TILE else 31] = 2.
        tail_scale = torch.ones(1, dtype=torch.float32, device="npu:0")
        tail_state = context.call("compare:master_tail_split", lambda: codec.split_delayed(tail_input, scale=tail_scale))
        maximum = context.call("compare:master_tail_amax", lambda: codec.amax(tail_state))
        record = context.call("compare:master_tail_amax_check", lambda: {
            "cycle": cycle, "numel": count, "actual_amax": float(maximum.item()), "expected_amax": 2.,
            "equal": bool(maximum == 2.), "partials": tail_state.partials.cpu().tolist(),
            "q_maximum": float(decode_native(tail_state.q).abs().amax().item())})
        report["master_tail_statistics"].append(record)
        if not record["equal"]:
            raise AssertionError("compressed master tail statistics differ: " + str(record))
        tail_updated = context.call("compare:master_tail_current_update", lambda: codec.update_current_(
            tail_state, torch.zeros_like(tail_input, dtype=torch.bfloat16), lr=0., adjusted_lr=0.))
        tail_current_scale = context.call("compare:master_tail_reference_scale", lambda: choose_scale(tail_input))
        scale_equal = context.call("compare:master_tail_current_scale_check", lambda: bool(
            torch.equal(tail_updated.scale, tail_current_scale)))
        if not scale_equal:
            raise AssertionError("tail current scale differs after merge/update")

    report["accuracy"] = []
    report["timing"] = []
    for count in args.numels:
        source = torch.randn(count, dtype=torch.float32, device="npu:0") * .02
        state = context.call("compare:master_init", lambda: codec.split_current(source, check=True))
        initial = context.call("compare:identical_initial_master", lambda: codec.merge(state))
        original_q, original_rho, original_scale = state.q.clone(), state.rho.clone(), state.scale.clone()
        weight = initial.clone()
        update = torch.randn(count, dtype=torch.bfloat16, device="npu:0") * .001
        partials = torch.empty_like(state.partials)
        chunk_q = torch.empty_like(state.q)
        full_workspace = torch.empty_like(initial)
        chunk_workspace = torch.empty(min(count, args.chunk_elements), dtype=torch.float32, device="npu:0")
        expected = context.call("compare:updated_fp32_reference", lambda: initial.mul(.998).add_(update, alpha=-.01))
        current_scale = context.call("compare:reference_current_scale", lambda: choose_scale(expected))
        static_q = context.call("compare:static_fp32_quant", lambda: quantize(expected, current_scale))
        bf16 = context.call("compare:cast_for_precision", lambda: expected.bfloat16())
        same_scale_q = context.call("compare:static_bf16_same_scale_quant", lambda: quantize(bf16.float(), current_scale))
        dynamic_q, dynamic_scale = context.call("compare:dynamic_for_precision", lambda: dynamic(bf16))
        layouts = ["single_token"] + (["rows2048"] if count % 2048 == 0 else [])
        for layout in layouts:
            layout_q, layout_scale = context.call("compare:dynamic_layout", lambda: dynamic(bf16, layout))
            expected_dynamic_scale = context.call("compare:dynamic_layout_scale_reference", lambda: bf16.float().abs().amax().reshape(1) / 15.)
            valid_scale = context.call("compare:dynamic_layout_scale_check", lambda: bool(
                torch.allclose(layout_scale, expected_dynamic_scale, rtol=3e-6, atol=0.)))
            layout_dequantized = context.call("compare:dynamic_layout_dequantize", lambda: decode_native(layout_q) * layout_scale)
            layout_error = context.metrics("compare:dynamic_layout_error", layout_dequantized, expected)
            q_equal = context.call("compare:dynamic_layout_q_equal", lambda: bool(torch.equal(layout_q, dynamic_q)))
            if not valid_scale or not layout_error["finite"]:
                raise AssertionError("dynamic layout changed the global quantization domain")
            report.setdefault("dynamic_layout_checks", []).append({"numel": count, "layout": layout,
                "global_amax_scale_valid": valid_scale, "q_equal_to_flat_tensor": q_equal,
                "q_only_error": layout_error})
        cast_error = context.metrics("compare:cast_error", bf16, expected)
        fp32_dequantized = context.call("compare:static_dequantize", lambda: decode_native(static_q) / current_scale)
        dynamic_dequantized = context.call("compare:dynamic_dequantize", lambda: decode_native(dynamic_q) * dynamic_scale)
        fp32_q_error = context.metrics("compare:static_quant_error", fp32_dequantized, expected)
        dynamic_q_error = context.metrics("compare:dynamic_quant_error", dynamic_dequantized, expected)
        codes_changed = context.call("compare:same_scale_q_changed", lambda: float((static_q != same_scale_q).float().mean().item()))

        def reset():
            weight.copy_(initial)
            state.q.copy_(original_q)
            state.rho.copy_(original_rho)
            state.scale = original_scale
            state.next_scale = None
            state.version = 0

        def torch_update():
            return weight.mul_(.998).add_(update, alpha=-.01)

        def fp32_torch(current):
            torch_update()
            scale = choose_scale(weight) if current else original_scale
            return quantize(weight, scale)

        def fp32_fused(current):
            fused_update(weight, update, partials)
            scale = codec.scale_from_partials(partials) if current else original_scale
            return quantize(weight, scale)

        def fp32_dynamic(fused, layout="flat_tensor"):
            fused_update(weight, update, partials) if fused else torch_update()
            return dynamic(weight.bfloat16(), layout)

        def fp32_chunked(scale):
            for offset in range(0, count, args.chunk_elements):
                limit = min(count, offset + args.chunk_elements)
                tile_start = offset // TILE
                tile_end = (limit + TILE - 1) // TILE
                piece = weight[offset:limit]
                fused_update(piece, update[offset:limit], partials[tile_start:tile_end])
                chunk_q[offset:limit].copy_(quantize(piece, scale))
            return chunk_q

        def compressed(current):
            if current:
                return codec.update_current_(state, update, lr=.02, adjusted_lr=.01, workspace=full_workspace)
            return codec.update_delayed_(state, update, lr=.02, adjusted_lr=.01,
                                          scale=original_scale, workspace=chunk_workspace)

        reset()
        context.call("compare:large_fp32_update", lambda: fused_update(weight, update, partials))
        large_update = context.metrics("compare:large_fp32_update_metrics", weight, expected)
        if not large_update["equal"] or not large_update["finite"]:
            raise AssertionError("large FP32 fused control changed update: " + str(large_update))
        report.setdefault("large_fp32_update_checks", []).append({"numel": count, "metrics": large_update})

        for current in (False, True):
            reset()
            reference_q = context.call("compare:complete_fp32_control", lambda: fp32_fused(current))
            reference_weight = weight.clone()
            reset()
            context.call("compare:complete_compressed", lambda: compressed(current))
            restored = context.call("compare:complete_compressed_merge", lambda: codec.merge(state))
            q_equal = context.call("compare:complete_q_equal", lambda: bool(torch.equal(reference_q, state.q)))
            error = context.metrics("compare:complete_reconstruction_error", restored, reference_weight)
            if not q_equal or not error["finite"]:
                diagnostic = context.call("compare:large_q_diagnostic", lambda: {
                    "numel": count, "current": current, "q_equal": q_equal,
                    "q_changed_fraction": float((reference_q != state.q).float().mean().item()),
                    "compressed_scale": float(state.scale.item()),
                    "expected_scale": float((current_scale if current else original_scale).item()),
                    "reconstruction": error})
                raise AssertionError("matched-source baseline and compressed q differ: " + str(diagnostic))
            report["accuracy"].append({"numel": count, "mode": "current" if current else "fixed",
                "initial_fp32_master_is_exact_compressed_reconstruction": True,
                "same_bf16_update": True, "q_equal": q_equal,
                "compressed_reconstruction_vs_fp32_updated_master": error,
                "bf16_cast_vs_fp32_updated_master": cast_error,
                "same_scale_cast_changed_q_fraction": codes_changed,
                "fp32_native_power2_q_only_error": fp32_q_error,
                "bf16_dynamic_nonpower2_q_only_error": dynamic_q_error})

        fp32_policy = context.call("compare:fp32_schedule_init", lambda: DelayedScaleSchedule(codec, original_scale,
            name="compare.fp32", interval=10, history_size=1, target_amax=15., power_of_two=True))
        compressed_policy = context.call("compare:compressed_schedule_init", lambda: DelayedScaleSchedule(codec, original_scale,
            name="compare.compressed", interval=10, history_size=1, target_amax=15., power_of_two=True))

        def fp32_period10():
            fused_update(weight, update, partials)
            quantized = quantize(weight, fp32_policy.encoding_scale())
            fp32_policy.observe_(partials)
            return quantized

        def compressed_period10():
            codec.update_delayed_(state, update, lr=.02, adjusted_lr=.01,
                scale=compressed_policy.encoding_scale(), workspace=chunk_workspace)
            compressed_policy.observe_(state.partials)
            return state

        chunk_policy = context.call("compare:chunk_schedule_init", lambda: DelayedScaleSchedule(codec, original_scale,
            name="compare.fp32_chunked", interval=10, history_size=1, target_amax=15., power_of_two=True))

        def fp32_chunked_period10():
            quantized = fp32_chunked(chunk_policy.encoding_scale())
            chunk_policy.observe_(partials)
            return quantized

        reset()
        chunk_result = context.call("compare:chunked_fp32_control", lambda: fp32_chunked(original_scale))
        reset()
        flat_result = context.call("compare:flat_fp32_control", lambda: fp32_fused(False))
        chunk_equal = context.call("compare:chunked_fp32_q_equal", lambda: bool(torch.equal(chunk_result, flat_result)))
        if not chunk_equal:
            raise AssertionError("FP32 chunking changed the published contiguous q")
        report.setdefault("fp32_chunk_controls", []).append({"numel": count, "q_equal": chunk_equal,
            "contiguous_q_publication_included": True, "native_q_copy_included": True})

        arms = {
            "torch_fp32_update_native_current": lambda: fp32_torch(True),
            "fused_fp32_update_native_current": lambda: fp32_fused(True),
            "compressed_master_update_current": lambda: compressed(True),
            "torch_fp32_update_native_fixed": lambda: fp32_torch(False),
            "fused_fp32_update_native_fixed": lambda: fp32_fused(False),
            "compressed_master_update_fixed": lambda: compressed(False),
            "torch_fp32_update_cast_bf16_dynamic": lambda: fp32_dynamic(False),
            "fused_fp32_update_cast_bf16_dynamic": lambda: fp32_dynamic(True),
            "fused_fp32_update_native_delayed10": fp32_period10,
            "fused_fp32_chunked_update_native_fixed": lambda: fp32_chunked(original_scale),
            "fused_fp32_chunked_update_native_delayed10": fp32_chunked_period10,
            "compressed_master_update_delayed10": compressed_period10,
            "component_fp32_to_bf16_cast": lambda: expected.bfloat16(),
            "component_bf16_dynamic_quant": lambda: dynamic(bf16),
            "component_fp32_current_scale_and_quant": lambda: quantize(expected, choose_scale(expected)),
            "component_fp32_fixed_scale_quant": lambda: quantize(expected, original_scale),
        }
        for layout in layouts:
            arms["torch_fp32_update_cast_bf16_dynamic_" + layout] = lambda layout=layout: fp32_dynamic(False, layout)
            arms["fused_fp32_update_cast_bf16_dynamic_" + layout] = lambda layout=layout: fp32_dynamic(True, layout)
            arms["component_bf16_dynamic_quant_" + layout] = lambda layout=layout: dynamic(bf16, layout)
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
            samples = {name: {"npu": [], "wall": []} for name in arms}
            order = list(arms)
            if round_id % 2:
                order.reverse()
            for sample in range(args.warmup + args.samples):
                shift = sample % len(order)
                for name in order[shift:] + order[:shift]:
                    reset()
                    event_us, wall_us = context.call("compare:timing:" + name, lambda: measure(arms[name]))
                    if sample >= args.warmup:
                        samples[name]["npu"].append(event_us)
                        samples[name]["wall"].append(wall_us)
                if sample % 10 == 0:
                    print("MASTER_COMPARE_PROGRESS", count, round_id, sample, flush=True)
            for name, values in samples.items():
                row = {"numel": count, "backend": name, "round": round_id,
                       "samples_us": values["npu"], "host_wall_samples_us": values["wall"],
                       "mean_us": statistics.mean(values["npu"]),
                       "host_wall_mean_us": statistics.mean(values["wall"]),
                       "complete_update_and_quant": not name.startswith("component_"),
                       "changes_input_precision_and_scale_rule": "bf16_dynamic" in name,
                       "compression_changes": "q+rho" if name.startswith("compressed") else "FP32 master retained",
                       "scope": "local complete update/quant or explicitly named component; no NS/HCCL/loss"}
                report["timing"].append(row)
                print("MASTER_COMPARE_TIMING", count, name, round_id, row["mean_us"], flush=True)
        print("MASTER_COMPARE_SHAPE_COMPLETE", count, flush=True)
    report["master_codec_runtime"] = codec.report()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical-card", type=int, required=True)
    parser.add_argument("--master-build", required=True)
    parser.add_argument("--control-build", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--numels", type=int, nargs="+", default=[62914560, 125829120])
    parser.add_argument("--chunk-elements", type=int, default=2 ** 24)
    parser.add_argument("--state-steps", type=int, default=500)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--samples", type=int, default=31)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--wait-timeout", type=int, default=300)
    args = parser.parse_args()
    if args.physical_card <= 0 or args.state_steps < 1 or min(args.numels + [args.samples, args.rounds]) < 1:
        parser.error("physical card must be nonzero; positive sizes, samples, rounds and state steps required")
    if args.chunk_elements < 8192 or args.chunk_elements % 8192:
        parser.error("chunk size must be a positive multiple of 8192")
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("use a new empty evidence directory")
    output.mkdir(parents=True, exist_ok=True)
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(args.physical_card)
    os.environ["ASCEND_DEVICE_ID"] = "0"
    package = Path(__file__).resolve().parents[1]
    sources = [Path(__file__), Path(__file__).with_name("master_fp32_kernel.py"),
               Path(__file__).with_name("master_fp32_build.py")]
    sources += [package / (name + ".py") for name in (
        "master_codec", "master_kernels", "master_reference", "master_build", "delayed_scaling", "validate", "hardware")]
    snapshots = output / "sources"
    snapshots.mkdir()
    for path in sources:
        (snapshots / path.name).write_bytes(path.read_bytes())
    report = {"complete": False, "hostname": socket.gethostname(),
              "args": dict(vars(args), output=str(output)),
              "scope": "same-card local update+HiF8 publication; BF16/dynamic changes are explicit exploratory controls",
              "source_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}}
    context = None
    try:
        from ..validate import NpuCalls
        context = NpuCalls(args.physical_card, output, args.wait_timeout)
        report["metadata"] = context.metadata
        exercise(context, args, report)
        report["complete"] = True
    except BaseException:
        report["error"] = traceback.format_exc()
        raise
    finally:
        if context:
            context.close()
            report.update(counts=dict(context.counts), monitors=context.monitors, interference_detected=context.dirty,
                flush_call_pairs_equal=all(value == context.counts.get(name[:-6] + ":call", 0)
                    for name, value in context.counts.items() if name.endswith(":flush")))
            if context.dirty or not report["flush_call_pairs_equal"]:
                report["complete"] = False
        (output / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not report["complete"]:
        raise SystemExit("INVALID_MASTER_COMPARISON")
    print("MASTER_COMPARE_COMPLETE_NOT_WHOLE_NETWORK_ACCEPTANCE", output, flush=True)


if __name__ == "__main__":
    main()
