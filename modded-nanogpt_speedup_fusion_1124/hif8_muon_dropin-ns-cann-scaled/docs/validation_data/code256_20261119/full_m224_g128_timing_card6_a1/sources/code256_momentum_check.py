"""Same-state full momentum comparison; NS/HCCL/training are outside scope."""

import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import time
import traceback


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(context, args, report):
    import torch
    import torch_npu

    torch.npu.manual_seed(20261119)
    device = torch.device("npu:0")
    producer_module = load(args.producer_source, "hif8_muon_dropin.experimental.full_code256_under_test")
    split_module = load(args.split_source, "hif8_muon_dropin.experimental.split_code256_under_test")
    split = split_module.Code256QDQ(args.split_build, device=device)
    legacy_module = load(args.legacy_source, "hif8_muon_dropin.experimental.legacy_gamma3_under_test")

    def initialize_table():
        codes = torch.arange(256, dtype=torch.int32, device=device).to(torch.uint8).reshape(1, 256)
        unit = torch.ones(1, dtype=torch.float32, device=device)
        decoded = torch_npu.npu_anti_quant(codes, unit, dst_dtype=torch.bfloat16,
                                          src_dtype=torch_npu.hifloat8).float().flatten()
        return (decoded.sign() * decoded.abs().pow(1. / 3.)).contiguous()

    table = context.call("table:initialize", initialize_table)
    report["table"] = {"initializations": 1, "root_compute": "NPU FP32", "entries": 256}
    report["builds"] = {"split": split.record}
    report["accuracy"], report["continuous"], report["timing"] = [], [], []
    beta = args.beta

    def encode(values):
        return torch_npu.npu_dynamic_quant((values * values * values).bfloat16(),
            dst_type=torch_npu.hifloat8, quant_mode="pertoken", dst_type_max=args.target)

    def decode(codes, scales):
        result = torch.index_select(table, 0, codes.reshape(-1).to(torch.int32)).reshape_as(codes)
        result.mul_(scales.reshape(-1, 1).pow(1. / 3.))
        return result

    def eager_step(codes, scales, gradient, fused_codec=False):
        momentum = split.dequantize(codes, scales, table) if fused_codec else decode(codes, scales)
        momentum.mul_(beta).add_(gradient)
        ns = gradient.add(momentum, alpha=beta).bfloat16()
        if fused_codec:
            qnew, snew, _ = split.quantize(momentum, table, dst_type_max=args.target,
                                            reconstruct_in_kernel=False)
        else:
            qnew, snew = encode(momentum)
        codes.copy_(qnew)
        scales.copy_(snew.reshape_as(scales))
        return ns

    def metrics(reference, candidate):
        qref, sref, nref = reference
        q, s, ns = candidate
        delta = ns.float() - nref.float()
        return {"q_equal": bool(torch.equal(q, qref)),
                "scale_bits_equal": bool(torch.equal(s.view(torch.int32), sref.view(torch.int32))),
                "ns_bits_equal": bool(torch.equal(ns.view(torch.int16), nref.view(torch.int16))),
                "finite": bool(torch.isfinite(ns).all().item()),
                "ns_relative_l2": float((delta.norm() / (nref.float().norm() + 1e-30)).item()),
                "ns_max_abs": float(delta.abs().max().item())}

    def assert_metrics(row):
        if not all(row[key] for key in ("q_equal", "scale_bits_equal", "ns_bits_equal", "finite")):
            raise AssertionError("Code256 full momentum changed q, scale or BF16 NS input: " + str(row))

    for group in args.groups:
        full = producer_module.Code256Momentum(args.build, table, device=device,
                                               group_size=group, dst_type_max=args.target)
        legacy = legacy_module.Gamma3Momentum(args.legacy_build, args.legacy_helper,
                                               device=device, group_size=group, m=args.target)
        report["builds"]["full"] = full.record
        report["builds"]["legacy"] = legacy.report

        for amplitude in (0., 1e-7, 1., 32.):
            edge_values = torch.randn((257, group), dtype=torch.float32, device=device) * amplitude
            edge_gradient = torch.randn_like(edge_values) * amplitude
            edge_values[0].zero_()
            edge_gradient[0].zero_()
            qe, se = context.call("edge:seed", lambda: encode(edge_values))
            qf, sf = qe.clone(), se.clone()
            ne = context.call("edge:native", lambda: eager_step(qe, se, edge_gradient))
            nf = context.call("edge:full", lambda: full.update_(qf, sf, edge_gradient, beta=beta))
            checked = context.call("edge:compare", lambda: metrics((qe, se, ne), (qf, sf, nf)))
            row = {"group_size": group, "amplitude": amplitude, "arm": "full_code256_edge", **checked}
            report["accuracy"].append(row)
            print("CODE256_MOMENTUM_EDGE", json.dumps(row), flush=True)
            assert_metrics(checked)

        def legacy_reference(codes, scales, gradient):
            transformed = torch_npu.npu_anti_quant(codes, scales.reshape(-1),
                dst_dtype=torch.bfloat16, src_dtype=torch_npu.hifloat8)
            momentum = legacy.helper.inverse(transformed, 3.)
            momentum.mul_(beta).add_(gradient)
            ns = gradient.add(momentum, alpha=beta).bfloat16()
            qnew, snew = encode(momentum)
            codes.copy_(qnew)
            scales.copy_(snew.reshape_as(scales))
            return ns

        for count in sorted(set([group * 257, *args.numels])):
            if count % group:
                raise ValueError("complete groups required")
            shape = (count // group, group)
            initial = torch.randn(shape, dtype=torch.float32, device=device) * .02
            gradient = torch.randn_like(initial) * .01
            initial[0].zero_()
            gradient[0].zero_()
            seed_q, seed_s = context.call("accuracy:seed", lambda: encode(initial))
            state = [(seed_q.clone(), seed_s.clone()) for index in range(5)]
            reference_ns = context.call("accuracy:native_code256", lambda: eager_step(*state[0], gradient))
            split_ns = context.call("accuracy:split_code256", lambda: eager_step(*state[1], gradient, True))
            full_ns = context.call("accuracy:full_code256", lambda: full.update_(*state[2], gradient, beta=beta))
            legacy_ns = context.call("accuracy:legacy_fused", lambda: legacy.update_(*state[3], gradient, beta=beta))
            legacy_ref_ns = context.call("accuracy:legacy_native", lambda: legacy_reference(*state[4], gradient))
            for label, candidate_state, ns in (("split_code256", state[1], split_ns),
                                               ("full_code256", state[2], full_ns)):
                checked = context.call("accuracy:compare", lambda: metrics(
                    (*state[0], reference_ns), (*candidate_state, ns)))
                row = {"numel": count, "group_size": group, "arm": label, **checked}
                report["accuracy"].append(row)
                print("CODE256_MOMENTUM_ACCURACY", json.dumps(row), flush=True)
                assert_metrics(checked)
            checked = context.call("accuracy:legacy_compare", lambda: metrics(
                (*state[4], legacy_ref_ns), (*state[3], legacy_ns)))
            report["accuracy"].append({"numel": count, "group_size": group,
                "arm": "legacy_fusion_vs_its_own_native_cube_lut", **checked})
            assert_metrics(checked)

            if count == group * 257 and args.steps:
                qr, sr = seed_q.clone(), seed_s.clone()
                qf, sf = seed_q.clone(), seed_s.clone()
                for step in range(1, args.steps + 1):
                    current_gradient = gradient * (math.cos(step * .07) + .25 * math.sin(step * .013))
                    nr = context.call("continuous:native", lambda: eager_step(qr, sr, current_gradient))
                    nf = context.call("continuous:full", lambda: full.update_(qf, sf, current_gradient, beta=beta))
                    if step <= 3 or step % 50 == 0 or step == args.steps:
                        checked = context.call("continuous:compare", lambda: metrics((qr, sr, nr), (qf, sf, nf)))
                        row = {"group_size": group, "step": step, **checked}
                        report["continuous"].append(row)
                        print("CODE256_MOMENTUM_CONTINUOUS", json.dumps(row), flush=True)
                        assert_metrics(checked)
            if count not in args.numels:
                continue
            del state, reference_ns, split_ns, full_ns, legacy_ns, legacy_ref_ns
            q, scales = seed_q.clone(), seed_s.clone()
            fp32_seed = context.call("timing:fp32_seed_decode", lambda: decode(seed_q, seed_s))
            fp32_state = fp32_seed.clone()
            ns_out = torch.empty_like(gradient, dtype=torch.bfloat16)

            def fp32_step():
                stream = torch.npu.current_stream(device)
                for tensor in (fp32_state, gradient, ns_out):
                    tensor.record_stream(stream)
                legacy.module.momentum_easyasc_fp32_producer_queued(
                    fp32_state.reshape(-1, 128), gradient.reshape(-1, 128), fp32_state.reshape(-1, 128),
                    ns_out.reshape(-1, 128), count // 128, beta)
                return ns_out

            arms = {
                "native_code256_eager_momentum": lambda: eager_step(q, scales, gradient),
                "split_fused_code256_eager_momentum_cached_codec": lambda: eager_step(q, scales, gradient, True),
                "full_fused_code256_including_torch_scale_root": lambda: full.update_(q, scales, gradient, beta=beta, out=ns_out),
                "legacy_cube_lut_full_fusion_different_decoder": lambda: legacy.update_(q, scales, gradient, beta=beta, out=ns_out),
                "fp32_full_momentum_fusion": fp32_step,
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
                samples, walls = defaultdict(list), defaultdict(list)
                order = list(arms)
                if round_id % 2:
                    order.reverse()
                for sample in range(args.warmup + args.samples):
                    offset = sample % len(order)
                    for arm in order[offset:] + order[:offset]:
                        # Restore inputs before eviction; all state writeback is timed.
                        if arm == "fp32_full_momentum_fusion":
                            fp32_state.copy_(fp32_seed)
                        else:
                            q.copy_(seed_q)
                            scales.copy_(seed_s)
                        elapsed, wall = context.call("timing:" + arm, lambda: measure(arms[arm]))
                        if sample >= args.warmup:
                            samples[arm].append(elapsed)
                            walls[arm].append(wall)
                    if sample % 10 == 0:
                        print("CODE256_MOMENTUM_PROGRESS", group, count, round_id, sample, flush=True)
                for arm in arms:
                    row = {"numel": count, "group_size": group, "target": args.target, "round": round_id,
                           "arm": arm, "samples_us": samples[arm], "host_wall_samples_us": walls[arm],
                           "mean_us": statistics.mean(samples[arm]), "host_wall_mean_us": statistics.mean(walls[arm])}
                    report["timing"].append(row)
                    print("CODE256_MOMENTUM_TIMING", group, count, arm, round_id, row["mean_us"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical-card", type=int, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--producer-source", type=Path, default=Path(__file__).with_name("code256_momentum.py"))
    parser.add_argument("--split-build", type=Path, required=True)
    parser.add_argument("--split-source", type=Path, required=True)
    parser.add_argument("--legacy-build", type=Path, required=True)
    parser.add_argument("--legacy-source", type=Path, required=True)
    parser.add_argument("--legacy-helper", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--groups", type=int, nargs="+", choices=(128, 512), default=[128])
    parser.add_argument("--numels", type=int, nargs="*", default=[65536, 1048576, 62914560, 125829120])
    parser.add_argument("--target", type=float, default=224.)
    parser.add_argument("--beta", type=float, default=.95)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--samples", type=int, default=31)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.physical_card <= 0 or args.steps < 0 or min(args.samples, args.rounds) <= 0:
        parser.error("use a nonzero physical card, nonnegative steps and positive sample counts")
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve())
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(args.physical_card)
    os.environ["ASCEND_DEVICE_ID"] = "0"
    from hif8_muon_dropin.validate import NpuCalls
    import hif8_muon_dropin.validate as validation

    sources = [Path(__file__), args.producer_source, args.producer_source.with_name("code256_momentum_kernel.py"),
               args.split_source, args.split_source.with_name("gamma3_code256_kernels.py"),
               args.legacy_source, args.legacy_helper, Path(validation.__file__)]
    snapshots = args.output / "sources"
    snapshots.mkdir()
    for path in sources:
        (snapshots / path.name).write_bytes(path.read_bytes())
    report = {"complete": False, "scope": "full local momentum producer; no NS/HCCL/backward/loss or A5 acceptance",
              "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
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
        raise SystemExit("INVALID_CODE256_MOMENTUM_CHECK")
    print("CODE256_MOMENTUM_COMPLETE_NOT_FULL_TRAINING", args.output, flush=True)


if __name__ == "__main__":
    main()
