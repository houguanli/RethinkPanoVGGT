"""Compare complete group128 Muon momentum updates using the same 1118 table."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import traceback

from check_1118 import BETA, GROUP, load_reference

TARGET = 224.0


def benchmark(ctx, args, report):
    import torch
    import torch_npu
    from hif8_muon_dropin.experimental.code256_producer import Code256Producer

    device = torch.device("npu:0")
    torch.npu.manual_seed(20261119)
    ref = load_reference(args.reference, "code256_int32")
    table = ctx.call("initial:1118_table", lambda: ref.code_table_for(device))
    producer = Code256Producer(args.producer_build, device=device, table=table)
    report["build"] = producer.record

    def encode(momentum):
        return torch_npu.npu_dynamic_quant(
            ref.forward(momentum, 3.0).bfloat16(), dst_type=torch_npu.hifloat8,
            quant_mode="pertoken", dst_type_max=TARGET,
        )

    def native(q, scale, gradient):
        momentum = ref.inverse_codes(q, scale, gradient.shape, 3.0)
        momentum.mul_(BETA).add_(gradient)
        ns = gradient.add(momentum, alpha=BETA).bfloat16()
        new_q, new_scale = encode(momentum)
        q.copy_(new_q)
        scale.copy_(new_scale.reshape_as(scale))
        return ns

    def fused(q, scale, gradient):
        return producer.update_(q, scale, gradient, beta=BETA)

    methods = {"native": native, "fused": fused}
    report["shapes"] = []

    for count in args.numels:
        shape = (count // GROUP, GROUP)
        initial = torch.randn(shape, dtype=torch.float32, device=device).mul_(0.02)
        gradient = torch.randn_like(initial).mul_(0.015)
        initial[0].zero_()
        gradient[0].zero_()
        q, scale = ctx.call("initial:encoding", lambda: encode(initial))
        del initial
        work_q, work_scale = torch.empty_like(q), torch.empty_like(scale)

        def reset():
            work_q.copy_(q)
            work_scale.copy_(scale)

        def call(name, label, timed=False):
            reset()
            return ctx.call(label + ":" + name, lambda: methods[name](work_q, work_scale, gradient),
                            timed=timed)

        expected_ns = call("native", "precision")
        expected_q = work_q.clone()
        expected_scale = work_scale.clone()
        actual_ns = call("fused", "precision")
        precision = ctx.call("precision:compare", lambda: {
            "q": torch.equal(work_q, expected_q),
            "scale_fp32": torch.equal(work_scale.view(torch.int32), expected_scale.view(torch.int32)),
            "ns_bf16": torch.equal(actual_ns.view(torch.int16), expected_ns.view(torch.int16)),
        })
        if not all(precision.values()):
            raise AssertionError(f"{count} elements differed: {precision}")
        del expected_ns, actual_ns, expected_q, expected_scale

        rows = []
        for round_index in range(args.rounds):
            timings = {key: [] for key in methods}
            for i in range(args.warmup + args.samples):
                order = tuple(methods)
                if (round_index + i) % 2:
                    order = order[::-1]
                for name in order:
                    _, elapsed = call(name, "timing", timed=True)
                    if not math.isfinite(elapsed) or elapsed <= 0:
                        raise RuntimeError("invalid NPU event time")
                    if i >= args.warmup:
                        timings[name].append(elapsed)
            rows.append(timings)
            print("TIMING", count, round_index, {
                name: round(statistics.median(times), 2) for name, times in timings.items()
            }, flush=True)

        summary = {}
        for name in methods:
            times = [value for row in rows for value in row[name]]
            summary[name] = {"p50_us": statistics.median(times), "mean_us": statistics.mean(times),
                             "p95_us": sorted(times)[math.ceil(len(times) * 0.95) - 1]}
        report["shapes"].append({"numel": count, "precision": precision, "rounds_us": rows,
                                 "summary": summary})
        print("SUMMARY", count, json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical-card", required=True, type=int)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--producer-build", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--numels", type=int, nargs="+", default=[65536, 1048576, 62914560, 125829120])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--samples", type=int, default=31)
    args = parser.parse_args()
    if (args.physical_card <= 0 or min(args.rounds, args.warmup, args.samples) <= 0
            or any(n <= 0 or n % GROUP for n in args.numels)):
        parser.error("expected a positive physical card, group128-aligned sizes and positive counts")
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.update(ASCEND_RT_VISIBLE_DEVICES=str(args.physical_card), ASCEND_DEVICE_ID="0")

    import torch
    from hif8_muon_dropin.validate import NpuCalls

    report = {
        "complete": False, "group_size": GROUP, "gamma": 3.0, "target_amax": TARGET, "beta": BETA,
        "reference_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "samples_per_round": args.samples, "warmup_per_round": args.warmup,
    }
    ctx = None
    try:
        ctx = NpuCalls(args.physical_card, args.output, 3)
        report["metadata"] = ctx.metadata
        with torch.no_grad():
            benchmark(ctx, args, report)
        report["complete"] = True
    except Exception:
        report["error"] = traceback.format_exc()
        raise
    finally:
        if ctx is not None:
            ctx.close()
            report["counts"] = dict(ctx.counts)
            report["interference"] = ctx.dirty
            report["monitor"] = [{k: v for k, v in row.items() if k != "raw"} for row in ctx.monitors]
            report["complete"] = report["complete"] and not ctx.dirty
        (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    if not report["complete"]:
        raise SystemExit("discard an incomplete or interfered run")


if __name__ == "__main__":
    main()
