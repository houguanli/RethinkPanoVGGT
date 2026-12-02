"""Check the original 1118 companding recipe against two Code256 fusions."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback

GROUP = 128
BETA = 0.95


def load_reference(path, mode):
    old_mode = os.environ.get("MUON_COMPANDING_IMPL")
    os.environ["MUON_COMPANDING_IMPL"] = mode
    try:
        spec = importlib.util.spec_from_file_location("companding_1118_" + mode, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assert module.implementation() == mode
    finally:
        if old_mode is None:
            del os.environ["MUON_COMPANDING_IMPL"]
        else:
            os.environ["MUON_COMPANDING_IMPL"] = old_mode
    return module


def verify(ctx, args, report):
    import torch
    import torch_npu
    from hif8_muon_dropin.experimental.code256_producer import Code256Producer
    from hif8_muon_dropin.experimental.gamma3_code256 import Code256QDQ

    device = torch.device("npu:0")
    torch.npu.manual_seed(20261119)
    torch_npu.npu.manual_seed(20261119)
    ref = load_reference(args.reference, "code256_int32")
    legacy = load_reference(args.reference, "cube_lut")
    split = Code256QDQ(args.split_build, device=device)

    def bit_view(x):
        dtype = {torch.float32: torch.int32, torch.bfloat16: torch.int16,
                 torch.uint8: torch.uint8}[x.dtype]
        return x.contiguous().view(dtype).reshape(-1)

    def differences(actual, expected):
        names, counts = [], []
        for name, found in actual.items():
            wanted = expected[name]
            assert found.dtype == wanted.dtype and found.numel() == wanted.numel()
            names.append(name)
            counts.append((bit_view(found) != bit_view(wanted)).to(torch.int32).sum())
        return dict(zip(names, torch.stack(counts).cpu().tolist()))

    def unit_decode(width):
        q = torch.arange(256, dtype=torch.int32, device=device).to(torch.uint8).view(-1, width)
        one = torch.ones(q.shape[0], dtype=torch.float32, device=device)
        return torch_npu.npu_anti_quant(q, one, dst_dtype=torch.bfloat16).flatten()

    def pangu_tables():
        old_values = unit_decode(256)
        values = old_values.float()
        roots = values.sign() * values.abs().pow(1.0 / 3.0)
        return old_values, roots.contiguous()

    table = ctx.call("table:1118", lambda: ref.code_table_for(device))
    old_values, pangu_table = ctx.call("table:pangu", pangu_tables)
    values = ctx.call("table:unit_decode_128", lambda: unit_decode(GROUP))

    def table_metrics():
        finite = torch.isfinite(table) & torch.isfinite(pangu_table)
        changed = bit_view(table) != bit_view(pangu_table)
        delta = (table - pangu_table).abs().masked_fill(~finite, 0.0)
        ulps = (bit_view(table) - bit_view(pangu_table)).masked_fill(~finite, 0).abs()
        return {
            "unit_decode_bit_mismatches": differences({"decode": values}, {"decode": old_values})["decode"],
            "table_bit_mismatches": int(changed.to(torch.int32).sum().item()),
            "finite_table_bit_mismatches": int((changed & finite).to(torch.int32).sum().item()),
            "finite_max_abs": float(delta.max().item()),
            "finite_max_ulp": int(ulps.max().item()),
            "differing_code_bytes": [i for i, diff in enumerate(changed.cpu().tolist()) if diff],
        }

    report["table"] = ctx.call("table:compare", table_metrics)
    print("TABLE", json.dumps(report["table"]), flush=True)
    producer_1118 = Code256Producer(args.producer_build, device=device, table=table)
    producer_pangu = Code256Producer(args.producer_build, device=device, table=pangu_table)
    report["builds"] = {"split": split.record, "producer": producer_1118.record}

    def result(module, x, target, codec=None):
        arguments = {} if target == 15.0 else {"dst_type_max": target}
        restored, q, scale = module.quant_dequant(
            x, group_size=GROUP, codec=codec, return_encoded=True, **arguments)
        return {"q": q, "scale_fp32": scale, "restored_fp32": restored}

    def build_midpoints(target):
        positive = values[:128].float()
        mid = (positive[:-1] + positive[1:]) * 0.5
        mid = mid.masked_fill((mid <= 0.0) | (mid >= target) | ~torch.isfinite(mid), 0.0)
        roots = (mid / target).pow(1.0 / 3.0)
        bits = roots.view(torch.int32)
        x = torch.ones((roots.numel(), GROUP), device=device)
        for column, shift in enumerate((-3, -2, -1, 0, 1, 2, 3)):
            xx = (bits + shift).view(torch.float32).masked_fill(roots == 0.0, 0.0)
            x[:, 2 * column + 1] = xx
            x[:, 2 * column + 2] = -xx
        return x

    def inspect_case(name, x, target, compare_cube):
        expected = ctx.call("qdq:1118_native", lambda: result(ref, x, target))
        actual = ctx.call("qdq:1118_split", lambda: result(ref, x, target, split))
        counts = ctx.call("qdq:comparison", lambda: differences(actual, expected))
        row = {"name": name, "numel": x.numel(), "dtype": str(x.dtype), "target": target,
               "split_bit_mismatches": counts}
        if compare_cube:
            cube = ctx.call("qdq:1118_cube_lut", lambda: result(legacy, x, target))
            row["cube_lut_bit_mismatches_vs_code256"] = ctx.call(
                "qdq:cube_lut_vs_code256", lambda: differences(cube, expected))
        report["qdq"].append(row)
        print("QDQ", json.dumps(row), flush=True)

    signal = torch.randn((512, GROUP), dtype=torch.float32, device=device).mul_(0.02)
    signal[0].zero_()
    signal[1].mul_(1e-7)
    signal[2].mul_(100)
    signal[3].mul_(0.001)
    signal[4].fill_(-0.0)
    report["qdq"] = []
    for target in (15.0, 224.0):
        inspect_case("mixed", signal, target, True)
        inspect_case("tail_bf16", signal[1:].flatten()[:32831].bfloat16(), target, True)
        inspect_case("single_tail", signal[2:3].flatten()[:65], target, False)
        inspect_case("midpoints", build_midpoints(target), target, False)
        large = torch.randn((8192, GROUP), dtype=torch.float32, device=device).mul_(0.02)
        inspect_case("random_1m", large, target, False)

    def run_native(q, scale, gradient):
        momentum = ref.inverse_codes(q, scale, gradient.shape, 3.0)
        momentum.mul_(BETA).add_(gradient)
        ns = gradient.add(momentum, alpha=BETA).bfloat16()
        _, new_q, new_scale = ref.quant_dequant(
            momentum, group_size=GROUP, dst_type_max=224.0, return_encoded=True)
        return {"q": new_q, "scale_fp32": new_scale, "ns_bf16": ns}

    def run_producer(producer, state, gradient):
        q = state["q"]
        scale = state["scale_fp32"]
        ns = producer.update_(q, scale, gradient, beta=BETA)
        return {"q": q, "scale_fp32": scale, "ns_bf16": ns}

    initial = ctx.call("momentum:initial", lambda: result(ref, signal, 224.0))
    reference = initial
    first = {k: initial[k].clone() for k in ("q", "scale_fp32")}
    second = {k: initial[k].clone() for k in ("q", "scale_fp32")}
    report["trajectory"] = []
    for step in range(1, args.steps + 1):
        grad = torch.randn_like(signal).mul_(0.015)
        reference = ctx.call("momentum:1118_native", lambda: run_native(
            reference["q"], reference["scale_fp32"], grad))
        first = ctx.call("momentum:1118_producer", lambda: run_producer(
            producer_1118, first, grad))
        second = ctx.call("momentum:pangu_producer", lambda: run_producer(
            producer_pangu, second, grad))
        a, b = ctx.call("momentum:comparison", lambda: (
            differences(first, reference), differences(second, reference)))
        row = {"step": step, "1118_table": a, "pangu_table": b}
        report["trajectory"].append(row)
        if step <= 3 or step % 20 == 0 or step == args.steps:
            print("MOMENTUM", json.dumps(row), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--split-build", type=Path, required=True)
    p.add_argument("--producer-build", type=Path, required=True)
    p.add_argument("--physical-card", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=100)
    args = p.parse_args()
    if args.physical_card <= 0 or args.steps <= 0:
        p.error("expected a nonzero physical card and a positive step count")
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(args.physical_card)
    os.environ["ASCEND_DEVICE_ID"] = "0"

    import torch
    from hif8_muon_dropin.validate import NpuCalls

    report = {
        "reference_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "group_size": GROUP, "beta": BETA, "gamma": 3.0, "complete": False,
    }
    ctx = None
    try:
        ctx = NpuCalls(args.physical_card, args.output, 3)
        report["metadata"] = ctx.metadata
        with torch.no_grad():
            verify(ctx, args, report)
        report["complete"] = True
    except Exception:
        report["error"] = traceback.format_exc()
        raise
    finally:
        if ctx is not None:
            ctx.close()
            report["counts"] = dict(ctx.counts)
            report["interference"] = ctx.dirty
            report["monitor"] = [{k: v for k, v in m.items() if k != "raw"} for m in ctx.monitors]
            report["complete"] = report["complete"] and not ctx.dirty
        (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    if not report["complete"]:
        sys.exit("discard an incomplete or interfered run")


if __name__ == "__main__":
    main()
