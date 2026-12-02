"""Compare 1118 native quantization with the previous and corrected producers on 950PR."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics

from check_1118 import load_reference

BETA = 0.95
GROUP = 128
M = 224.0


def verify(ctx, args, report):
    import torch
    import torch_npu
    from hif8_muon_dropin.experimental.code256_native_quant import (
        Code256NativeQuantProducer, encode_native_momentum,
    )
    from hif8_muon_dropin.experimental.code256_producer import Code256Producer

    device = torch.device("npu:0")
    torch.npu.manual_seed(20261120)
    reference = load_reference(args.reference, "code256_int32")
    table = ctx.call("initial:1118_table", lambda: reference.code_table_for(device))
    old = Code256Producer(args.previous, device=device, table=table)
    fixed = Code256NativeQuantProducer(args.fixed, device=device, table=table)
    report["builds"] = {"previous": old.record, "fixed": fixed.record}

    def direct_encode(cube, target=M):
        return torch_npu.npu_dynamic_quant(
            cube, dst_type=torch_npu.hifloat8, quant_mode="pertoken", dst_type_max=target,
        )

    def expected(q, scale, g, beta):
        buf = reference.inverse_codes(q, scale, g.shape, 3.0)
        buf.mul_(beta).add_(g)
        ns = g.add(buf, alpha=beta).bfloat16()
        cube = reference.forward(buf.reshape_as(q), 3.0).bfloat16()
        new_q, new_scale = direct_encode(cube)
        return new_q, new_scale.reshape_as(scale), ns, cube

    def dtype_view(t):
        selected = {torch.uint8: torch.uint8, torch.float32: torch.int32, torch.bfloat16: torch.int16}
        return t.view(selected[t.dtype])

    def equal_bit(a, b):
        return a.shape == b.shape and a.dtype == b.dtype and torch.equal(dtype_view(a), dtype_view(b))

    def status(actual, desired):
        q, s, ns = actual
        eq, es, ens = desired[:3]
        qdiff = (q != eq).to(torch.int32).sum(1)
        sd = dtype_view(s).reshape(-1) != dtype_view(es).reshape(-1)
        nd = (dtype_view(ns).reshape_as(q) != dtype_view(ens).reshape_as(q)).to(torch.int32).sum(1)
        bad_q = ((q == 0x80) | (q == 0x6f) | (q == 0xef)).to(torch.int32).sum(1)
        bad_s = ~torch.isfinite(s.reshape(-1))
        bad_ns = ~torch.isfinite(ns.reshape_as(q))
        bad_ns_count = bad_ns.to(torch.int32).sum(1)
        return torch.stack((qdiff, sd, nd, bad_q, bad_s, bad_ns_count), dim=1).cpu().tolist()

    def raw_cube(q, s, grad):
        cubed = torch.empty_like(q, dtype=torch.bfloat16)
        out = torch.empty_like(grad, dtype=torch.bfloat16)
        roots = s.view(1, -1).pow(1.0 / 3.0)
        fixed._prequant_into(q, grad, roots, cubed, out, BETA, torch.npu.current_stream(device))
        return cubed, out

    powers = list(range(-49, -36))
    peaks = torch.tensor([2.0**power for power in powers] + [1e-12, 1e-36, 0.0],
                         device=device, dtype=torch.float32).view(-1, 1)
    columns = (torch.arange(GROUP, device=device, dtype=torch.int32).float() - 64.0) / 64.0
    columns[48:56].zero_()
    gradients = (peaks * columns).contiguous()
    grads_zero = torch.zeros_like(gradients)
    q0 = torch.zeros(gradients.shape, device=device, dtype=torch.uint8)
    s0 = torch.zeros(q0.shape[0], device=device, dtype=torch.float32)
    oq, os = q0.clone(), s0.clone()
    fq, fs = q0.clone(), s0.clone()
    first = ctx.call("small:first_reference", lambda: expected(q0, s0, gradients, BETA))
    first_old_ns = ctx.call("small:first_old", lambda: old.update_(oq, os, gradients, beta=BETA))
    first_fixed_ns = ctx.call("small:first_fixed", lambda: fixed.update_(fq, fs, gradients, beta=BETA))
    cubes, cubes_ns = ctx.call("small:cube", lambda: raw_cube(q0, s0, gradients))
    report["small_cube_bitwise"] = ctx.call("small:cube_compare", lambda: {
        "cube_bf16": equal_bit(cubes, first[3]), "ns_bf16": equal_bit(cubes_ns, first[2]),
    })
    old_status = ctx.call("small:first_old_bits", lambda: status((oq, os, first_old_ns), first))
    fixed_status = ctx.call("small:first_fixed_bits", lambda: status((fq, fs, first_fixed_ns), first))
    ref_status = ctx.call("small:first_ref_bits", lambda: status(first[:3], first))
    af = ctx.call("small:scale_values", lambda: {
        "native": first[1].cpu().tolist(), "previous": os.cpu().tolist(),
        "cube_peak": first[3].float().abs().amax(1).cpu().tolist(),
        "previous_nan_codes": (oq == 0x80).to(torch.int32).sum(1).cpu().tolist(),
    })
    second = ctx.call("small:next_reference", lambda: expected(first[0], first[1], grads_zero, BETA))
    after_old_ns = ctx.call("small:next_old", lambda: old.update_(oq, os, grads_zero, beta=BETA))
    after_fixed_ns = ctx.call("small:next_fixed", lambda: fixed.update_(fq, fs, grads_zero, beta=BETA))
    old_second = ctx.call("small:next_old_bits", lambda: status((oq, os, after_old_ns), second))
    fixed_second = ctx.call("small:next_fixed_bits", lambda: status((fq, fs, after_fixed_ns), second))
    ref_second = ctx.call("small:next_ref_bits", lambda: status(second[:3], second))
    ns_nans = ctx.call("small:next_old_nan", lambda: torch.isnan(after_old_ns.float()).to(torch.int32).sum(1).cpu().tolist())

    labels = ["2^" + str(power) for power in powers] + ["raw_1e-12", "raw_1e-36", "zero"]
    keys = ("q_bit_mismatches", "scale_bit_mismatch", "ns_bit_mismatches",
            "invalid_codes", "invalid_scales", "invalid_ns")
    report["small_value_cases"] = []
    for i, label in enumerate(labels):
        row = dict(raw_momentum_peak=label, bf16_cube_peak=af["cube_peak"][i],
                   native_scale=af["native"][i], previous_scale=af["previous"][i],
                   previous_nan_codes=af["previous_nan_codes"][i], previous_next_ns_nans=ns_nans[i])
        for name, items in (
            ("previous", old_status), ("fixed", fixed_status), ("native", ref_status),
            ("previous_next", old_second), ("fixed_next", fixed_second), ("native_next", ref_second),
        ):
            row[name] = dict(zip(keys, items[i]))
        report["small_value_cases"].append(row)
        print("SMALL", json.dumps(row), flush=True)
        assert fixed_status[i] == ref_status[i] and fixed_second[i] == ref_second[i]
    assert all(report["small_cube_bitwise"].values())

    def fallback_inputs():
        return torch.randn(129, dtype=torch.float32, device=device).mul_(0.02)

    tail = fallback_inputs()
    tail_native = ctx.call("fallback:native", lambda: reference.quant_dequant(
        tail, group_size=GROUP, dst_type_max=M, return_encoded=True)[1:])
    tail_encode = ctx.call("fallback:helper", lambda: encode_native_momentum(tail))
    report["fallback_tail"] = ctx.call("fallback:compare", lambda: all(
        equal_bit(a, b) for a, b in zip(tail_native, tail_encode)))
    assert report["fallback_tail"]

    report["trajectory"] = []
    dims = (16, 72, 128)
    base = [ctx.call("batch:init", lambda r=r: encode_native_momentum(
        torch.randn((r, GROUP), dtype=torch.float32, device=device) * 0.02)) for r in dims]
    initial_q, initial_s = base[0]
    initial_q[0].zero_()
    initial_s[0].zero_()
    native_state = [(q.clone(), s.clone()) for q, s in base]
    fused_state = [(q.clone(), s.clone()) for q, s in base]
    addresses = [(q.data_ptr(), s.data_ptr()) for q, s in fused_state]
    for step in range(1, 65):
        gs = [torch.randn((r, GROUP), dtype=torch.float32, device=device) * 0.015 for r in dims]
        gs[0][0].copy_(gradients[9])
        betas = (.90, BETA, .98)
        native = ctx.call("batch:reference", lambda: [
            expected(q, s, g, b) for (q, s), g, b in zip(native_state, gs, betas)
        ])
        candidate = ctx.call("batch:fused", lambda: fixed.update_many_([
            (q, s, g, b) for (q, s), g, b in zip(fused_state, gs, betas)
        ]))
        match = ctx.call("batch:compare", lambda: all(
            equal_bit(a, b)
            for (q, s), ns, ref in zip(fused_state, candidate, native)
            for a, b in zip((q, s, ns), ref[:3])
        ))
        assert match and addresses == [(q.data_ptr(), s.data_ptr()) for q, s in fused_state], step
        native_state = [(q, s) for q, s, _, _ in native]
        report["trajectory"].append({"step": step, "bitwise": match})
    print("TRAJECTORY", len(report["trajectory"]), flush=True)

    if args.split:
        from hif8_muon_dropin.experimental.gamma3_code256 import Code256QDQ
        split = Code256QDQ(args.split, device=device)
        report["split"] = []
        for n, width, target in ((129, 128, 224.0), (257, 128, 15.0), (513, 512, 224.0)):
            x = gradients[9].repeat((n + GROUP - 1) // GROUP)[:n].clone()
            opts = dict(group_size=width, dst_type_max=target, return_encoded=True)
            a = ctx.call("split:reference", lambda: reference.quant_dequant(x, **opts))
            b = ctx.call("split:corrected", lambda: reference.quant_dequant(x, codec=split, **opts))
            match = ctx.call("split:compare", lambda: all(equal_bit(i, j) for i, j in zip(a, b)))
            assert match
            grouped = torch.nn.functional.pad(x, (0, (-x.numel()) % width)).view(-1, width)
            q, scale, restored = ctx.call("split:legacy_option", lambda: split.quantize(
                grouped, table, dst_type_max=target, reconstruct_in_kernel=True))
            restored_match = ctx.call("split:legacy_option_bits", lambda: all(
                equal_bit(i, j) for i, j in zip(a, (restored.reshape(-1)[:n], q, scale))))
            assert restored_match
            report["split"].append(dict(width=width, numel=n, m=target, bitwise=match))
        print("SPLIT", json.dumps(report["split"]), flush=True)

    if not args.samples:
        return
    report["timing"] = []
    for n in (65536, 1048576):
        x = torch.randn((n // GROUP, GROUP), dtype=torch.float32, device=device) * 0.02
        g = torch.randn_like(x) * 0.015
        q, s = ctx.call("time:init", lambda: encode_native_momentum(x))
        wq, ws = q.clone(), s.clone()

        def nf():
            nq, nscale, ns, _ = expected(wq, ws, g, BETA)
            wq.copy_(nq)
            ws.copy_(nscale)
            return ns

        arms = {"native": nf, "corrected": lambda: fixed.update_(wq, ws, g, beta=BETA)}
        data = {k: [] for k in arms}
        for it in range(args.samples + 4):
            names = tuple(arms)
            for name in names if it % 2 == 0 else names[::-1]:
                wq.copy_(q)
                ws.copy_(s)
                _, us = ctx.call("time:" + name, arms[name], timed=True)
                if it >= 4:
                    data[name].append(us)
        row = {"numel": n, "p50_us": {k: statistics.median(v) for k, v in data.items()},
               "samples_us": data}
        print("TIMING", json.dumps(row["p50_us"]), flush=True)
        report["timing"].append(row)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("reference", "previous", "fixed", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--split", type=Path)
    p.add_argument("--physical-card", type=int, required=True)
    p.add_argument("--samples", type=int, default=0)
    args = p.parse_args()
    if args.physical_card <= 0:
        p.error("use a nonzero physical card on 950-238")
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.update(ASCEND_RT_VISIBLE_DEVICES=str(args.physical_card), ASCEND_DEVICE_ID="0")
    import torch
    from hif8_muon_dropin.validate import NpuCalls
    report = {
        "complete": False, "group_size": GROUP, "dst_type_max": M,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "reference_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
    }
    ctx = NpuCalls(args.physical_card, args.output, 3)
    try:
        report["metadata"] = ctx.metadata
        with torch.no_grad():
            verify(ctx, args, report)
        report["complete"] = True
    finally:
        ctx.close()
        report["counts"] = dict(ctx.counts)
        report["interference"] = ctx.dirty
        report["complete"] = report["complete"] and not ctx.dirty
        report["monitor"] = [{k: v for k, v in row.items() if k != "raw"} for row in ctx.monitors]
        (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    if not report["complete"]:
        raise RuntimeError("discard incomplete or interfered run")


if __name__ == "__main__":
    main()
