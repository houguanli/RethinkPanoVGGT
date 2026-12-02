"""Check Muon entry points and the legacy cube_lut producer on the current NPU."""

import argparse
from functools import lru_cache
from importlib import import_module
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Dict, Tuple

from check_1118 import GROUP, BETA, load_reference


def verify(ctx, args, report):
    import torch
    import torch_npu
    from hif8_muon_dropin.experimental.gamma3_runtime import Gamma3Momentum

    torch.npu.manual_seed(20261120)
    device = torch.device("npu:0")
    ref = load_reference(args.reference, "code256_int32")
    cube = load_reference(args.reference, "cube_lut")
    sys.path.insert(0, str(args.reference.parent))
    reference_name = args.reference.stem
    os.environ.update(HIF8_MUON_STATE="1", HIF8_MUON_GROUP_SIZE="128",
                      HIF8_MUON_COMPANDING="1", HIF8_MUON_COMPANDING_GAMMA="3.0",
                      MUON_COMPANDING_IMPL="code256_int32", HIF8_MUON_FUSED_CODE256="0")
    os.environ.pop("HIF8_MUON_CODE256_REFERENCE_MODULE", None)
    os.environ.pop("HIF8_MUON_CODE256_PRODUCER_DIR", None)

    @lru_cache(maxsize=8)
    def pangu_table(selected):
        codes = torch.arange(256, device=selected, dtype=torch.int32).to(torch.uint8).view(1, 256)
        s = torch.ones(1, device=selected, dtype=torch.float32)
        values = torch_npu.npu_anti_quant(codes, s, dst_dtype=torch.bfloat16).float().view(256)
        return (values.sign() * values.abs().pow(1.0 / 3.0)).contiguous()

    def quantize_native(weight, group_size, *, companding, gamma):
        assert group_size == GROUP and companding and gamma == 3.0
        x = weight.reshape(-1)
        if x.numel() % GROUP:
            x = torch.nn.functional.pad(x, (0, GROUP - x.numel() % GROUP))
        x = x.view(-1, GROUP)
        q, s = torch_npu.npu_dynamic_quant((x * x * x).bfloat16(), dst_type=torch_npu.hifloat8,
                                            quant_mode="pertoken", dst_type_max=224.0)
        return q, s.reshape(-1)

    def quantize_1118(weight, group_size, *, companding, gamma):
        assert companding and gamma == 3.0
        _, q, scale = ref.quant_dequant(weight, group_size=group_size,
                                        dst_type_max=224.0, return_encoded=True)
        return q, scale.reshape(-1)

    def dequantize_pangu(q, scale, shape, *, companding, gamma):
        assert companding and gamma == 3.0
        x = pangu_table(q.device).index_select(0, q.view(-1).to(torch.int32)).view_as(q)
        x.mul_(scale.view(-1, 1).pow(1.0 / 3.0))
        return x.view(-1)[:math.prod(shape)].view(shape)

    def dequantize_1118(q, scale, shape, *, companding, gamma):
        assert companding
        return ref.inverse_codes(q, scale, shape, gamma)

    def load(path, q, dq):
        name = str(path)
        scope = dict(torch=torch, math=math, os=os, lru_cache=lru_cache, import_module=import_module,
                     Dict=Dict, Tuple=Tuple, dist=torch.distributed,
                     hif8_optimizer_state=SimpleNamespace(
                         HIF8_INPUT_WEIGHT_MAX=224.0, _code256_table=pangu_table),
                     quantize_hif8_momentum=q, dequantize_hif8_momentum=dq,
                     zeros_like_state=lambda g, _bf16: torch.zeros_like(g))
        exec(compile(path.read_bytes(), name, "exec"), scope)
        return scope["Muon"]

    def count(a, b):
        assert a.shape == b.shape and a.dtype == b.dtype
        kind = {torch.float32: torch.int32, torch.bfloat16: torch.int16, torch.uint8: torch.uint8}[a.dtype]
        return int((a.contiguous().view(kind) != b.contiguous().view(kind)).to(torch.int32).sum().item())

    previous_1118 = load(args.before, quantize_1118, dequantize_1118)
    previous_pangu = load(args.before, quantize_native, dequantize_pangu)
    current = load(args.after, quantize_native, dequantize_pangu)
    ctx.call("entry:table:pangu", lambda: pangu_table(device))
    ctx.call("entry:table:reference", lambda: ref.code_table_for(device))
    report["entry"] = []
    cases = [
        ("1118", (16, 128), 0, True),
        ("1118", (9, 128), 2, True),
        ("1118", (3, 43), 0, True),
        ("1118", (8, 128), 0, False),
        ("pangu", (16, 128), 0, True),
        ("pangu", (3, 43), 0, True),
    ]
    for recipe, shape, warmup, nesterov in cases:
        os.environ["HIF8_MUON_WARMUP_STEPS"] = str(warmup)
        p0 = torch.nn.Parameter(torch.zeros(shape, device=device))
        p1 = torch.nn.Parameter(torch.zeros_like(p0))
        os.environ.pop("HIF8_MUON_CODE256_PRODUCER_DIR", None)
        native_cls = previous_1118 if recipe == "1118" else previous_pangu
        old = native_cls([dict(params=[p0], use_muon=True, nesterov=nesterov)])
        os.environ["HIF8_MUON_CODE256_PRODUCER_DIR"] = str(args.producer_build)
        if recipe == "1118":
            os.environ["HIF8_MUON_CODE256_REFERENCE_MODULE"] = reference_name
        else:
            os.environ.pop("HIF8_MUON_CODE256_REFERENCE_MODULE", None)
        new = current([dict(params=[p1], use_muon=True, nesterov=nesterov)])
        previous_q = None
        maximum = {"q": 0, "scale_fp32": 0, "ns_bf16": 0, "warmup_fp32": 0}
        for _ in range(12):
            p0.grad = torch.randn_like(p0).mul_(0.015)
            p1.grad = p0.grad.clone()
            expected = ctx.call("entry:native", lambda: old._update_muon_momentum()["Full"][p0])
            actual = ctx.call("entry:patched", lambda: new._update_muon_momentum()["Full"][p1])
            a, b = old.state[p0], new.state[p1]
            assert a.keys() == b.keys()
            values = ctx.call("entry:compare", lambda: {
                "ns_bf16": count(expected, actual),
                **{key: count(a[state], b[state]) for key, state in (
                    ("q", "muon_buffer_q"), ("scale_fp32", "muon_buffer_scale"),
                    ("warmup_fp32", "muon_buffer")) if state in b},
            })
            for key, diff in values.items():
                maximum[key] = max(maximum[key], diff)
            if "muon_buffer_q" in b:
                address = b["muon_buffer_q"].data_ptr()
                assert previous_q is None or address == previous_q
                previous_q = address
        used = bool(new._code256_producers)
        assert used == (nesterov and math.prod(shape) % GROUP == 0)
        row = dict(recipe=recipe, shape=shape, warmup=warmup, nesterov=nesterov,
                   producer_used=used, max_bit_mismatches=maximum, steps=12)
        report["entry"].append(row)
        print("MUON", json.dumps(row), flush=True)

    report["cube_lut"] = []
    signal = torch.randn((512, GROUP), device=device).mul_(0.02)
    signal[0].zero_()
    signal[1].mul_(1e-7)
    signal[2].mul_(100)

    def run_cube_native(q, scale, grad, options):
        cubed = torch_npu.npu_anti_quant(q, scale.reshape(-1, 1),
                                        dst_dtype=torch.bfloat16, src_dtype=torch_npu.hifloat8)
        mom = cube.inverse(cubed, 3.0)
        mom.mul_(BETA).add_(grad)
        ns = grad.add(mom, alpha=BETA).bfloat16()
        _, new_q, new_s = cube.quant_dequant(mom, group_size=GROUP, return_encoded=True, **options)
        return new_q, new_s, ns

    for target in (15.0, 224.0):
        options = {} if target == 15.0 else {"dst_type_max": target}
        producer = Gamma3Momentum(args.cube_build, args.reference, device=device,
                                  group_size=GROUP, m=target)
        _, q, scale = ctx.call("cube:init", lambda: cube.quant_dequant(
            signal, group_size=GROUP, return_encoded=True, **options))
        work_q, work_s = q.clone(), scale.clone()
        maximum = [0, 0, 0]
        for _ in range(12):
            g = torch.randn_like(signal).mul_(0.015)
            q, scale, expected = ctx.call("cube:1118_native", lambda: run_cube_native(q, scale, g, options))
            actual = ctx.call("cube:producer", lambda: producer.update_(work_q, work_s, g, beta=BETA))
            delta = ctx.call("cube:compare", lambda: [count(work_q, q), count(work_s, scale),
                                                       count(actual, expected)])
            maximum = [max(a, b) for a, b in zip(maximum, delta)]
        row = dict(target=target, steps=12, numel=signal.numel(),
                   max_bit_mismatches=dict(zip(("q", "scale_fp32", "ns_bf16"), maximum)))
        report["cube_lut"].append(row)
        print("CUBE", json.dumps(row), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "producer-build", "cube-build", "before", "after", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--physical-card", type=int, required=True)
    args = p.parse_args()
    if args.physical_card <= 0:
        p.error("expected a nonzero physical card")
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.update(ASCEND_RT_VISIBLE_DEVICES=str(args.physical_card), ASCEND_DEVICE_ID="0")
    import torch
    from hif8_muon_dropin.validate import NpuCalls

    report = {name + "_sha256": hashlib.sha256(path.read_bytes()).hexdigest() for name, path in
              (("reference", args.reference), ("before", args.before), ("after", args.after),
               ("script", Path(__file__)))}
    report["complete"] = False
    ctx = NpuCalls(args.physical_card, args.output, 3)
    report["metadata"] = ctx.metadata
    try:
        with torch.no_grad():
            verify(ctx, args, report)
        report["complete"] = True
    finally:
        ctx.close()
        report["interference"] = ctx.dirty
        report["complete"] = report["complete"] and not ctx.dirty
        report["counts"] = dict(ctx.counts)
        report["monitor"] = [{k: v for k, v in m.items() if k != "raw"} for m in ctx.monitors]
        (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    if not report["complete"]:
        sys.exit("discard an incomplete or interfered run")


if __name__ == "__main__":
    main()
