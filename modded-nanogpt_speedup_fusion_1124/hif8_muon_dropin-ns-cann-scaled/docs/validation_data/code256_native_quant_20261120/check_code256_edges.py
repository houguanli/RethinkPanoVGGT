"""Reproduce 1118 Code256 corner cases on one physical 950PR."""
import argparse
import hashlib
import json
import math
import os
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Tuple

from check_1118 import load_reference

GROUP = 128
M = 224.0
BETA = 0.95


def check(ctx, args, report):
    import sys
    import torch
    import torch_npu
    from hif8_muon_dropin.experimental.code256_native_quant import (
        Code256NativeQuantProducer, encode_native_momentum,
    )

    device = torch.device("npu:0")
    torch.npu.manual_seed(21112026)
    reference = load_reference(args.reference, "code256_int32")
    table = ctx.call("setup:table", lambda: reference.code_table_for(device))
    producer = Code256NativeQuantProducer(args.build, device=device, table=table)
    report["build"] = producer.record
    finite = [i for i in range(256) if i not in (0x6f, 0x80, 0xef)]
    code_sequence = torch.tensor(finite * 2, dtype=torch.uint8, device=device)

    def quantize(values):
        return torch_npu.npu_dynamic_quant(
            values, dst_type=torch_npu.hifloat8, quant_mode="pertoken", dst_type_max=M,
        )

    def native(q, scale, grad, beta):
        buf = reference.inverse_codes(q, scale, grad.shape, 3.0)
        buf.mul_(beta).add_(grad)
        ns = grad.add(buf, alpha=beta).bfloat16()
        cube = reference.forward(buf.reshape_as(q), 3.0).bfloat16()
        encoded, scales = quantize(cube)
        return encoded, scales.reshape_as(scale), ns, cube

    def prequant(q, scale, grad, beta):
        roots = scale.view(1, -1).pow(1.0 / 3.0)
        cube = torch.empty_like(q, dtype=torch.bfloat16)
        ns = torch.empty(grad.shape, dtype=torch.bfloat16, device=device)
        producer._prequant_into(q, grad, roots, cube, ns, beta, torch.npu.current_stream())
        return cube, ns

    def view_bits(tensor):
        bit_dtype = {torch.float32: torch.int32, torch.bfloat16: torch.int16, torch.uint8: torch.uint8}
        return tensor.to("cpu").contiguous().view(bit_dtype[tensor.dtype])

    def diff(actual, expected):
        return [int((view_bits(a) != view_bits(b)).sum()) for a, b in zip(actual, expected)]

    def make(rows):
        grad = (torch.randn((rows, GROUP), device=device, dtype=torch.float32) * 0.02).contiguous()
        q, s = ctx.call("setup:encode", lambda: encode_native_momentum(grad))
        return q, s, grad

    def compare(label, q, s, g, beta=BETA, *, inspect_cube=False):
        a, b = q.clone(), s.clone()
        expected = ctx.call(label + ":native", lambda: native(q, s, g, beta))
        actual = ctx.call(label + ":custom", lambda: producer.update_(a, b, g, beta=beta))
        diffs = ctx.call(label + ":bits", lambda: diff((a, b, actual), expected[:3]))
        row = {"name": label, "rows": q.shape[0], "q": diffs[0], "scale": diffs[1], "ns": diffs[2],
               "native_nonfinite_q": int(((expected[0].cpu() == 0x80) |
                                           (expected[0].cpu() == 0x6f) |
                                           (expected[0].cpu() == 0xef)).sum()),
               "native_nonfinite_ns": int((~torch.isfinite(expected[2].float().cpu())).sum()),
               "native_nonfinite_scale": int((~torch.isfinite(expected[1].cpu())).sum())}
        if inspect_cube:
            cube, ns = ctx.call(label + ":raw_kernel", lambda: prequant(q, s, g, beta))
            row["cube"], row["raw_ns"] = ctx.call(label + ":raw_bits", lambda: diff(
                (cube, ns), (expected[3], expected[2])))
        report["cases"].append(row)
        print("CASE", json.dumps(row), flush=True)

    report["cases"] = []
    for rows in (1, 7, 8, 9, 31, 32, 33, 447, 448, 449, 1791, 1792, 1793):
        compare("tiling", *make(rows))

    g = torch.zeros((4, GROUP), dtype=torch.float32, device=device)
    g[1:, 1::2].fill_(-0.0)
    q = torch.zeros_like(g, dtype=torch.uint8)
    s = torch.zeros(g.shape[0], dtype=torch.float32, device=device)
    compare("signed_zero", q, s, g, inspect_cube=True)

    powers = [0.0, 2.0**-149, 2.0**-140, 2.0**-130, 2.0**-126, 2.0**-125, 2.0**-120]
    q = code_sequence.repeat(4)[:len(powers) * GROUP].reshape(-1, GROUP).clone()
    s = torch.tensor(powers, dtype=torch.float32, device=device)
    compare("scale_subnormals", q, s, torch.zeros(q.shape, dtype=torch.float32, device=device),
            inspect_cube=True)

    maxima = [1e12, 6.9e12, 7e12, 1e13, float("inf"), float("nan")]
    g = torch.tensor(maxima, device=device).view(-1, 1) * torch.linspace(-1, 1, GROUP, device=device)
    q = torch.zeros(g.shape, dtype=torch.uint8, device=device)
    s = torch.zeros(g.shape[0], device=device)
    compare("cube_overflow_and_nonfinite_input", q, s, g, inspect_cube=True)

    betas = (0.0, 0.5, BETA, 0.98, 1.0)
    q = code_sequence[:2 * GROUP].reshape(-1, GROUP).clone()
    s = torch.tensor([0.00397651, 0.0000010345], device=device)
    original = ctx.call("setup:cancel", lambda: reference.inverse_codes(q, s, q.shape, 3.0))
    for beta in betas:
        decoded_beta = original * beta
        # Nesterov cancels when g ~= -beta**2*decoded/(1+beta).
        for name, grad in (
            ("update_cancel", -decoded_beta),
            ("nesterov_cancel", decoded_beta.mul(-beta / (1.0 + beta))),
        ):
            compare(name + "_" + str(beta), q, s, grad.contiguous(), beta, inspect_cube=True)

    q0, s0, g0 = make(8)
    q1, s1, g1 = make(9)
    report["batch"] = []
    for name, inputs in (
        ("odd_rows", [(q0, s0, g0, BETA), (q1, s1, g1, 0.98)]),
        ("shared_state", [(q0, s0, g0, BETA), (q0, s0, g0 * 0.5, 0.98)]),
    ):
        clones = {q.data_ptr(): (q.clone(), s.clone()) for q, s, _, _ in inputs}

        def serial():
            outputs = []
            for q, _s, g, b in inputs:
                tq, ts = clones[q.data_ptr()]
                a, c, n, _ = native(tq, ts, g, b)
                tq.copy_(a)
                ts.copy_(c)
                outputs.append(n)
            return outputs

        refs = ctx.call(name + ":serial", serial)
        got = ctx.call(name + ":batch", lambda: producer.update_many_(inputs))
        bits = ctx.call(name + ":bits", lambda: diff(got, refs) + [
            d for q, s, _, _ in inputs for d in diff((q, s), clones[q.data_ptr()])
        ])
        report["batch"].append({"name": name, "bitwise": not any(bits)})
    q, s, g = make(8)
    report["fallbacks"] = {}
    for name, unsupported in (
        ("transposed", g.T),
        ("unaligned", torch.empty(g.numel() + 1, device=device)[1:].copy_(g.flatten())),
        ("bf16", g.bfloat16()),
    ):
        out = ctx.call(name + ":try", lambda: producer.maybe_update_(q, s, unsupported, beta=BETA))
        report["fallbacks"][name] = out is None
    with torch.no_grad():
        try:
            qempty, sempty = ctx.call("empty:encode", lambda: encode_native_momentum(
                torch.empty((0, GROUP), device=device)))
            report["empty"] = {"q": list(qempty.shape), "scale": list(sempty.shape)}
        except (RuntimeError, ValueError) as err:
            report["empty"] = {"error": str(err).splitlines()[0]}

    allow_before = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") == b"enable"
    try:
        torch.npu.config.allow_internal_format = True
        q, s, grad = make(32)
        grad_nz = ctx.call("nz:cast", lambda: torch_npu.npu_format_cast(grad, 29))
        fmt = torch_npu.get_npu_format(grad_nz)
        report["internal_format"] = {"format": int(fmt),
                                     "contiguous": grad_nz.is_contiguous(),
                                     "producer_supports": producer.supports(q, s, grad_nz)}
        if fmt == 29:
            q_saved, s_saved = q.clone(), s.clone()
            result = ctx.call("nz:maybe_update", lambda:
                              producer.maybe_update_(q, s, grad_nz, beta=BETA))
            report["internal_format"]["raw_kernel_skipped"] = result is None
            report["internal_format"]["state_preserved"] = ctx.call(
                "nz:state_bits", lambda: not any(diff((q, s), (q_saved, s_saved))))
    except (RuntimeError, AttributeError) as err:
        report.setdefault("internal_format", {})["error"] = str(err).splitlines()[0]
    finally:
        torch.npu.config.allow_internal_format = allow_before

    if args.split:
        from hif8_muon_dropin.experimental.gamma3_code256 import Code256QDQ

        codec = Code256QDQ(args.split, device=device)
        report["split"] = []
        for width, n in ((128, 129), (512, 513)):
            values = torch.linspace(-1e-12, 1e-12, n, device=device)
            options = dict(group_size=width, dst_type_max=M, return_encoded=True)
            expected = ctx.call("split:1118", lambda: reference.quant_dequant(values, **options))
            actual = ctx.call("split:edge", lambda: reference.quant_dequant(values, codec=codec, **options))
            matches = ctx.call("split:bits", lambda: not any(diff(actual, expected)))
            report["split"].append({"group_size": width, "numel": n, "bitwise": matches})
            assert matches

    if args.muon is None:
        return
    os.environ.update(HIF8_MUON_STATE="1", HIF8_MUON_GROUP_SIZE="128",
                      HIF8_MUON_COMPANDING="1", HIF8_MUON_COMPANDING_GAMMA="3.0",
                      MUON_COMPANDING_IMPL="code256_int32", HIF8_MUON_FUSED_CODE256="0",
                      HIF8_MUON_CODE256_PRODUCER_DIR=str(args.build),
                      HIF8_MUON_CODE256_REFERENCE_MODULE=args.reference.stem)
    sys.path.insert(0, str(args.reference.parent))
    def load_muon(path):
        ns = dict(torch=torch, os=os, math=math, lru_cache=lru_cache, import_module=import_module,
                  Dict=Dict, Tuple=Tuple, dist=torch.distributed,
                  hif8_optimizer_state=SimpleNamespace(HIF8_INPUT_WEIGHT_MAX=M),
                  to_local_if_dtensor=lambda t: t)
        exec(compile(path.read_bytes(), str(path), "exec"), ns)
        return ns["Muon"]

    def restore_check(muon):
        results = []
        for dtype in (torch.float32, torch.bfloat16):
            for warmup, start, transport in ((0, 1, "npu"), (3, 2, "cpu")):
                os.environ["HIF8_MUON_WARMUP_STEPS"] = str(warmup)
                p = torch.nn.Parameter(torch.zeros((9, GROUP), dtype=dtype, device=device))
                p2 = torch.nn.Parameter(torch.zeros_like(p))
                source, dest = (muon([dict(params=[param], use_muon=True)]) for param in (p, p2))
                p.grad = torch.linspace(-1e-12, 1e-12, p.numel(), device=device).reshape_as(p).to(dtype)
                for _ in range(start):
                    ctx.call("checkpoint:start", lambda: source._update_muon_momentum())
                saved = source.state_dict()
                saved = {**saved, "state": {i: {k: v.to(transport) for k, v in state.items()}
                                           for i, state in saved["state"].items()}}
                seen_by_hooks = []
                hook = dest.register_load_state_dict_post_hook(lambda opt: seen_by_hooks.append(
                    {k: str(t.dtype) for k, t in opt.state[p2].items()}))
                ctx.call("checkpoint:load", lambda: dest.load_state_dict(saved))
                hook.remove()
                state, loaded = source.state[p], dest.state[p2]

                def equal_slots():
                    return state.keys() == loaded.keys() and all(
                        a.dtype == loaded[k].dtype and not any(diff((a,), (loaded[k],)))
                        for k, a in state.items())
                row = {"dtype": str(dtype), "warmup": warmup, "transport": transport,
                       "loaded_dtypes": {k: str(v.dtype) for k, v in loaded.items()},
                       "hook_dtypes": seen_by_hooks[0],
                       "precision_preserved": ctx.call("checkpoint:bits", equal_slots),
                       "independent_storage": all(a.data_ptr() != loaded[k].data_ptr()
                                                  for k, a in state.items())}
                p2.grad = p.grad.clone()
                try:
                    all_equal = []
                    for _ in range(3):
                        out = ctx.call("checkpoint:resume", lambda: dest._update_muon_momentum()["Full"][p2])
                        expected = ctx.call("checkpoint:continue", lambda: source._update_muon_momentum()["Full"][p])
                        all_equal.append(ctx.call("checkpoint:compare", lambda:
                            not any(diff((out,), (expected,))) and equal_slots()))
                    row["next_aligned"] = all(all_equal)
                except (RuntimeError, ValueError) as err:
                    row["resume_error"] = str(err).splitlines()[0]
                results.append(row)
                print("RESTORE", json.dumps(row), flush=True)
        return results

    if args.before_muon:
        print("RESTORE_BEFORE", flush=True)
        report["restore_before"] = restore_check(load_muon(args.before_muon))
    print("RESTORE_AFTER", flush=True)
    current = load_muon(args.muon)
    report["restore"] = restore_check(current)

    os.environ["HIF8_MUON_WARMUP_STEPS"] = "0"
    parameter = torch.nn.Parameter(torch.empty((0, GROUP), device=device))
    parameter.grad = torch.empty_like(parameter)
    optimizer = current([dict(params=[parameter], use_muon=True)])
    for _ in range(2):
        out = ctx.call("empty:muon", lambda: optimizer._update_muon_momentum()["Full"][parameter])
        assert out.numel() == 0 and out.dtype == torch.bfloat16
    report["empty"]["muon_two_steps"] = True



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("reference", "build", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--muon", type=Path)
    parser.add_argument("--before-muon", type=Path)
    parser.add_argument("--split", type=Path)
    parser.add_argument("--physical-card", type=int, required=True)
    args = parser.parse_args()
    if args.physical_card < 1:
        parser.error("use an idle, nonzero physical card")
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.update(ASCEND_RT_VISIBLE_DEVICES=str(args.physical_card), ASCEND_DEVICE_ID="0")
    import torch
    from hif8_muon_dropin.validate import NpuCalls
    report = {"complete": False, "group_size": GROUP, "m": M,
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "reference_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
              "muon_sha256": hashlib.sha256(args.muon.read_bytes()).hexdigest() if args.muon else None}
    ctx = NpuCalls(args.physical_card, args.output, 3)
    try:
        report["metadata"] = ctx.metadata
        with torch.no_grad():
            check(ctx, args, report)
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
