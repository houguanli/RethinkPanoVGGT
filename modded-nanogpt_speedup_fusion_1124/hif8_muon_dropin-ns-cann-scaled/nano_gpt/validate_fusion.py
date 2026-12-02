"""Target-NPU equivalence, checkpoint and tiny GPT checks for nanoGPT fusion.

All reference tensors and numerical comparisons execute on the selected 238 NPU.
One complete operation is preceded by same-stream 256 MiB eviction. This does
not use real FineWeb data or establish A5 whole-network training acceptance.
"""

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import traceback


def compare(context, label, actual, expected):
    import torch

    def measure():
        kind = torch.int16 if actual.dtype == torch.bfloat16 else torch.int32
        a = actual if actual.dtype == torch.uint8 else actual.view(kind)
        b = expected if expected.dtype == torch.uint8 else expected.view(kind)
        return {"bits_equal": bool(torch.equal(a, b)), "dtype": str(actual.dtype),
                "finite": bool(torch.isfinite(actual.float()).all().item()),
                "mismatch_elements": int((a != b).sum().item())}

    return context.call(label, measure)


def require_equal(row):
    if not row["bits_equal"] or not row["finite"]:
        raise AssertionError("nanoGPT fusion changed reference values: " + json.dumps(row))


def original_checks(context, args, report):
    """Compare the archived, unedited optimizer and codec against the cleaned native path."""
    import importlib.util
    import sys
    import torch
    from nano_gpt.muon_npu import MuonNPU

    directory = Path(__file__).resolve().parent / "archive/input_20261123"
    previous = {name: sys.modules.get(name) for name in ("companding_accel", "hif8_codec")}
    try:
        for name in ("companding_accel", "hif8_codec", "muon_npu"):
            spec = importlib.util.spec_from_file_location("nano_original_" + name, directory / (name + ".py"))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            if name == "companding_accel":
                module._IMPL = "code256_int32"
            if name != "muon_npu":
                sys.modules[name] = module
        OriginalMuon = module.MuonNPU
    finally:
        for name, value in previous.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value
    report["original"] = []
    torch.npu.manual_seed(61023)
    for dtype in (torch.float32, torch.bfloat16):
        for state_mode, width, warmup in (("fp32", 128, 0), ("hif8", 128, 0),
                ("hif8", 128, 3), ("hif8", 512, 0), ("hif8", 512, 3)):
            initial = torch.randn((32, 64), dtype=torch.float32, device="npu:0").to(dtype) * .01
            parameters = [torch.nn.Parameter(initial.clone()) for _ in range(2)]
            options = dict(state_mode=state_mode, group_size=width, warmup_steps=warmup,
                           companding=state_mode == "hif8", gamma=3., quant_diag_every=0)
            optimizers = [OriginalMuon([parameters[0]], **options),
                          MuonNPU([parameters[1]], companding_impl="code256_int32", **options)]
            for step in range(1, 13):
                gradient = torch.randn_like(initial) * .01
                for index, (parameter, optimizer) in enumerate(zip(parameters, optimizers)):
                    parameter.grad = gradient.clone()
                    context.call("original:step:" + str(index), lambda o=optimizer: o.step(step))
                fields = [("parameter", parameters[1], parameters[0])]
                old, new = [o.state[p] for o, p in zip(optimizers, parameters)]
                fields += [(name, new[name], value) for name, value in old.items()]
                for field, actual, expected in fields:
                    checked = compare(context, "original:compare", actual, expected)
                    report["original"].append(dict(state_mode=state_mode, group=width,
                        warmup=warmup, parameter_dtype=str(dtype), step=step, field=field, **checked))
                    require_equal(checked)
            print("NANO_ORIGINAL_CASE_PASSED", str(dtype), state_mode, width, warmup, flush=True)


def math_checks(context, args, report):
    import torch
    from hif8_muon_dropin.experimental.nanogpt_momentum import NanoGPTMomentum
    from nano_gpt.companding_accel import code_table_for
    from nano_gpt.hif8_codec import quantize_hif8_momentum, dequantize_hif8_momentum

    device = torch.device("npu:0")
    table = context.call("math:codebook_asset", lambda: code_table_for(device))
    report["math"] = []
    report["math_data"] = {"rows": 257, "group_sizes": [128, 512], "dst_type_max": [15., 224.]}
    torch.npu.manual_seed(20261123)
    plain = NanoGPTMomentum(args.build, device=device)
    report["build"] = plain.record
    for amplitude in (0., 1e-12, 1e-7, .01, 1., 32.):
        initial = torch.randn((257, 128), dtype=torch.float32, device=device) * amplitude
        gradient = torch.randn_like(initial) * amplitude
        for mu in (0., .3, .5, .95, .99, 1.):
            mr, mf = initial.clone(), initial.clone()

            def reference():
                mr.lerp_(gradient, 1. - mu)
                return gradient.lerp(mr, mu).bfloat16()

            nr = context.call("math:fp32_reference", reference)
            nf = context.call("math:fp32_fused", lambda: plain.update_(gradient, momentum=mf, mu=mu))
            for field, actual, expected in (("momentum", mf, mr), ("ns", nf, nr)):
                checked = compare(context, "math:fp32_compare", actual, expected)
                row = dict(path="fp32", amplitude=amplitude, mu=mu, field=field, **checked)
                report["math"].append(row)
                require_equal(checked)

    for width in (128, 512):
        for m in (15., 224.):
            producer = NanoGPTMomentum(args.build, device=device, table=table,
                                      group_size=width, dst_type_max=m)

            def encode(values):
                return quantize_hif8_momentum(values, group_size=width, companding=True,
                    gamma=3., dst_type_max=m, implementation="code256_int32")

            def decode(q, s):
                return dequantize_hif8_momentum(q, s, q.shape, companding=True,
                    gamma=3., implementation="code256_int32")

            def reference_update(q, s, gradient, mu):
                value = decode(q, s)
                value.lerp_(gradient, 1. - mu)
                ns = gradient.lerp(value, mu).bfloat16()
                qnew, snew = encode(value)
                q.copy_(qnew)
                s.copy_(snew)
                return ns

            for amplitude in (0., 1e-12, 1e-7, .01, 1., 32.):
                initial = torch.randn((257, width), dtype=torch.float32, device=device) * amplitude
                gradient = torch.randn_like(initial) * amplitude
                initial[0].zero_()
                gradient[0].zero_()
                q, s = context.call("math:hif8_seed", lambda: encode(initial))
                for mu in (.3, .95, 1.):
                    qr, sr, qf, sf = q.clone(), s.clone(), q.clone(), s.clone()
                    nr = context.call("math:hif8_reference", lambda: reference_update(qr, sr, gradient, mu))
                    nf = context.call("math:hif8_fused", lambda: producer.update_(gradient, codes=qf, scales=sf, mu=mu))
                    for field, actual, expected in (("q", qf, qr), ("scale", sf, sr), ("ns", nf, nr)):
                        checked = compare(context, "math:hif8_compare", actual, expected)
                        row = dict(path="hif8", group=width, m=m, amplitude=amplitude,
                                   mu=mu, field=field, **checked)
                        report["math"].append(row)
                        require_equal(checked)
            print("NANO_MATH_CASES_PASSED", width, m, flush=True)
            if not args.steps:
                continue
            gradient = torch.randn((257, width), dtype=torch.float32, device=device) * .01
            qr, sr = context.call("trajectory:zero_state", lambda: encode(torch.zeros_like(gradient)))
            qf, sf = qr.clone(), sr.clone()
            for step in range(1, args.steps + 1):
                g = gradient * (math.cos(step * .07) + .25 * math.sin(step * .013))
                nr = context.call("trajectory:reference", lambda: reference_update(qr, sr, g, .95))
                nf = context.call("trajectory:fused", lambda: producer.update_(g, codes=qf, scales=sf, mu=.95))
                if step <= 3 or step % 50 == 0 or step == args.steps:
                    for field, actual, expected in (("q", qf, qr), ("scale", sf, sr), ("ns", nf, nr)):
                        checked = compare(context, "trajectory:compare", actual, expected)
                        report["trajectory"].append(dict(group=width, m=m, step=step, field=field, **checked))
                        require_equal(checked)
            print("NANO_TRAJECTORY_PASSED", width, m, args.steps, flush=True)


def optimizer_checks(context, args, report):
    import torch
    from nano_gpt.muon_npu import MuonNPU

    device = torch.device("npu:0")
    case = 0
    for dtype in (torch.float32, torch.bfloat16):
        for width, m in ((128, 15.), (128, 224.), (512, 15.), (512, 224.)):
            for warmup in (0, 3):
                initial = torch.randn((32, 64), dtype=torch.float32, device=device) * .01
                parameters = [torch.nn.Parameter(initial.to(dtype).clone()) for _ in range(2)]
                options = dict(state_mode="hif8", companding=True, gamma=3.,
                               companding_impl="code256_int32", group_size=width,
                               dst_type_max=m, warmup_steps=warmup, quant_diag_every=0)
                optimizers = [MuonNPU([parameters[0]], **options),
                              MuonNPU([parameters[1]], backend="fused", fused_build_dir=args.build, **options)]
                resumed = resumed_parameter = None
                for step in range(1, 13):
                    gradient = (torch.randn_like(initial) * .01).to(dtype)
                    for index, (parameter, optimizer) in enumerate(zip(parameters, optimizers)):
                        parameter.grad = gradient.clone()
                        context.call("optimizer:step:" + str(index), lambda o=optimizer: o.step(step))
                        unchanged = compare(context, "optimizer:gradient_unchanged", parameter.grad, gradient)
                        require_equal(unchanged)
                    fields = [("parameter", parameters[1], parameters[0])]
                    sr, sf = [optimizer.state[parameter] for optimizer, parameter in zip(optimizers, parameters)]
                    for key in ("momentum", "momentum_q", "momentum_scale"):
                        if key in sr:
                            fields.append((key, sf[key], sr[key]))
                    for field, actual, expected in fields:
                        checked = compare(context, "optimizer:compare", actual, expected)
                        report["optimizer"].append(dict(case=case, step=step, field=field,
                            parameter_dtype=str(dtype), group=width, m=m, warmup=warmup, **checked))
                        require_equal(checked)
                    if step == 5:
                        checkpoint = args.output / f"checkpoint_{case}.pt"
                        torch.save(optimizers[1].state_dict(), checkpoint)
                        loaded = torch.load(checkpoint, map_location="cpu", weights_only=False)
                        resumed_parameter = torch.nn.Parameter(parameters[1].detach().clone())
                        resumed = MuonNPU([resumed_parameter], **options)
                        resumed.load_state_dict(loaded)
                        state = resumed.state[resumed_parameter]
                        assert state["momentum_q"].dtype == torch.uint8
                        assert state["momentum_scale"].dtype == torch.float32
                        report.setdefault("checkpoint_files", []).append(dict(
                            case=case, path=checkpoint.name,
                            sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                            q_dtype=str(state["momentum_q"].dtype), scale_dtype=str(state["momentum_scale"].dtype)))
                        bad = copy.deepcopy(loaded)
                        bad["nano_muon"]["codec"]["gamma"] = 2.5
                        try:
                            resumed.load_state_dict(bad)
                        except ValueError:
                            pass
                        else:
                            raise AssertionError("mismatched checkpoint gamma was accepted")
                    elif resumed is not None:
                        resumed_parameter.grad = gradient.clone()
                        context.call("checkpoint:continued_step", lambda: resumed.step(step))
                        checked = compare(context, "checkpoint:parameter", resumed_parameter, parameters[0])
                        require_equal(checked)
                        report["optimizer"].append(dict(case=case, step=step, field="checkpoint_parameter", **checked))
                report.setdefault("runtime_reports", []).append(optimizers[1].runtime_report())
                print("NANO_OPTIMIZER_CASE_PASSED", case, str(dtype), width, m, warmup, flush=True)
                case += 1

    # Tail tensors deliberately take the explicit, reported native fallback.
    parameter = torch.nn.Parameter(torch.zeros((3, 43), device=device))
    optimizer = MuonNPU([parameter], state_mode="hif8", companding=True, gamma=3.,
        companding_impl="code256_int32", backend="fused", fused_build_dir=args.build,
        fused_fallback="native", quant_diag_every=0)
    parameter.grad = torch.randn_like(parameter) * .01
    context.call("optimizer:tail_fallback", lambda: optimizer.step(1))
    assert optimizer.runtime_report()["fallback_reasons"]
    report["tail_fallback"] = optimizer.runtime_report()


def model_checks(context, args, report):
    import torch
    from nano_gpt.attention import attention_context
    from nano_gpt.model import GPT, initialize_like_track3
    from nano_gpt.data_npu import TokenShards
    from nano_gpt.train_gpt_npu import parse_args, determine_settings, create_optimizers, schedule

    device = torch.device("npu:0")
    torch.manual_seed(1234)
    torch.npu.manual_seed(1234)
    common = GPT(vocab_size=128, num_layers=1, model_dim=args.model_dim,
                 head_dim=args.model_head_dim).to(device)
    initialize_like_track3(common)
    models = [copy.deepcopy(common) for _ in range(4)]
    choices = (("fp32", "native"), ("fp32", "fused"), ("hif8", "native"), ("hif8", "fused"))
    optimizers = []
    for model, (state, backend) in zip(models, choices):
        flags = ["--state", state, "--muon-backend", backend, "--fused-build-dir", str(args.build),
                 "--quant-diag-every", "0", "--group-size", "128", "--muon-m", "15",
                 "--gamma", "3", "--companding-impl", "code256_int32"]
        if state == "hif8":
            flags.append("--companding")
        settings = determine_settings(parse_args(flags), 1)
        optimizers.append(create_optimizers(model, settings))
    data = TokenShards("", global_tokens=32, rank=0, world_size=1, seq_len=16,
                       device=device, synthetic=True, vocab_size=128, seed=901)

    def train_step(model, adam, muon, x, y, step):
        model.zero_grad(set_to_none=True)
        with attention_context(args.model_sdpa_backend):
            loss = model(x, y)
            loss.backward()
        schedule(step - 1, args.model_steps, (adam, muon))
        adam.step()
        muon.step(step)
        return loss.detach()

    def model_equal(left, right):
        return all(torch.equal(a.flatten().view(torch.uint8), b.flatten().view(torch.uint8))
                   for a, b in zip(left.state_dict().values(), right.state_dict().values()))

    for step in range(1, args.model_steps + 1):
        x, y = data.next_batch()
        rng = torch.npu.get_rng_state()
        losses = []
        for model, pair, choice in zip(models, optimizers, choices):
            torch.npu.set_rng_state(rng)
            losses.append(context.call("model:train:" + ":".join(choice),
                lambda model=model, pair=pair: train_step(model, *pair, x, y, step)))

        def metrics():
            losses_per_token = [value / x.numel() for value in losses]
            finite = bool(torch.isfinite(torch.stack(losses)).all().item())
            relative = (losses[2] - losses[0]).abs() / losses[0].abs().clamp_min(1e-12)
            return dict(step=step, finite=finite,
                fp32_loss=float(losses_per_token[0].item()) if finite else None,
                hif8_loss=float(losses_per_token[2].item()) if finite else None,
                fp32_fused_loss_bits_equal=bool(torch.equal(losses[0].view(torch.int32), losses[1].view(torch.int32))),
                hif8_fused_loss_bits_equal=bool(torch.equal(losses[2].view(torch.int32), losses[3].view(torch.int32))),
                hif8_vs_fp32_loss_relative=float(relative.item()) if finite else None)

        row = context.call("model:loss_compare", metrics)
        report["model"].append(row)
        if not all(row[key] for key in ("finite", "fp32_fused_loss_bits_equal", "hif8_fused_loss_bits_equal")):
            raise AssertionError("paired model loss differs or is nonfinite: " + str(row))
        if step <= 3 or step % 10 == 0 or step == args.model_steps:
            identical = context.call("model:weight_compare", lambda: dict(
                fp32=model_equal(models[0], models[1]), hif8=model_equal(models[2], models[3])))
            row["model_weights_bits_equal"] = identical
            if not all(identical.values()):
                raise AssertionError("native/fused model weights differ")
            print("NANO_MODEL_STEP", json.dumps(row), flush=True)
    report["model_runtime_reports"] = [muon.runtime_report() for _, muon in optimizers]
    report["model_data"] = dict(synthetic=True, layers=1, dim=args.model_dim,
                                head_dim=args.model_head_dim, sdpa_backend=args.model_sdpa_backend, vocab=128,
                                sequence_length=16, tokens_per_step=32,
                                scope="integration and loss identity of fusion, not language-model quality")


def launcher_checks(context, args, report):
    """Exercise real config parsing and training entry; timings are not benchmarks."""
    import csv
    import sys
    from unittest.mock import patch
    from nano_gpt.train_gpt_npu import main as train_main

    report["launcher"] = []
    directory = Path(__file__).resolve().parent
    for name in ("fp32", "fp32_fused", "hif8_native", "hif8_fused"):
        output = args.output / name
        command = ["nano_gpt.train_gpt_npu", "--config", str(directory / "configs" / (name + ".json")),
                   "--fused-build-dir", str(args.build), "--attention-backend", args.model_sdpa_backend,
                   "--train-steps", "4", "--val-every", "4", "--val-tokens", "32",
                   "--global-batch-tokens", "32", "--micro-batch-size", "2", "--seq-len", "16",
                   "--vocab-size", "128", "--layers", "1", "--dim", "128", "--head-dim", "64",
                   "--out", str(output)]
        with patch.object(sys, "argv", command):
            context.call("launcher:train:" + name, train_main)
        runtime = json.loads((output / "muon_runtime.json").read_text())
        resolved = json.loads((output / "resolved_config.json").read_text())
        rows = list(csv.DictReader((output / "metrics.csv").open()))
        train_rows = [row for row in rows if row["train_loss"]]
        if len(train_rows) != 4 or not all(math.isfinite(float(row["train_loss"])) for row in train_rows):
            raise AssertionError("training entry did not finish four finite steps")
        if "fused" in name and (not runtime["counts"].get("fused." + resolved["state"])
                                or runtime["fallback_reasons"] or runtime["producer_instances"] != 1):
            raise AssertionError("requested fused entry was not used exactly as configured")
        report["launcher"].append(dict(config=name, runtime=runtime, train_steps=4,
            attention_backend=resolved["attention_backend"],
            scope="real entry/config smoke; logged timings are not controlled performance results"))
        print("NANO_LAUNCHER_PASSED", name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical-card", type=int, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("original", "math", "optimizer", "model", "launcher", "all"), default="all")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--model-steps", type=int, default=100)
    parser.add_argument("--model-dim", type=int, default=128)
    parser.add_argument("--model-head-dim", type=int, default=64)
    parser.add_argument("--model-sdpa-backend", choices=("auto", "math"), default="auto")
    args = parser.parse_args()
    if args.physical_card <= 0 or min(args.steps, args.model_steps) < 0:
        parser.error("select a nonzero physical card and nonnegative step counts")
    args.build, args.output = args.build.resolve(), args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(args.physical_card)
    os.environ["ASCEND_DEVICE_ID"] = "0"
    from hif8_muon_dropin.validate import NpuCalls
    from hif8_muon_dropin import validate as contract
    root = Path(__file__).resolve().parents[1]
    sources = [Path(__file__).resolve(), root / "nano_gpt/muon_npu.py", root / "nano_gpt/hif8_codec.py",
               root / "nano_gpt/companding_accel.py", root / "nano_gpt/model.py",
               root / "nano_gpt/train_gpt_npu.py", root / "nano_gpt/data_npu.py",
               root / "nano_gpt/attention.py",
               Path(contract.__file__).resolve(),
               root / "hif8_muon_dropin/experimental/nanogpt_momentum.py",
               root / "hif8_muon_dropin/experimental/nanogpt_momentum_kernels.py"]
    if args.stage in ("original", "all"):
        sources += list((root / "nano_gpt/archive/input_20261123").glob("*.py"))
    snapshots = args.output / "sources"
    snapshots.mkdir()
    for path in sources:
        relative = path.relative_to(root)
        destination = snapshots / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
    report = dict(complete=False, args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  scope="238 NPU synthetic reference and integration; not FineWeb benchmark or A5 acceptance",
                  source_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
                  math=[], trajectory=[], optimizer=[], model=[])
    context = None
    try:
        context = NpuCalls(args.physical_card, args.output, 120)
        report["metadata"] = context.metadata
        if args.stage in ("original", "all"):
            original_checks(context, args, report)
        if args.stage in ("math", "all"):
            math_checks(context, args, report)
        if args.stage in ("optimizer", "all"):
            optimizer_checks(context, args, report)
        if args.stage in ("model", "all"):
            model_checks(context, args, report)
        if args.stage in ("launcher", "all"):
            launcher_checks(context, args, report)
        report["complete"] = True
    except BaseException:
        report["error"] = traceback.format_exc()
        raise
    finally:
        if context:
            context.close()
            paired = all(value == context.counts.get(key[:-6] + ":call", 0)
                         for key, value in context.counts.items() if key.endswith(":flush"))
            report.update(counts=dict(context.counts), monitors=context.monitors,
                          interference_detected=context.dirty, flush_call_pairs_equal=paired)
            if context.dirty or not paired:
                report["complete"] = False
        (args.output / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not report["complete"]:
        raise SystemExit("INVALID_NANOGPT_VALIDATION")
    print("NANOGPT_NPU_VALIDATION_COMPLETE", args.stage, args.output, flush=True)


if __name__ == "__main__":
    main()
