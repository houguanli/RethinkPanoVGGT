"""Run the master-weight lifecycle on 238 NPU; no offline file is required."""

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

# Set device visibility before importing torch/torch_npu.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def codec_checks(ctx):
    import torch
    import torch_npu
    from codec import decode_codepoints, encode_codepoints, hif8_gaps, merge_master, quant_hif8, split_master

    values = [0., 2.**-24, 2.**-23, 2.**-22, 1.5*2.**-22, .02, .125, .2,
              1., 1.0625, 1.1, 7.5, 8.5, 15., 15.9, 16., 17.9, 18.1, 224., 255., 256., 32768.]
    expected = [0., 0., 2.**-22, 2.**-22, 2.**-21, .01953125, .125, .203125,
                1., 1.125, 1.125, 7.5, 9., 15., 16., 16., 16., 20., 224., 256., 256., 32768.]
    x = torch.tensor(values + [-a for a in values], device="npu:0", dtype=torch.float32)
    oracle = torch.tensor(expected + [-a for a in expected], device="npu:0", dtype=torch.float32)
    reference = ctx.call("codec:nearest_reference", lambda: quant_hif8(x))
    packed = ctx.call("codec:pack", lambda: encode_codepoints(reference))
    decoded = ctx.call("codec:decode", lambda: decode_codepoints(packed))
    native = ctx.call("codec:native_cast", lambda: torch_npu.npu_dtype_cast(x, torch_npu.hifloat8))
    native_decoded = ctx.call("codec:native_decode", lambda: decode_codepoints(native))
    row = {"reference_vs_golden": ctx.metrics("codec:metrics", reference, oracle),
           "pack_decode_vs_golden": ctx.metrics("codec:metrics", decoded, oracle),
           "native_vs_golden": ctx.metrics("codec:metrics", native_decoded, oracle)}
    for value in row.values():
        if not value["equal"]:
            raise AssertionError("HiF8 finite-domain golden mismatch: " + str(row))
    w = torch.tensor([.02, .1234, .2, -.0375, .001, .23456789], device="npu:0", dtype=torch.float32)
    scale = torch.full((1,), 64., device="npu:0", dtype=torch.float32)
    expected_rho = torch.tensor([15729, -13422, -13107, -26214, 6291, 809], device="npu:0", dtype=torch.int16)
    state = ctx.call("codec:split", lambda: split_master(w, scale=scale))
    row["rho_vs_golden"] = ctx.metrics("codec:metrics", state.rho, expected_rho)
    if not row["rho_vs_golden"]["equal"]:
        raise AssertionError("asymmetric residual encoding mismatch")
    def gaps():
        point = torch.tensor([16., 256.], dtype=torch.float32, device="npu:0")
        down, up = hif8_gaps(point)
        return {"lower_gaps": down.tolist(), "upper_gaps": up.tolist()}
    row["asymmetric_gaps"] = ctx.call("codec:gaps", gaps)
    tiny = torch.tensor([2.**-31, -2.**-31], dtype=torch.float32, device="npu:0")
    lost = ctx.call("codec:zero_cell_split", lambda: split_master(tiny, scale=scale))
    restored = ctx.call("codec:zero_cell_merge", lambda: merge_master(lost))
    row["v1_zero_cell_limitation"] = ctx.call("codec:zero_cell_record", lambda: {
        "input": tiny.tolist(), "scale": scale.tolist(), "q": lost.q.tolist(),
        "rho": lost.rho.tolist(), "restored": restored.tolist(),
        "preserved": bool((tiny == restored).all().item()),
        "note": "Original format v1 loses subthreshold signed values; this demo does not change the format."})
    return row


def save_checkpoint(model, path):
    import torch
    torch.save(model.checkpoint(), path)


def restore_checkpoint(path):
    import torch
    from model import TinyMuon
    # Only load the local files this program wrote. Numerical work resumes on NPU.
    return TinyMuon.restore(torch.load(path, map_location="cpu", weights_only=True), device="npu:0")


def loss_pair(a, b):
    import torch
    return {"fp32_master": float(a.item()), "compact_master": float(b.item()),
            "relative_difference": float(((a - b).abs() / a.abs().clamp_min(1e-12)).item()),
            "finite": bool((torch.isfinite(a) & torch.isfinite(b)).item())}


def exercise(ctx, report, args, out):
    import torch
    from codec import decode_codepoints, merge_master, MasterWeight
    from model import Config, TinyMuon, exact_state, forward

    torch.npu.manual_seed(args.seed)
    torch.npu.matmul.allow_hf32 = False
    report["metadata"]["allow_hf32_during_experiment"] = bool(torch.npu.matmul.allow_hf32)
    cfg = Config(scale_interval=args.scale_interval)
    report["config"] = asdict(cfg)
    report["codec_checks"] = codec_checks(ctx)

    def prepare():
        initial = [torch.randn(32, 32, device="npu:0") * .08,
                   torch.randn(8, 32, device="npu:0") * .08]
        teacher = [torch.randn_like(initial[0]) * .15, torch.randn_like(initial[1]) * .15]
        x = torch.randn(16, 32, 32, device="npu:0")
        y = forward(x, teacher).detach()
        vx = torch.randn(128, 32, device="npu:0")
        vy = forward(vx, teacher).detach()
        return initial, x, y, vx, vy
    initial, x, y, vx, vy = ctx.call("model:prepare", prepare)
    torch.save({"format": "tiny-raw-fp32-v1", "weights": [w.cpu() for w in initial]}, out / "raw_fp32.pt")
    # Simulate an ordinary high-precision checkpoint load, without a preconverter.
    raw = [w.to("npu:0") for w in torch.load(out / "raw_fp32.pt", weights_only=True)["weights"]]
    baseline = ctx.call("init:fp32_master", lambda: TinyMuon.from_raw(raw, compact=False, config=cfg))
    online = ctx.call("init:raw_to_compact_online", lambda: TinyMuon.from_raw(raw, compact=True, config=cfg))
    # Optional preprocessing uses exactly the same constructor, before training.
    converter = ctx.call("init:optional_offline_converter", lambda: TinyMuon.from_raw(raw, compact=True, config=cfg))
    report["offline_converter_counts"] = dict(converter.counts)
    save_checkpoint(converter, out / "prepacked_step0.pt")
    del converter, raw, initial  # no hidden high-precision backing in compact models
    prepacked = restore_checkpoint(out / "prepacked_step0.pt")
    equal = ctx.call("checkpoint:online_vs_prepacked_init", lambda: exact_state(online, prepacked))
    if not equal:
        raise AssertionError("startup conversion and prepacked checkpoint do not agree")
    report["initialization"] = {"online_equals_prepacked": equal,
        "online_counts_before_training": dict(online.counts),
        "prepacked_counts_before_training": dict(prepacked.counts),
        "offline_required": False}
    report["storage"] = {"fp32_master_same_q_forward": baseline.storage(), "compact": online.storage()}

    def rho_does_not_enter_forward():
        from codec import merge_master
        layer = online.layers[0]
        original = merge_master(MasterWeight(layer["q"], layer["rho"], layer["scale"]))
        changed = merge_master(MasterWeight(layer["q"], torch.zeros_like(layer["rho"]), layer["scale"]))
        # Actual model predictions use only q/scale, even if stored rho changes.
        pred_before = forward(vx, online.compute_weights())
        saved = layer["rho"]
        layer["rho"] = torch.zeros_like(saved)
        pred_after = forward(vx, online.compute_weights())
        layer["rho"] = saved
        return {"forward_equal_after_zeroing_rho": bool((pred_before == pred_after).all().item()),
                "reconstructed_master_changes": bool((original != changed).any().item()),
                "initial_nonzero_rho_elements": int((saved != 0).sum().item())}
    report["rho_role"] = ctx.call("model:rho_role", rho_does_not_enter_forward)
    if not all(report["rho_role"][key] for key in ("forward_equal_after_zeroing_rho", "reconstructed_master_changes")):
        raise AssertionError("q-only forward or residual reconstruction control failed")

    report["initial_loss"] = ctx.call("loss:initial", lambda: loss_pair(
        baseline.evaluate(vx, vy), online.evaluate(vx, vy)))
    report["loss_checks"] = []
    report["checkpoint_controls"] = {"prepacked_replayed_steps": 0, "resume_replayed_steps": 0,
                                     "all_states_and_losses_bitwise_equal": True}
    resume = None
    all_losses = [[], []]
    replay = min(10, args.steps // 4)
    checkpoint_step = args.steps // 2
    for step in range(1, args.steps + 1):
        # Same batch for every arm. Alternating order avoids a fixed arm order.
        batch = (step - 1) % x.shape[0]
        bx, by = x[batch], y[batch]  # prepare views before flush
        values = {}
        order = (("fp32", baseline), ("compact", online)) if step % 2 else (("compact", online), ("fp32", baseline))
        for name, model in order:
            values[name] = ctx.call("train:" + name, lambda model=model: model.train_step(bx, by))
        all_losses[0].append(values["fp32"])
        all_losses[1].append(values["compact"])
        for name, model in (("prepacked", prepacked), ("resume", resume)):
            if model is None:
                continue
            candidate_loss = ctx.call("train:" + name, lambda model=model: model.train_step(bx, by))
            control = ctx.call("checkpoint:" + name + "_exact", lambda model=model: {
                "state": exact_state(online, model),
                "loss": bool((candidate_loss == values["compact"]).item())})
            if not all(control.values()):
                report["checkpoint_controls"]["all_states_and_losses_bitwise_equal"] = False
                raise AssertionError("checkpoint replay differs at step " + str(step))
            report["checkpoint_controls"][name + "_replayed_steps"] += 1
        if step == replay:
            report["prepacked_counts_after_replay"] = dict(prepacked.counts)
            prepacked = None
        if step == checkpoint_step:
            save_checkpoint(online, out / "resume_midpoint.pt")
            resume = restore_checkpoint(out / "resume_midpoint.pt")
            report["resume_counts_before_training"] = dict(resume.counts)
            if not ctx.call("checkpoint:resume_load_exact", lambda: exact_state(online, resume)):
                raise AssertionError("checkpoint did not preserve master/momentum/history/step")
        if step == checkpoint_step + replay:
            report["resume_counts_after_replay"] = dict(resume.counts)
            resume = None
        if step <= 5 or step % 100 == 0 or step == args.steps:
            row = ctx.call("loss:check", lambda: {
                "step": step, "training": loss_pair(values["fp32"], values["compact"]),
                "validation": loss_pair(baseline.evaluate(vx, vy), online.evaluate(vx, vy)),
                "scales": [layer["scale"].tolist() for layer in online.layers]})
            if not row["training"]["finite"] or not row["validation"]["finite"]:
                raise AssertionError("nonfinite loss: " + str(row))
            report["loss_checks"].append(row)
            print("MINIMAL_MASTER", json.dumps(row), flush=True)
            (out / "progress.json").write_text(json.dumps({"step": step, "last_loss": row}) + "\n")

    a, b = ctx.call("loss:stack", lambda: (torch.stack(all_losses[0]), torch.stack(all_losses[1])))
    def aggregate():
        delta = (a - b).abs()
        relative = delta / a.abs().clamp_min(1e-12)
        return {"all_steps_finite": bool((torch.isfinite(a).all() & torch.isfinite(b).all()).item()),
                "max_absolute_difference": float(delta.max().item()),
                "max_relative_difference": float(relative.max().item()),
                "mean_relative_difference": float(relative.mean().item()),
                "rows": torch.stack((a, b, relative), dim=1).cpu().tolist()}
    curve = ctx.call("loss:aggregate", aggregate)
    rows = curve.pop("rows")
    report["loss_curve_summary"] = curve
    with (out / "loss.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["step", "fp32_master", "compact_master", "relative_difference"])
        writer.writerows((step, *row) for step, row in enumerate(rows, 1))
    expected_master, actual_master = ctx.call("master:reconstruct_final", lambda: (baseline.masters(), online.masters()))
    report["final_master_metrics"] = [ctx.metrics("master:final_metrics", actual, expected)
                                      for actual, expected in zip(actual_master, expected_master)]
    report["final_q_mismatch_fraction"] = ctx.call("master:q_difference", lambda: [
        float((a["q"] != b["q"]).float().mean().item()) for a, b in zip(baseline.layers, online.layers)])
    report["counts_by_model"] = {"fp32": dict(baseline.counts), "compact": dict(online.counts)}
    report["final_loss"] = ctx.call("loss:final", lambda: loss_pair(baseline.evaluate(vx, vy), online.evaluate(vx, vy)))
    save_checkpoint(online, out / "compact_final.pt")
    report["artifact_sha256"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in out.iterdir() if path.suffix in (".pt", ".csv")}
    if not curve["all_steps_finite"] or not all(m["finite"] for m in report["final_master_metrics"]):
        raise AssertionError("nonfinite master or loss")
    report["complete"] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical-card", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument("--scale-interval", type=int, default=10)
    parser.add_argument("--wait-timeout", type=int, default=600)
    args = parser.parse_args()
    if args.physical_card <= 0:
        parser.error("physical NPU0 is forbidden; choose a nonzero physical card")
    if args.steps < 20 or args.scale_interval <= 0:
        parser.error("use at least 20 steps and a positive scale interval")
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(args.physical_card)
    os.environ["ASCEND_DEVICE_ID"] = "0"
    import torch_npu  # noqa: F401; register NPU only after setting visibility
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error("preserve existing evidence: choose a new empty output directory")
    report = {"complete": False, "args": dict(vars(args), output=str(out)),
        "scope": "Tiny closed-loop Muon-style model, FP32 momentum/BF16 reference NS; same q-only weight precision. "
                 "Decoded FP32 matmuls simulate HiF8 weights, not native HiF8 GEMM, production fusion, HCCL or A5 acceptance.",
        "timing_claim": "No latency or overlap claim; Python reference allocates FP32 reconstruction temporaries.",
        "flush_boundary": "Each measured/reference call is one whole init, train step, evaluation or check; 256MiB before every call.",
        "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__).resolve(), Path(__file__).with_name("model.py"), Path(__file__).with_name("codec.py"),
                         ROOT / "hif8_muon_dropin" / "validate.py")}}
    ctx = None
    try:
        from hif8_muon_dropin.validate import NpuCalls
        ctx = NpuCalls(args.physical_card, out, args.wait_timeout, require_profile=False)
        report["metadata"] = ctx.metadata
        exercise(ctx, report, args, out)
    except BaseException:
        report["error"] = traceback.format_exc()
        raise
    finally:
        if ctx:
            ctx.close()
            report.update(counts=dict(ctx.counts), monitors=ctx.monitors, interference_detected=ctx.dirty,
                flush_call_pairs_equal=all(value == ctx.counts.get(key[:-6] + ":call", 0)
                    for key, value in ctx.counts.items() if key.endswith(":flush")))
            if ctx.dirty or not report["flush_call_pairs_equal"]:
                report["complete"] = False
        from hif8_muon_dropin.ns_check import _json_safe
        (out / "result.json").write_text(json.dumps(_json_safe(report), indent=2, allow_nan=False) + "\n")
    if not report["complete"]:
        raise SystemExit("INVALID_MINIMAL_MASTER_RUN")
    print("MINIMAL_MASTER_COMPLETE", str(out), flush=True)


if __name__ == "__main__":
    main()
