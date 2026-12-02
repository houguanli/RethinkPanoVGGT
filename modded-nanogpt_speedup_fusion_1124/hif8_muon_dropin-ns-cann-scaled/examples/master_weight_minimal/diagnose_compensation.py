"""NPU-only first-divergence and INT16 ablation; keeps old demo sources frozen."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import socket
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def format_audit(ctx):
    import torch
    from codec import decode_codepoints, hif8_gaps, merge_master, quant_hif8, split_master

    def audit():
        # Independently derive gaps and nearest-neighbor rounding from the
        # decoded finite codebook, rather than repeating exponent formulas.
        codebook = decode_codepoints(torch.arange(128, device="npu:0").to(torch.uint8))
        positive = torch.sort(codebook[(codebook > 0) & torch.isfinite(codebook)])[0]
        centers = torch.cat((torch.zeros(1, device="npu:0"), positive))
        down = positive - centers[:-1]
        up = torch.cat((positive[1:] - positive[:-1], positive[-1:] * .5))
        # Maximum finite codepoint's virtual upper neighbor is 49152.
        actual_down, actual_up = hif8_gaps(positive)
        fractions = torch.tensor([-1., -.999, -.5, -.01, 0., .01, .5, .999], device="npu:0")
        half = torch.where(fractions[None, :] >= 0, up[:, None], down[:, None]) * .5
        samples = (positive[:, None] + fractions[None, :] * half).flatten()
        distances = (samples[:, None] - centers.flip(0)[None, :]).abs()
        # Descending order implements ties away from zero independently.
        nearest = centers.flip(0)[distances.argmin(dim=1)]
        source = torch.cat((samples, -samples)) / 64.
        state = split_master(source, scale=torch.full((1,), 64., device="npu:0"))
        restored = merge_master(state)
        qvals = decode_codepoints(state.q)
        expected_q = torch.cat((nearest, -nearest))
        nonzero = qvals != 0
        max_error = (restored - source).abs().max()
        # BF16 corpus is created by bit patterns on NPU, without CPU references.
        bits = torch.arange(65536, dtype=torch.int32, device="npu:0") << 16
        bf_source = bits.contiguous().view(torch.float32)
        bf_source = bf_source[torch.isfinite(bf_source) & ((bf_source.abs() * 64.) < 40960.)]
        bf_state = split_master(bf_source, scale=torch.full((1,), 64., device="npu:0"))
        bf_restored = merge_master(bf_state)
        in_nonzero_cell = bf_state.q != 0
        return {
            "positive_finite_codepoints": positive.numel(),
            "gaps_equal_independent_codebook": bool(((actual_down == down).all() & (actual_up == up).all()).item()),
            "nearest_equal_independent_search": bool((qvals == expected_q).all().item()),
            "tested_signed_points": source.numel(), "nonzero_cells": int(nonzero.sum().item()),
            "grid_max_roundtrip_abs": float(max_error.item()),
            "bf16_nonzero_cell_count": int(in_nonzero_cell.sum().item()),
            "bf16_nonzero_cell_exact": bool((bf_restored[in_nonzero_cell] == bf_source[in_nonzero_cell]).all().item()),
            "bf16_zero_cell_nonzero_values_lost": int(((bf_state.q == 0) & (bf_source != 0)).sum().item()),
            "zero_cell_note": "Known format-v1 underflow limitation, reported rather than changed."}
    row = ctx.call("audit:independent_format", audit)
    if not all(row[key] for key in ("gaps_equal_independent_codebook", "nearest_equal_independent_search", "bf16_nonzero_cell_exact")):
        raise AssertionError("format audit failed: " + str(row))
    return row


def relative_metrics(actual, expected):
    import torch
    a = torch.cat([v.float().flatten() for v in actual])
    b = torch.cat([v.float().flatten() for v in expected])
    delta = a - b
    return {"relative_l2": float((delta.norm() / b.norm().clamp_min(1e-30)).item()),
            "max_abs": float(delta.abs().max().item()), "equal": bool((a == b).all().item()),
            "finite": bool((torch.isfinite(a).all() & torch.isfinite(b).all()).item())}


def run_backend(ctx, report, args, backend):
    import torch
    import model as model_module
    from codec import MasterWeight, decode_codepoints, merge_master
    from model import Config, TinyMuon, exact_state, forward
    from hif8_muon_dropin.pangu_ns import zeropower_via_newtonschulz5

    cfg = Config()
    torch.npu.manual_seed(20261109)
    torch.npu.matmul.allow_hf32 = False
    scaled = None
    row = {"backend": backend, "steps": args.steps, "trace": [], "first_difference": {}}
    report.setdefault("backends", []).append(row)
    if backend == "cann_scaled":
        from hif8_muon_dropin.scaled_matmul import get_scaled_add_matmul
        scaled = get_scaled_add_matmul(torch.bfloat16, probe_call=ctx.call)
        row["vendor_capability"] = dict(scaled.capability_report)

    def prepare():
        initial = [torch.randn(32, 32, device="npu:0") * .08, torch.randn(8, 32, device="npu:0") * .08]
        if args.initial_source == "bf16_checkpoint":
            # Both arms load the same BF16 checkpoint values as FP32 masters.
            # All subsequent master updates/merges still remain FP32.
            initial = [w.bfloat16().float() for w in initial]
        teacher = [torch.randn_like(initial[0]) * .15, torch.randn_like(initial[1]) * .15]
        x = torch.randn(16, 32, 32, device="npu:0")
        y = forward(x, teacher).detach()
        vx = torch.randn(128, 32, device="npu:0")
        vy = forward(vx, teacher).detach()
        return initial, x, y, vx, vy, x.clone(), y.clone()
    initial, x, y, vx, vy, x_reference, y_reference = ctx.call(backend + ":prepare", prepare)
    arms = {}
    for name, compact in (("fp32", False), ("fp32_repeat", False), ("int16", True), ("init_only", False), ("no_residual", True)):
        arms[name] = ctx.call(backend + ":init:" + name, lambda compact=compact: TinyMuon.from_raw(initial, compact=compact, config=cfg))
    def prepare_controls():
        # One-time perturbation control: retain FP32 thereafter. The initial
        # q, history and momentum remain identical to the unperturbed arm.
        for dst, source in zip(arms["init_only"].layers, arms["int16"].layers):
            dst["fp32"] = merge_master(MasterWeight(source["q"], source["rho"], source["scale"]))
        for layer in arms["no_residual"].layers:
            layer["rho"].zero_()
    ctx.call(backend + ":controls", prepare_controls)
    def check_initial_inputs():
        initial_q_equal = {name: all(bool((a["q"] == b["q"]).all().item())
            for a, b in zip(model.layers, arms["fp32"].layers)) for name, model in arms.items()}
        if not all(initial_q_equal.values()):
            raise AssertionError("initial compute weights are not identical")
        if not exact_state(arms["fp32"], arms["fp32_repeat"]):
            raise AssertionError("duplicate FP32 initial states differ")
        return {"initial_q_bitwise_equal": initial_q_equal,
                "initial_source": args.initial_source,
                "initial_reconstructed_master_equals_init_only": relative_metrics(
                    arms["int16"].masters(), arms["init_only"].masters())["equal"],
                "initial_fp32_master_equals_source": all(bool((layer["fp32"] == w).all().item())
                    for layer, w in zip(arms["fp32"].layers, initial)),
                "batch_shape": list(x.shape[1:]), "input_dtype": str(x.dtype), "target_dtype": str(y.dtype),
                "same_batch_tensor_passed_to_every_arm": True,
                "input_unchanged_checks_passed": 0, "fp32_repeat_exact_steps": 0}
    row["input_checks"] = ctx.call(backend + ":initial_inputs", check_initial_inputs)
    if not row["input_checks"]["initial_fp32_master_equals_source"]:
        raise AssertionError("FP32 initial weights do not match source")
    row["initial_master_error"] = ctx.call(backend + ":initial_error", lambda: relative_metrics(
        arms["int16"].masters(), arms["fp32"].masters()))
    if args.initial_source == "bf16_checkpoint" and not row["initial_master_error"]["equal"]:
        raise AssertionError("this BF16 initialization did not roundtrip exactly; inspect zero cells")
    row["initial_rho_nonzero"] = ctx.call(backend + ":initial_rho", lambda: [
        int((layer["rho"] != 0).sum().item()) for layer in arms["int16"].layers])

    original_ns, original_split = model_module.ns_bf16, model_module.split_master
    active = {"name": None, "enabled": False, "ns": [], "packs": []}

    def ns_capture(g):
        out = (original_ns(g) if scaled is None else zeropower_via_newtonschulz5(g.bfloat16(), 5, scaled))
        if active["enabled"]:
            active["ns"].append((g.detach().clone(), g.bfloat16(), out.detach().clone()))
        return out

    def split_capture(w, **kwargs):
        result = original_split(w, **kwargs)
        if active["enabled"] and active["name"] == "int16":
            active["packs"].append((w.detach().clone(), result))
        return result

    model_module.ns_bf16, model_module.split_master = ns_capture, split_capture
    curves = {name: [] for name in arms}
    try:
        for step in range(1, args.steps + 1):
            batch = (step - 1) % x.shape[0]
            bx, by = x[batch], y[batch]
            expected_x, expected_y = x_reference[batch], y_reference[batch]
            captures = {}
            for name, model in arms.items():
                active.update(name=name, enabled=step <= args.trace_steps, ns=[], packs=[])
                def advance(model=model, name=name):
                    loss = model.train_step(bx, by)
                    if name == "no_residual":
                        for layer in model.layers:
                            layer["rho"].zero_()  # explicit diagnostic ablation
                    if not bool(((bx == expected_x).all() & (by == expected_y).all()).item()):
                        raise AssertionError("input/target was modified at step " + str(step) + " arm=" + name)
                    row["input_checks"]["input_unchanged_checks_passed"] += 1
                    if name == "fp32_repeat":
                        if not exact_state(arms["fp32"], model) or not bool((loss == curves["fp32"][-1]).item()):
                            raise AssertionError("identical FP32 baselines differ at step " + str(step))
                        row["input_checks"]["fp32_repeat_exact_steps"] += 1
                    return loss
                loss = ctx.call(backend + ":train:" + name, advance)
                curves[name].append(loss)
                captures[name] = {"ns": active["ns"], "packs": active["packs"]}
            if step <= args.trace_steps:
                def trace():
                    result = {"step": step, "arms": {}}
                    ref_capture = captures["fp32"]["ns"]
                    for name in ("int16", "init_only", "no_residual"):
                        ref, cand = arms["fp32"], arms[name]
                        data = {"loss_equal": bool((curves[name][-1] == curves["fp32"][-1]).item()),
                                "q_different_elements_after_update": [int((a["q"] != b["q"]).sum().item())
                                    for a, b in zip(cand.layers, ref.layers)],
                                "scale_equal": all(bool((a["scale"] == b["scale"]).all().item())
                                                   for a, b in zip(cand.layers, ref.layers)),
                                "master": relative_metrics(cand.masters(), ref.masters()),
                                "nesterov_fp32": relative_metrics([v[0] for v in captures[name]["ns"]], [v[0] for v in ref_capture]),
                                "ns_entry_bf16": relative_metrics([v[1] for v in captures[name]["ns"]], [v[1] for v in ref_capture]),
                                "ns_output": relative_metrics([v[2] for v in captures[name]["ns"]], [v[2] for v in ref_capture])}
                        if name == "int16":
                            packs = captures[name]["packs"]
                            data["local_pack_error"] = relative_metrics([merge_master(p) for _, p in packs], [w for w, _ in packs])
                            data["rho_nonzero"] = [int((layer["rho"] != 0).sum().item()) for layer in cand.layers]
                        result["arms"][name] = data
                    return result
                trace_row = ctx.call(backend + ":trace", trace)
                row["trace"].append(trace_row)
                if any(trace_row["arms"]["int16"]["q_different_elements_after_update"]) and "first_q_examples" not in row:
                    def boundary_examples():
                        examples = []
                        for layer_id, (reference, candidate, packed) in enumerate(zip(
                                arms["fp32"].layers, arms["int16"].layers, captures["int16"]["packs"])):
                            indices = (reference["q"].flatten() != candidate["q"].flatten()).nonzero().flatten()[:8]
                            if indices.numel() == 0:
                                continue
                            raw_before_pack, state = packed
                            examples.append({"layer": layer_id, "flat_indices": indices.tolist(),
                                "reference_updated_fp32": reference["fp32"].flatten()[indices].tolist(),
                                "compact_updated_fp32_before_split": raw_before_pack.flatten()[indices].tolist(),
                                "compact_master_after_split_merge": merge_master(state).flatten()[indices].tolist(),
                                "reference_q_bytes": reference["q"].flatten()[indices].tolist(),
                                "compact_q_bytes": candidate["q"].flatten()[indices].tolist(),
                                "reference_forward_values": (decode_codepoints(reference["q"])/reference["scale"]).flatten()[indices].tolist(),
                                "compact_forward_values": (decode_codepoints(candidate["q"])/candidate["scale"]).flatten()[indices].tolist(),
                                "compact_rho": candidate["rho"].flatten()[indices].tolist(),
                                "scale": candidate["scale"].tolist()})
                        return {"step": step, "examples": examples}
                    row["first_q_examples"] = ctx.call(backend + ":first_q_examples", boundary_examples)
                for name, data in trace_row["arms"].items():
                    for key, differs in (("q_after_update", any(data["q_different_elements_after_update"])),
                                         ("loss", not data["loss_equal"]), ("ns_entry", not data["ns_entry_bf16"]["equal"]),
                                         ("ns_output", not data["ns_output"]["equal"]), ("scale", not data["scale_equal"])):
                        row["first_difference"].setdefault(name, {})
                        if differs:
                            row["first_difference"][name].setdefault(key, step)
                if step <= 12:
                    print("FIRST_DIVERGENCE", backend, json.dumps(trace_row), flush=True)
            if step % 200 == 0 or step == args.steps:
                def evaluate():
                    losses = {name: model.evaluate(vx, vy) for name, model in arms.items()}
                    ref = losses["fp32"]
                    return {"step": step, "validation_loss": {name: float(value.item()) for name, value in losses.items()},
                            "relative_to_fp32": {name: float(((value-ref).abs()/ref.abs().clamp_min(1e-12)).item())
                                                  for name,value in losses.items()},
                            "relative_int16_vs_same_reconstructed_initial_master": float(
                                ((losses["int16"]-losses["init_only"]).abs()/losses["init_only"].abs().clamp_min(1e-12)).item())}
                check = ctx.call(backend + ":loss_check", evaluate)
                row.setdefault("loss_checks", []).append(check)
                print("COMPENSATION_LOSS", backend, json.dumps(check), flush=True)
        def summarize():
            ref = torch.stack(curves["fp32"])
            summaries = {name: {"finite": bool(torch.isfinite(torch.stack(losses)).all().item()),
                          "max_relative_training_loss_difference": float(((torch.stack(losses)-ref).abs()/ref.abs().clamp_min(1e-12)).max().item())}
                    for name, losses in curves.items()}
            same_initial = torch.stack(curves["init_only"])
            aligned_delta = (torch.stack(curves["int16"]) - same_initial).abs()/same_initial.abs().clamp_min(1e-12)
            aligned = {"max_relative_training_loss_difference": float(aligned_delta.max().item()),
                       "mean_relative_training_loss_difference": float(aligned_delta.mean().item())}
            names = list(curves)
            values = torch.stack([torch.stack(curves[name]) for name in names] + [aligned_delta], dim=1)
            return summaries, aligned, names, values.cpu().tolist()
        summaries, aligned, names, curve_rows = ctx.call(backend + ":summarize", summarize)
        row["loss_summary"], row["same_reconstructed_initial_master_training"] = summaries, aligned
        with (args.output / (backend + "_loss.csv")).open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["step", *names, "relative_int16_vs_init_only"])
            writer.writerows((index, *values) for index, values in enumerate(curve_rows, 1))
        row["final_master_error"] = ctx.call(backend + ":final_master", lambda: {
            name: relative_metrics(model.masters(), arms["fp32"].masters()) for name, model in arms.items()})
        if not all(v["finite"] for v in row["loss_summary"].values()):
            raise AssertionError("nonfinite diagnostic training loss")
    finally:
        model_module.ns_bf16, model_module.split_master = original_ns, original_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical-card", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--trace-steps", type=int, default=64)
    parser.add_argument("--backends", nargs="+", choices=("reference", "cann_scaled"), default=["reference", "cann_scaled"])
    parser.add_argument("--initial-source", choices=("fp32_random", "bf16_checkpoint"), default="fp32_random")
    parser.add_argument("--wait-timeout", type=int, default=600)
    args = parser.parse_args()
    if args.physical_card <= 0 or args.steps < 20 or not 1 <= args.trace_steps <= args.steps:
        parser.error("nonzero physical card, >=20 steps and a valid trace prefix are required")
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(args.physical_card)
    os.environ["ASCEND_DEVICE_ID"] = "0"
    import torch_npu  # noqa: F401
    from hif8_muon_dropin.ns_check import _json_safe, _preload_vendor_binding, _external_operator_stack
    from hif8_muon_dropin.validate import NpuCalls
    out = args.output.resolve()
    args.output = out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error("use a new empty evidence directory")
    sources = [Path(__file__).resolve(), Path(__file__).with_name("model.py"), Path(__file__).with_name("codec.py"), Path(__file__).with_name("run.py")]
    sources += [ROOT / "hif8_muon_dropin" / f for f in ("__init__.py", "hardware.py", "validate.py", "scaled_matmul.py", "pangu_ns.py", "ns_check.py")]
    report = {"complete": False, "args": dict(vars(args), output=str(out)),
              "hostname": socket.gethostname(),
              "scope": "INT16 format audit, q-only closed-loop ablation and first-divergence diagnostics; no timing or A5 acceptance.",
              "source_sha256": {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    for path in sources:
        snapshot = out / "sources" / path.relative_to(ROOT)
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes(path.read_bytes())
    ctx = None
    try:
        if "cann_scaled" in args.backends:
            report["vendor_preflight"] = _preload_vendor_binding()
            report["vendor_stack"] = _external_operator_stack()
        ctx = NpuCalls(args.physical_card, out, args.wait_timeout, require_profile=False)
        report["metadata"] = ctx.metadata
        from run import codec_checks
        report["native_codec_checks"] = codec_checks(ctx)
        report["format_audit"] = format_audit(ctx)
        for backend in args.backends:
            run_backend(ctx, report, args, backend)
        report["complete"] = True
    except BaseException:
        report["error"] = traceback.format_exc()
        raise
    finally:
        if ctx:
            ctx.close()
            report.update(counts=dict(ctx.counts), monitors=ctx.monitors, interference_detected=ctx.dirty,
                flush_call_pairs_equal=all(value==ctx.counts.get(key[:-6]+":call",0)
                    for key,value in ctx.counts.items() if key.endswith(":flush")))
            if ctx.dirty or not report["flush_call_pairs_equal"]:
                report["complete"] = False
        loaded = {}
        for line in Path("/proc/self/maps").read_text().splitlines():
            path = Path(line.split()[-1])
            if path.is_file() and path.name.startswith(("libopapi_nn.so", "libruntime.so", "libascendcl.so")):
                loaded[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        report["loaded_cann_libraries_sha256"] = loaded
        (out/"result.json").write_text(json.dumps(_json_safe(report),indent=2,allow_nan=False)+"\n")
    if not report["complete"]:
        raise SystemExit("INVALID_COMPENSATION_DIAGNOSIS")
    print("COMPENSATION_DIAGNOSIS_COMPLETE", out, flush=True)


if __name__ == "__main__":
    main()
