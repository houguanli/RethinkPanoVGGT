"""NPU control: identical gradients/FP32 momentum/NS, differing master storage.

This is not another loss experiment: shared gradients deliberately break the
feedback from quantized forward weights, isolating storage/update arithmetic.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def exercise(ctx, report, steps):
    import torch
    from codec import MasterWeight, decode_codepoints, merge_master, split_master
    from model import Config, TinyMuon
    torch.npu.manual_seed(20261109)
    torch.npu.matmul.allow_hf32 = False
    report["metadata"]["allow_hf32_during_experiment"] = False

    def prepare():
        weights = [torch.randn(32, 32, device="npu:0") * .08,
                   torch.randn(8, 32, device="npu:0") * .08]
        gradient_pool = [[torch.randn_like(w) * .01 for w in weights] for _ in range(16)]
        return weights, gradient_pool
    weights, pool = ctx.call("shared:prepare", prepare)
    cfg = Config()
    baseline = ctx.call("shared:init_fp32", lambda: TinyMuon.from_raw(weights, compact=False, config=cfg))
    compact = ctx.call("shared:init_compact", lambda: TinyMuon.from_raw(weights, compact=True, config=cfg))
    restored = ctx.call("shared:init_merge", compact.masters)
    report["initial_master_metrics"] = [ctx.metrics("shared:initial_metrics", actual, expected)
                                         for actual, expected in zip(restored, weights)]

    def trace():
        layer = compact.layers[0]
        reconstructed = merge_master(MasterWeight(layer["q"], layer["rho"], layer["scale"]))
        compute_weight = decode_codepoints(layer["q"]) / layer["scale"]
        return {"shape": list(layer["q"].shape), "scale": layer["scale"].tolist(),
                "first_four_raw_weights": weights[0].flatten()[:4].tolist(),
                "first_four_q_bytes": layer["q"].flatten()[:4].tolist(),
                "first_four_rho": layer["rho"].flatten()[:4].tolist(),
                "first_four_forward_weights_q_only": compute_weight.flatten()[:4].tolist(),
                "first_four_reconstructed_masters": reconstructed.flatten()[:4].tolist()}
    report["initial_element_trace"] = ctx.call("shared:trace", trace)
    # Explicitly re-encode the same raw FP32 source under different scales.
    report["scale_change_control"] = []
    for value in (64., 128., 32.):
        scale = torch.full((1,), value, dtype=torch.float32, device="npu:0")
        state = ctx.call("shared:scale_split", lambda: split_master(weights[0], scale=scale))
        master = ctx.call("shared:scale_merge", lambda: merge_master(state))
        report["scale_change_control"].append({"encode_scale": value,
            "metrics": ctx.metrics("shared:scale_metrics", master, weights[0])})

    report["checks"] = []
    for step in range(1, steps + 1):
        grads = pool[(step - 1) % len(pool)]
        ctx.call("shared:fp32_commit", lambda: baseline._commit(grads))
        ctx.call("shared:compact_commit", lambda: compact._commit(grads))
        if step <= 5 or step % 100 == 0 or step == steps:
            expected, actual = ctx.call("shared:masters", lambda: (baseline.masters(), compact.masters()))
            metrics = [ctx.metrics("shared:master_metrics", a, e) for a, e in zip(actual, expected)]
            momentum_equal = ctx.call("shared:momentum_equal", lambda: bool(torch.stack([
                (a["momentum"] == b["momentum"]).all() for a, b in zip(baseline.layers, compact.layers)]).all().item()))
            row = {"step": step, "master_metrics": metrics, "momentum_bitwise_equal": momentum_equal}
            report["checks"].append(row)
            print("SHARED_UPDATE", json.dumps(row), flush=True)
            if not momentum_equal or not all(m["finite"] for m in metrics):
                raise AssertionError("shared-update control failed")
    report["complete"] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical-card", type=int, required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wait-timeout", type=int, default=600)
    args = parser.parse_args()
    if args.physical_card <= 0 or args.steps < 20:
        parser.error("choose a nonzero physical card and at least 20 steps")
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(args.physical_card)
    os.environ["ASCEND_DEVICE_ID"] = "0"
    import torch_npu  # noqa: F401
    from hif8_muon_dropin.validate import NpuCalls
    from hif8_muon_dropin.ns_check import _json_safe
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error("choose a new empty evidence directory")
    report = {"complete": False, "steps": args.steps,
              "scope": "Shared synthetic gradients isolate master storage/update; no closed-loop loss or latency claim.",
              "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in (Path(__file__).resolve(), Path(__file__).with_name("codec.py"), Path(__file__).with_name("model.py"),
                            ROOT / "hif8_muon_dropin" / "validate.py")}}
    ctx = None
    try:
        ctx = NpuCalls(args.physical_card, out, args.wait_timeout, require_profile=False)
        report["metadata"] = ctx.metadata
        exercise(ctx, report, args.steps)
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
        (out / "result.json").write_text(json.dumps(_json_safe(report), indent=2, allow_nan=False) + "\n")
    if not report["complete"]:
        raise SystemExit("INVALID_SHARED_UPDATE_CONTROL")
    print("SHARED_UPDATE_COMPLETE", out, flush=True)


if __name__ == "__main__":
    main()
