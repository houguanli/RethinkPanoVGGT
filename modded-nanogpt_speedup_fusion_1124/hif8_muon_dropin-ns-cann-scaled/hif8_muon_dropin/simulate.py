"""EasyASC value-model probe, explicitly not an A5/CANN hardware acceptance."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=["a5", "a5pr"], default="a5")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "result.json").exists():
        parser.error("use a new output directory")
    os.environ["_HIF8_MUON_COMPILE_TARGET"] = args.target
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root / "_vendor"))
    import torch
    torch.set_num_threads(1)
    from .hardware import PROFILES
    api = __import__(PROFILES[args.target]["api"], fromlist=["OpExec"])
    from easyasc.simulator import SimulatorConfig
    from easyasc.dtypehelper.hif8_codec import fp32_to_hif8, hif8_to_fp32
    from .kernels.muon_producer import momentum_easyasc_producer
    # The value model runs one simulated core. This covers all rows of these
    # small inputs, but does not validate a 32-core launch or hardware timing.
    momentum_easyasc_producer._simulator_config = SimulatorConfig(core_count=1, torch_num_threads=1)
    op = api.OpExec(momentum_easyasc_producer, str(output / "simulator"), simulator=True)
    torch.manual_seed(20261103)
    report = {"target_profile": args.target, "simulation_cores": 1, "complete": False, "cases": [],
              "scope": "EasyASC Python value model; CPU log/exp/div; NOT target A5/CANN9.2 precision or performance acceptance"}
    sources = [Path(__file__), root / "kernels/muon_producer.py", root / "kernels/_api.py",
               root / "_vendor/easyasc/simulator/pipe_micro.py", root / "_vendor/easyasc/dtypehelper/hif8_codec.py"]
    report["source_sha256"] = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    for magnitude in (0.0, 1e-30, 1e-18, 1e-15, .01):
        gradient = torch.randn((8, 128), dtype=torch.float32) * magnitude
        gradient[0].zero_()  # Entire zero group; remaining rows include signs.
        q = torch.zeros((8,128), dtype=torch.uint8)
        scales = torch.zeros((1,8), dtype=torch.float32)
        reference_q, reference_scales = q.clone(), scales.clone()
        for step in range(1, args.steps + 1):
            decoded = (hif8_to_fp32(q) * scales.mT).bfloat16().float()
            decoded = decoded.sign() * decoded.abs().pow(.4)
            buffer = decoded * .95 + gradient
            expected = (gradient + .95 * buffer).bfloat16()
            independent = (hif8_to_fp32(reference_q) * reference_scales.mT).bfloat16().float()
            independent = independent.sign() * independent.abs().pow(.4)
            independent_buffer = independent * .95 + gradient
            cumulative_expected = (gradient + .95 * independent_buffer).bfloat16()
            companded = (independent_buffer.sign() * independent_buffer.abs().pow(2.5)).bfloat16().float()
            reference_scales = (companded.abs().amax(dim=-1, keepdim=True) / 15.0).mT.contiguous()
            divisor = torch.where(reference_scales.mT != 0, reference_scales.mT, torch.ones_like(reference_scales.mT))
            reference_q = fp32_to_hif8(companded / divisor, saturate=True, round_mode="CAST_ROUND")
            qnew, snew = torch.empty_like(q), torch.empty_like(scales)
            actual = torch.empty_like(gradient, dtype=torch.bfloat16)
            qnew, snew, actual = op(q, scales, gradient, qnew, snew, actual, 8, .95, 15.0)
            finite = bool(torch.isfinite(actual).all() & torch.isfinite(snew).all() &
                          ~((qnew == 0x80) | (qnew == 0x6f) | (qnew == 0xef)).any())
            row = {"magnitude": magnitude, "step": step, "finite": finite,
                   "ns_input_relative_l2": float((actual.float()-expected.float()).norm()/(expected.float().norm()+1e-30)),
                   "cumulative_relative_l2": float((actual.float()-cumulative_expected.float()).norm()/(cumulative_expected.float().norm()+1e-30)),
                   "reference_q_match_fraction": float((qnew == reference_q).float().mean())}
            report["cases"].append(row)
            print("SIMULATOR_CASE", row, flush=True)
            if not finite:
                (output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
                raise FloatingPointError("value-model nonfinite output; see result.json")
            q, scales = qnew, snew
    report["complete"] = True
    (output / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("SIMULATOR_DIAGNOSTIC_PASSED; TARGET_NPU_NOT_VALIDATED", output, flush=True)


if __name__ == "__main__":
    main()
