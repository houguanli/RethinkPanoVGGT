"""Export measured data without developer paths or other users' process lists."""

import argparse
import hashlib
import json
from pathlib import Path
import re


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    args = parser.parse_args()
    raw = Path(args.input).read_bytes()
    data = json.loads(raw)
    if not data.get("complete") or data.get("interference_detected") or not data.get("flush_call_pairs_equal"):
        raise SystemExit("refuse to publish an incomplete/interfered result")
    metadata = data["metadata"]
    smi_lines = metadata["npu_smi_before"].splitlines()
    capacity = None
    for index, line in enumerate(smi_lines[:-1]):
        cells = [cell.strip() for cell in line.split("|")]
        if len(cells) > 2 and cells[1] == str(metadata["physical_card"]) and "Ascend" in cells[2]:
            matches = re.findall(r"/\s*(\d+)", smi_lines[index + 1])
            capacity = int(matches[-1]) if matches else None
            break
    if capacity is None:
        raise ValueError("cannot identify selected card's npu-smi HBM capacity")
    result = {"source_result_sha256": hashlib.sha256(raw).hexdigest(),
              "source_result_name": Path(args.input).name,
              "complete": True, "interference_detected": False, "flush_call_pairs_equal": True,
              "hardware": {"physical_card": metadata["physical_card"], "logical_card": metadata["logical_card"],
                           "properties": metadata["properties"].split(", uuid=")[0] + ")",
                           "runtime_total_memory_bytes": metadata["runtime_total_memory"],
                           "npu_smi_hbm_total_mib": capacity,
                           "torch": metadata["torch"], "torch_npu": metadata["torch_npu"]},
              "eviction_bytes": metadata["eviction_bytes"], "counts": data["counts"],
              "occupancy_monitor_samples": len(data["monitors"]),
              "runtime_source_sha256": data["runtime_source_sha256"],
              "kernel_build_identity": {key: value for key, value in data["build_identity"].items()
                                        if key not in {"python_prefix", "torch_npu_location"}},
              "limits": data["limits"], "integration_scope": data["integration_scope"],
              "accuracy": data["accuracy"], "timing": data["timing"],
              "checkpoint_fp32_migration": data["checkpoint_fp32_migration"],
              "sample_scope": "random NPU tensors; no real Pangu/FSDP/HSDP training or training loss measurement"}
    for key in ("long_run", "diagnostic_checks", "precision_gate_failures"):
        if key in data:
            result[key] = data[key]
    result["precision_threshold_passed"] = not bool(data.get("precision_gate_failures"))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("VALIDATION_DATA_EXPORTED", output)


if __name__ == "__main__":
    main()
