"""Plot the measured hardware trace, never a proposed or estimated schedule."""

import argparse
import json
from pathlib import Path
import re


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--preview", type=Path)
    a = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    data = json.loads(a.input.read_text())
    if not data.get("valid_device_timeline"):
        raise ValueError("only plot a verified device timeline")
    colors = {"momentum": "#DC6935", "NS matmul": "#3265A1", "NS preparation": "#B2B9C3", "master update": "#3C8973"}
    fig, axes = plt.subplots(len(data["steps"]), 1, figsize=(12, 6.8), sharex=True)
    limit = 0.
    for axis, step in zip(axes, data["steps"]):
        zero = step["producer_start_us"]
        upper = step["range_start_us"] + step["range_duration_us"]
        producer_stream, ns_stream = step["producer_streams"][0], step["ns_streams"][0]
        for task in data["hardware_tasks"]:
            if task["task_type"] not in {"AI_CORE", "AI_VECTOR_CORE", "MIX_AIC", "MIX_AIV"}:
                continue
            if not zero <= task["start_us"] < upper:
                continue
            start, width = (task["start_us"] - zero) / 1000., task["duration_us"] / 1000.
            name = task["name"]
            if name == "momentum_easyasc_producer": kind = "momentum"
            elif "matmul" in name.lower(): kind = "NS matmul"
            elif name.startswith(("aclnnInplaceMuls", "aclnnAdd_")): kind = "master update"
            else: kind = "NS preparation"
            row = 1 if task["stream"] == producer_stream else 0
            axis.broken_barh([(start, width)], (row - .23, .46), facecolors=colors[kind], linewidth=0)
            limit = max(limit, start + width)
        for index, task in enumerate(step["producers"]):
            axis.text((task["start_us"] - zero + task["duration_us"] / 2) / 1000., 1, str(index),
                      ha="center", va="center", fontsize=8, color="white", weight="bold")
        axis.set_yticks([1, 0], [f"Momentum  stream {producer_stream}", f"NS/update stream {ns_stream}"])
        axis.set_ylim(-.6, 1.65)
        axis.set_title(step["range"].replace("MUON_COMPLETE_STEP_", "Local step ") +
                       f"  |  momentum / NS matmul time intersection: {step['producer_overlap_fraction']:.1%}",
                       loc="left", fontsize=10, fontweight="bold")
        axis.grid(axis="x", color="#E4E8EE", linewidth=.7)
        axis.set_axisbelow(True)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0, labelsize=9)
    axes[-1].set_xlim(0, limit * 1.01)
    axes[-1].set_xlabel("Device time from first momentum kernel (ms)")
    strategy = data["capture_scope"]["args"].get("prefetch", "early")
    label = "Early prefetch" if strategy == "early" else "Prefetch after NS preparation"
    fig.suptitle(label + ": observed HiF8 momentum and CANN NS", fontsize=14, fontweight="bold", x=.02, ha="left")
    fig.legend(handles=[Patch(color=color, label=label) for label, color in colors.items()],
               loc="upper left", bbox_to_anchor=(.015, .955), ncol=4, frameon=False, fontsize=9)
    metadata = data["capture_scope"]["metadata"]
    card, capacity = metadata["physical_card"], "see captured npu-smi"
    lines = metadata["npu_smi_after_context"].splitlines()
    for index, line in enumerate(lines[:-1]):
        cells = [cell.strip() for cell in line.split("|")]
        if len(cells) > 2 and cells[1] == str(card) and "Ascend" in cells[2]:
            match = re.search(r"(\d+)\s*/\s*(\d+)\s*\|\s*$", lines[index + 1])
            if match: capacity = str(int(match.group(2)) // 1024) + " GiB"
    fig.text(.02, .016, f"Physical NPU {card} | 950PR_957b, {capacity} | four 4096 x 2048 matrices | no HCCL/backward\n"
             "Profiler diagnosis only. Time intersection does not establish hidden latency; formal timing remains separate.", fontsize=8, color="#4B5563")
    fig.subplots_adjust(left=.17, right=.98, top=.84, bottom=.13, hspace=.65)
    fig.savefig(a.output, format="svg", metadata={"Date": "2026-11-04", "Description": "Measured device tasks from pipeline_hardware_timeline_20261104.json; no estimated intervals."})
    if a.preview:
        fig.savefig(a.preview, dpi=150)
    print("MEASURED_TIMELINE_PLOT", a.output)


if __name__ == "__main__": main()
