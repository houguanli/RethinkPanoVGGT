"""Render saved NPU loss values; performs no training/reference calculation."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.evidence / "result.json").read_text())
    if not report["complete"] or report["interference_detected"]:
        parser.error("cannot present an invalid run as accepted evidence")
    with (args.evidence / "loss.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    steps = [int(r["step"]) for r in rows]
    checks = report["loss_checks"]
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True, constrained_layout=True)
    colors = ("#1864ab", "#d9480f")
    labels = ("FP32 master + q-only forward", "HiF8+INT16 master + q-only forward")
    for key, color, label in zip(("fp32_master", "compact_master"), colors, labels):
        axes[0].plot(steps, [float(r[key]) for r in rows], color=color, lw=.8, alpha=.85, label=label)
        axes[1].plot([r["step"] for r in checks], [r["validation"][key] for r in checks],
                     color=color, lw=1.5, marker=".", label=label)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Training MSE (log)")
    axes[0].legend(frameon=False)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Validation MSE (log)")
    axes[2].plot(steps, [float(r["relative_difference"]) for r in rows], color="#868e96", lw=.7,
                 alpha=.7, label="Training relative difference (each step)")
    axes[2].plot([r["step"] for r in checks], [r["validation"]["relative_difference"] for r in checks],
                 color="#212529", marker=".", lw=1.2, label="Validation relative difference")
    axes[2].yaxis.set_major_formatter(PercentFormatter(xmax=1.))
    axes[2].set_ylabel("|B2 - B1| / |B1|")
    axes[2].set_xlabel("Training step")
    axes[2].legend(frameon=False, fontsize=9)
    for ax in axes:
        ax.grid(alpha=.2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    card = report["metadata"]["physical_card"]
    properties = report["metadata"]["properties"]
    device_name = properties.split("name='", 1)[-1].split("'", 1)[0]
    fig.suptitle("Master-storage lifecycle demo | same q-only weights, FP32 momentum, BF16 reference NS\n"
                 f"Physical NPU {card} / {device_name} | decoded FP32 matmul simulation, no speed claim", fontsize=11)
    for suffix in ("png", "svg"):
        fig.savefig(args.evidence / ("loss." + suffix), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
