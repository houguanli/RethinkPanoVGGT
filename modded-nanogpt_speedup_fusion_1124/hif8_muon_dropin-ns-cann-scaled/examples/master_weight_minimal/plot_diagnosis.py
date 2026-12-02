"""Render saved NPU loss values; all deviation columns were computed on NPU."""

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
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.run_dir / "result.json").read_text())
    if not report["complete"] or report["interference_detected"]:
        parser.error("invalid/interfered runs must not be displayed as accepted evidence")
    data = report["backends"][0]
    with (args.run_dir / (data["backend"] + "_loss.csv")).open() as handle:
        curves = list(csv.DictReader(handle))
    steps = [int(row["step"]) for row in curves]
    styles = {"fp32": ("#1d4ed8", "FP32 master"), "int16": ("#dc2626", "HiF8+INT16 master"),
              "init_only": ("#64748b", "FP32 master, same reconstructed initial state"),
              "no_residual": ("#ca8a04", "HiF8 master, rho forced to zero")}
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True, constrained_layout=True)
    for name, (color, label) in styles.items():
        axes[0].plot(steps, [float(row[name]) for row in curves], color=color, alpha=.85, lw=.8, label=label)
        axes[1].plot([row["step"] for row in data["loss_checks"]],
                     [row["validation_loss"][name] for row in data["loss_checks"]],
                     color=color, marker=".", lw=1.2)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Training MSE (log)")
    axes[0].legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0., 1.015),
                   ncol=2, columnspacing=1.6)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Validation MSE (log)")
    axes[2].plot(steps, [float(row["relative_int16_vs_init_only"]) for row in curves],
                 color="#334155", alpha=.85, lw=.8)
    axes[2].yaxis.set_major_formatter(PercentFormatter(xmax=1.))
    axes[2].set_ylabel("Relative training-loss difference\nINT16 vs aligned-initial FP32")
    axes[2].set_xlabel("Training step")
    for ax in axes:
        ax.grid(alpha=.2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    source = report["args"]["initial_source"]
    card = report["metadata"]["physical_card"]
    fig.suptitle(f"CANN scale-add NS | initial source: {source} | physical NPU {card}\n"
                 "All arms use HiF8 weight codepoints; FP32 GEMM simulation, no full-model or timing claim", fontsize=11)
    for suffix in ("png", "svg"):
        fig.savefig(args.run_dir / ("diagnosis_loss." + suffix), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
