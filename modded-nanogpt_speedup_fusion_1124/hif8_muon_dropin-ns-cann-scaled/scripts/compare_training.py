"""Align already-recorded training losses. Does not run a model/reference on CPU."""

import argparse
import csv
import json
import math
from pathlib import Path
import re
import statistics

METRICS = ("iteration_ms", "tokens_per_second", "peak_memory_mb")


def read_log(path, pattern=None, start=None, end=None, rank=0):
    regex = re.compile(pattern) if pattern else None
    if regex and not {"step", "loss"}.issubset(regex.groupindex):
        raise ValueError("--pattern needs named groups (?P<step>...) and (?P<loss>...)")
    records = {}
    for number, line in enumerate(Path(path).read_text(errors="replace").splitlines(), 1):
        if regex:
            match = regex.search(line)
            if not match:
                continue
            row = match.groupdict()
        else:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict) or "step" not in row or "loss" not in row:
                continue
        if row.get("rank") is not None and int(row["rank"]) != rank:
            continue
        step = int(row["step"])
        if (start is not None and step < start) or (end is not None and step > end):
            continue
        if step in records:
            raise ValueError("{}:{} repeats step {}; select one rank/loss stream or a narrower pattern".format(path, number, step))
        records[step] = {"loss": float(row["loss"])}
        for key in METRICS:
            if row.get(key) is not None:
                records[step][key] = float(row[key])
    if not records:
        raise ValueError("no matching loss records in {}; use JSONL step/loss or supply --pattern".format(path))
    return records


def stats(values):
    values = sorted(value for value in values if math.isfinite(value))
    if not values:
        return None
    return {"mean": statistics.mean(values), "median": statistics.median(values),
            "p95": values[max(0, math.ceil(.95 * len(values)) - 1)], "max": values[-1], "min": values[0]}


def compare(baseline, candidate, *, floor=1e-12, tail=50, limit=None, allow_unmatched=False):
    missing_baseline = sorted(set(candidate) - set(baseline))
    missing_candidate = sorted(set(baseline) - set(candidate))
    if (missing_baseline or missing_candidate) and not allow_unmatched:
        raise ValueError("step sets differ; select the same --start-step/--end-step window or explicitly use --allow-unmatched")
    steps = sorted(set(baseline) & set(candidate))
    if not steps:
        raise ValueError("baseline and candidate have no common steps")
    rows = []
    for step in steps:
        a, b = baseline[step]["loss"], candidate[step]["loss"]
        finite = math.isfinite(a) and math.isfinite(b)
        delta = b - a if finite else None
        relative = delta / max(abs(a), floor) if finite else None
        row = {"step": step, "baseline_loss": a if math.isfinite(a) else None,
               "candidate_loss": b if math.isfinite(b) else None, "finite": finite,
               "signed_difference": delta, "absolute_difference": abs(delta) if finite else None,
               "signed_relative_difference": relative, "absolute_relative_difference": abs(relative) if finite else None}
        for key in METRICS:
            row["baseline_" + key] = baseline[step].get(key)
            row["candidate_" + key] = candidate[step].get(key)
        rows.append(row)
    valid = [row for row in rows if row["finite"]]
    suffix = rows[-tail:]
    summary = {"matched_steps": len(rows), "first_step": steps[0], "last_step": steps[-1],
               "unmatched_baseline_steps": missing_candidate, "unmatched_candidate_steps": missing_baseline,
               "nonfinite_steps": [row["step"] for row in rows if not row["finite"]],
               "loss_difference_absolute": stats(row["absolute_difference"] for row in valid),
               "loss_difference_relative": stats(row["absolute_relative_difference"] for row in valid),
               "loss_signed_relative": stats(row["signed_relative_difference"] for row in valid),
               "tail_steps": len(suffix),
               "tail_mean_baseline_loss": stats(row["baseline_loss"] for row in suffix if row["finite"]),
               "tail_mean_candidate_loss": stats(row["candidate_loss"] for row in suffix if row["finite"]),
               "tail_signed_relative_difference": stats(row["signed_relative_difference"] for row in suffix if row["finite"]),
               "relative_denominator_floor": floor,
               "relative_limit": limit, "limit_metric": "max pointwise absolute relative loss difference",
               "acceptance": "not_set" if limit is None else "pending"}
    if limit is not None:
        summary["acceptance"] = "pass" if (len(valid) == len(rows) and
            summary["loss_difference_relative"]["max"] <= limit) else "fail"
    for key in METRICS:
        summary[key] = {name: stats(record[key] for step, record in source.items()
                                    if step in steps and key in record)
                        for name, source in [("baseline", baseline), ("candidate", candidate)]}
    return summary, rows


def write_plot(rows, output):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError("--plot requires matplotlib; install it in a separate analysis environment if desired") from error
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    valid = [row for row in rows if row["finite"]]
    x = [row["step"] for row in valid]
    axes[0].plot(x, [row["baseline_loss"] for row in valid], label="baseline", linewidth=1)
    axes[0].plot(x, [row["candidate_loss"] for row in valid], label="candidate", linewidth=1)
    axes[0].set_ylabel("Recorded training loss")
    axes[0].legend()
    axes[1].plot(x, [100 * row["signed_relative_difference"] for row in valid], linewidth=1)
    axes[1].axhline(0, color="gray", linewidth=.5)
    axes[1].set_ylabel("Signed relative difference (%)")
    axes[1].set_xlabel("Training step")
    for axis in axes:
        axis.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(output / "loss_comparison.png", dpi=160)
    fig.savefig(output / "loss_comparison.svg")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--control", help="optional second baseline run to quantify repeat-run noise")
    parser.add_argument("--pattern", help="regex with named step/loss groups; optional rank/metric groups")
    parser.add_argument("--output", required=True)
    parser.add_argument("--start-step", type=int)
    parser.add_argument("--end-step", type=int)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--tail-steps", type=int, default=50)
    parser.add_argument("--denominator-floor", type=float, default=1e-12)
    parser.add_argument("--relative-limit", type=float, help="optional threshold, e.g. 0.001 means 0.1%%; no default acceptance limit")
    parser.add_argument("--allow-unmatched", action="store_true")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if args.tail_steps < 1 or not math.isfinite(args.denominator_floor) or args.denominator_floor <= 0:
        parser.error("tail-steps and denominator-floor must be positive")
    if args.relative_limit is not None and (not math.isfinite(args.relative_limit) or args.relative_limit < 0):
        parser.error("relative-limit must be finite and >= 0")
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        parser.error("use a new/empty output directory to preserve previous comparisons")
    read = lambda path: read_log(path, args.pattern, args.start_step, args.end_step, args.rank)
    baseline, candidate = read(args.baseline), read(args.candidate)
    options = dict(floor=args.denominator_floor, tail=args.tail_steps, allow_unmatched=args.allow_unmatched)
    summary, rows = compare(baseline, candidate, limit=args.relative_limit, **options)
    summary["scope"] = "arithmetic on logged target-device losses; does not establish identical data/checkpoint or training convergence by itself"
    if args.control:
        summary["baseline_repeat_control"], _ = compare(baseline, read(args.control), **options)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "aligned_loss.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    if args.plot:
        write_plot(rows, output)
    print(json.dumps(summary, indent=2, allow_nan=False))
    if summary["acceptance"] == "fail" or summary["nonfinite_steps"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
