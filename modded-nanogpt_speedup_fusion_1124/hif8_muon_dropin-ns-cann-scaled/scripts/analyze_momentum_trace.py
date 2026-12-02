"""Read actual local-pipeline device timestamps; overlap is not a speedup claim."""

import argparse
from collections import Counter
from decimal import Decimal
import hashlib
import json
from pathlib import Path


def union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def intersection(start, end, intervals):
    return sum(max(0., min(end, right) - max(start, left)) for left, right in intervals)


def analyze(trace_path, scope_path):
    raw = trace_path.read_bytes()
    data = json.loads(raw)
    events = data if isinstance(data, list) else data["traceEvents"]
    scope = json.loads(scope_path.read_text())
    if not scope.get("capture_complete") or scope.get("interference_detected") or not scope.get("flush_call_pairs_equal"):
        raise ValueError("capture incomplete/interfered or missing per-call eviction; reject this trace")
    hardware = {event["pid"] for event in events if event.get("name") == "process_name"
                and event.get("args", {}).get("name") == "Ascend Hardware"}
    device_events = [e for e in events if e.get("ph") == "X" and e.get("pid") in hardware]
    if not device_events:
        raise ValueError("no hardware task timestamps; host API ranges are insufficient")
    origin = min(Decimal(str(event["ts"])) for event in device_events)
    def interval(event):
        start = float(Decimal(str(event["ts"])) - origin)
        return start, start + float(event["dur"])
    tasks = []
    for event in device_events:
        start, end = interval(event)
        tasks.append({"name": event["name"], "stream": event["tid"], "start_us": start,
                      "duration_us": end - start, "task_type": event.get("args", {}).get("Task Type"),
                      "task_id": event.get("args", {}).get("Task Id")})
    tasks.sort(key=lambda task: task["start_us"])
    ranges = sorted((e for e in events if e.get("ph") == "X" and e.get("name", "").startswith("MUON_COMPLETE_STEP_")),
                    key=lambda event: Decimal(str(event["ts"])))
    producers = [task for task in tasks if task["name"] == "momentum_easyasc_producer"]
    matmuls = [task for task in tasks if "matmul" in task["name"].lower() and task["task_type"] == "MIX_AIC"]
    expected = scope["args"]["iterations"]
    if len(ranges) != expected or len(producers) != 4 * expected or len(matmuls) != 60 * expected:
        raise ValueError("missing expected 4 producers / 60 NS matmuls per complete local step")
    rows = []
    for event in ranges:
        left, right = interval(event)
        p = [task for task in producers if left <= task["start_us"] < right]
        ns = [task for task in matmuls if left <= task["start_us"] < right]
        if len(p) != 4 or len(ns) != 60:
            raise ValueError("device tasks do not lie inside the synchronized step range")
        ns_intervals = union((task["start_us"], task["start_us"] + task["duration_us"]) for task in ns)
        overlaps = [intersection(task["start_us"], task["start_us"] + task["duration_us"], ns_intervals) for task in p]
        total = sum(task["duration_us"] for task in p)
        rows.append({"range": event["name"], "range_start_us": left, "range_duration_us": right - left,
            "producer_start_us": p[0]["start_us"], "producer_duration_sum_us": total,
            "producer_overlap_ns_matmul_us": sum(overlaps),
            "producer_overlap_fraction": sum(overlaps) / total,
            "producer_streams": sorted({task["stream"] for task in p}),
            "ns_streams": sorted({task["stream"] for task in ns}),
            "first_ns_matmul_delay_us": ns[0]["start_us"] - p[0]["start_us"],
            "producers": [dict(task, overlap_ns_matmul_us=amount) for task, amount in zip(p, overlaps)]})
    return {"valid_device_timeline": True, "scope": "three local actual-Muon steps, same CANN NS; no HCCL/backward; profiler timings are not latency acceptance",
        "trace_sha256": hashlib.sha256(raw).hexdigest(), "trace_path": str(trace_path),
        "capture_scope_sha256": hashlib.sha256(scope_path.read_bytes()).hexdigest(),
        "capture_scope": scope, "origin_timestamp_us": str(origin), "hardware_tasks": tasks,
        "task_type_counts": dict(Counter(task["task_type"] for task in tasks)), "steps": rows,
        "interpretation": "Temporal intersection does not establish hidden latency or free vector resources. CPU ranges may include excluded eviction in flight. CANN26.2 device events lack cat=kernel; hardware process/task metadata is used instead."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--scope", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists(): p.error("preserve existing evidence; use a new output file")
    report = analyze(a.trace, a.scope)
    report["analyzer_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    a.output.write_text(json.dumps(report, indent=2) + "\n")
    for step in report["steps"]:
        print(step["range"], "producer_us", step["producer_duration_sum_us"], "intersection_us",
              step["producer_overlap_ns_matmul_us"], "fraction", step["producer_overlap_fraction"])


if __name__ == "__main__": main()
