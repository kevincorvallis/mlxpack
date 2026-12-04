"""Tabulate request windows from the Nsight Systems extracts without averaging away first requests."""
import argparse
import csv
import json
from pathlib import Path


def rows(root):
    for path in sorted(root.glob("*/*/memcpy.json")):
        arm = path.parent.name
        gpu = path.parent.parent.name
        requests = json.loads(path.read_text())["requests"]
        names = [r["range_name"] for r in requests]
        if names != [f"streamlx-request-{i}" for i in range(3)]:
            raise ValueError(f"{path} does not contain all three ordered request windows")
        for i, request in enumerate(requests):
            timeline = request.get("timeline_ms", {})
            copies = {entry["kind"].lower(): entry for entry in request["copy_activity"]}
            wall = request["duration_ms"]
            row = dict(gpu=gpu, placement=arm, request=i, phase="first" if i == 0 else "repeat",
                       request_ms=wall, boundary_crossing_copies=request["boundary_crossing_copies"])
            for kind, title in [("host-to-device", "HtoD"), ("device-to-host", "DtoH"), ("device-to-device", "DtoD")]:
                entry = copies.get(kind, {})
                row[f"{title}_bytes"] = entry.get("bytes", 0)
                row[f"{title}_events"] = entry.get("count", 0)
            for field, output in [("gpu_kernel_union", "kernel"),
                                  ("explicit_HtoD_union", "HtoD"),
                                  ("kernel_and_HtoD_overlap", "kernel_HtoD_overlap"),
                                  ("kernel_or_any_explicit_copy_union", "kernel_or_any_copy"),
                                  ("graph_span_union", "graph_span"),
                                  ("traced_gpu_activity_span_union", "any_traced_gpu_span"),
                                  ("explicit_HtoD_overlap_kernel_or_graph_span", "HtoD_kernel_or_graph_overlap"),
                                  ("uncovered_by_traced_gpu_activity_spans", "outside_traced_gpu_spans")]:
                value = timeline.get(field)
                row[f"{output}_wall_pct"] = round(100 * value / wall, 4) if value is not None else None
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiling", type=Path, help="Directory containing GPU/placement/memcpy.json")
    args = parser.parse_args()
    data = list(rows(args.profiling))
    if not data:
        raise ValueError("No profiler extracts found")
    with (args.profiling / "request-windows.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


if __name__ == "__main__":
    main()
