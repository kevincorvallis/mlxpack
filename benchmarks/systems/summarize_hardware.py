"""Summarize hardware trials and plot disk reads and memory copies. Requires matplotlib for the PNG.

    python3 benchmarks/systems/summarize_hardware.py benchmarks/results/systems-20261204

Keep one probe JSON per invocation in hardware/. Prefix filenames with trinity-, a100-,
or l4-. Name separate latency trials with "latency", or use the probe's random_only
parameter. Files without a measured hardware section do not count as observations.
"""

import argparse
import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

EXPERT_BYTES = 2_764_800


def volume_label(host, path, record):
    if host == "trinity":
        match = record["storage"].get("storage", {}).get("physical_disks", [])
        if len(match) == 1 and match[0].get("Internal") is True:
            return "Trinity · internal NVMe SSD"
        if len(match) == 1 and match[0].get("Internal") is False and "OWC" in match[0].get("MediaName", ""):
            return "Trinity · Envoy Ultra TB5 SSD"
        raise ValueError(f"Unrecognized Trinity volume in {path}")
    devices = record["storage"]["storage"].get("devices") or {}
    pending = list(devices.get("blockdevices", []))
    disks = []
    while pending:
        device = pending.pop()
        pending.extend(device.get("children", []))
        if device.get("type") == "disk":
            disks.append(device)
    if len(disks) == 1 and str(disks[0].get("model", "")).strip() in {"PersistentDisk", "nvme_card-pd"}:
        capacity_gib = disks[0]["size"] / (1 << 30)
        return f"{host.upper()} VM · {capacity_gib:g} GiB network PD"
    raise ValueError(f"Unrecognized guest storage device in {path}")


def load_observations(study):
    series = defaultdict(list)
    for path in sorted((study / "hardware").glob("*.json")):
        host = path.name.split("-", 1)[0].lower()
        if host not in ("trinity", "a100", "l4"):
            continue
        if not re.fullmatch(
                r"(trinity|a100|l4)-(memory|storage|internal|envoy|latency)"
                r"(-(?:internal|envoy|latency))?(?:-[0-9]+)?", path.stem):
            continue
        data = json.loads(path.read_text())

        def observe(medium, method, metric, unit, value, *, buf=None, qd=None, workers=None,
                    stream="", operations=None, duration=None, ratio=None):
            if value is None:
                return
            key = (host, medium, method, buf or 0, qd or 0, workers or 0, stream, metric, unit)
            series[key].append((value, operations, duration, ratio, path.name))
        cpu = data.get("cpu", {})
        if cpu.get("status") == "measured":
            for run in cpu["runs"]:
                for name in ["payload_GBps", "logical_read_plus_write_GBps"]:
                    observe("CPU memory", "memmove", name, "GB/s", run[name],
                            buf=cpu["buffer_bytes"], workers=run["workers"], duration=run["seconds"])
        gpu = data.get("gpu", {})
        if gpu.get("status") == "measured":
            medium = "Unified memory" if gpu.get("unified_memory") else "GPU memory / pinned host"
            for direction, run in gpu["runs"].items():
                for name in ["payload_GBps", "logical_read_plus_write_GBps"]:
                    observe(medium, "GPU copy", name, "GB/s", run.get(name), buf=gpu["buffer_bytes"],
                            stream=direction, operations=run["copies"], duration=run["seconds"])
        store = data.get("storage", {})
        if store.get("status") != "measured":
            continue
        medium = volume_label(host, path, data)
        trial_kind = "latency" if "latency" in path.stem or data["parameters"].get("random_only") else "throughput"
        for phase, run in store["sequential"].items():
            observe(medium, "sequential " + phase, "read_bandwidth", "GB/s", run["GBps"],
                    buf=run["block_bytes"], qd=run["queue_depth_limit"], operations=run["operations"],
                    duration=run["seconds"], ratio=run.get("storage_to_requested_ratio"))
        for run in store["random"]:
            kwargs = {"buf": run["block_bytes"], "qd": run["queue_depth_limit"],
                      "operations": run["operations"], "duration": run["seconds"],
                      "ratio": run.get("storage_to_requested_ratio")}
            # Keep throughput repeats distinct from dedicated, instrumented latency windows.
            if trial_kind == "throughput":
                observe(medium, "random read", "read_bandwidth", "GB/s", run["GBps"], **kwargs)
                observe(medium, "random read", "operations_per_second", "IOPS", run["IOPS"], **kwargs)
            latency = run.get("pread_latency")
            if latency:
                if latency["unit"] != "microseconds" or latency["samples"] != run["operations"]:
                    raise ValueError(f"Unexpected latency units or sample count in {path}")
                for p in ("p50", "p95", "p99"):
                    observe(medium, "random read latency", p, "us", latency[p], **kwargs)
    return series


def summarize(series):
    rows = []
    for key, entries in sorted(series.items()):
        host, medium, method, size, qd, workers, stream, metric, unit = key
        values, ops, seconds, ratios, sources = zip(*entries)
        counters = [r for r in ratios if r is not None]
        rows.append({
            "host": host, "medium": medium, "method": method, "buffer_or_read_bytes": size,
            "queue_depth_limit": qd or "", "cpu_workers": workers or "", "direction": stream,
            "metric": metric, "unit": unit, "trial_count": len(entries),
            "operation_count_total": sum(ops) if all(v is not None for v in ops) else "",
            "median": statistics.median(values), "mean": statistics.mean(values),
            "sample_sd": statistics.stdev(values) if len(values) > 1 else "",
            "min": min(values), "max": max(values),
            "window_seconds_min": min(seconds), "window_seconds_max": max(seconds),
            "min_process_storage_bytes_per_requested_byte": min(counters) if counters else "",
            "source_files": ";".join(sources)
        })
    return rows


def chart(rows, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    from matplotlib.patches import Patch

    # Rows use the measured disk class. No bandwidth ranking combines memory and storage.
    media = [r["medium"] for r in rows if r["method"].startswith("sequential")]
    ordered = sorted(set(media), key=lambda m: (not m.startswith("Trinity"),
                     "internal" not in m, m))
    if not ordered:
        raise ValueError("Cannot chart storage without a measured sequential read")
    hosts = [h for h in ("trinity", "a100", "l4") if any(
        r["host"] == h and r["method"] == "GPU copy" for r in rows)]
    fig, axes = plt.subplots(2, 3, figsize=(14.4, 8), sharey="row")
    fig.subplots_adjust(left=.21, right=.98, top=.795, bottom=.135, wspace=.22, hspace=1.05)
    palette = ["#1D7181", "#B65B25"]
    specs = [
        ("Sequential throughput", "GB/s  ·  higher is faster", "burst", "sustained",
         lambda r, j: r["method"] == ("sequential burst", "sequential sustained")[j], 1),
        ("Random expert throughput", "GB/s  ·  higher is faster", "depth 1", "depth 8",
         lambda r, j: r["method"] == "random read" and r["metric"] == "read_bandwidth"
         and r["buffer_or_read_bytes"] == EXPERT_BYTES and r["queue_depth_limit"] == (1, 8)[j], 1),
        ("Random expert p95 latency", "ms  ·  lower is faster", "depth 1", "depth 8",
         lambda r, j: r["method"] == "random read latency" and r["metric"] == "p95"
         and r["buffer_or_read_bytes"] == EXPERT_BYTES and r["queue_depth_limit"] == (1, 8)[j], .001),
    ]
    specs.extend([
        ("CPU memory copy", "GB/s payload  ·  higher is faster", "one worker", "eight workers",
         lambda r, j: r["method"] == "memmove" and r["metric"] == "payload_GBps"
         and r["cpu_workers"] == (1, 8)[j], 1),
        ("GPU memory copy", "GB/s  ·  higher is faster", "payload", "read + write",
         lambda r, j: r["method"] == "GPU copy" and r["direction"] == "device_to_device"
         and r["metric"] == ("payload_GBps", "logical_read_plus_write_GBps")[j], 1),
        ("Pinned host and GPU", "GB/s payload  ·  higher is faster", "host to GPU", "GPU to host",
         lambda r, j: r["method"] == "GPU copy" and r["metric"] == "payload_GBps"
         and r["direction"] == ("host_to_device", "device_to_host")[j], 1),
    ])
    for panel, (ax, (title, units, first, second, pick, scale)) in enumerate(zip(axes.flat, specs)):
        key, labels = ("medium", ordered) if panel < 3 else ("host", hosts)
        selected = [r for r in rows if any(pick(r, j) for j in range(2))]
        upper = max([r["max"] * scale for r in selected] + [1]) * 1.28
        any_data = False
        for j, label in enumerate((first, second)):
            for i, med in enumerate(labels):
                matches = [r for r in selected if r[key] == med and pick(r, j)]
                if not matches:
                    continue
                if len(matches) > 1:
                    raise ValueError(f"Incompatible trials for {med} / {title}. Check test sizes.")
                r = matches[0]
                val = r["median"] * scale
                y = len(labels) - 1 - i + (.135 if j == 0 else -.135)
                ax.barh(y, val, height=.185, color=palette[j], label=label if i == 0 else None)
                if r["trial_count"] > 1:
                    ax.plot([r["min"] * scale, r["max"] * scale], [y, y], color="#263B42",
                            linewidth=1.4)
                precision = ".2f" if panel < 3 else ".1f"
                ax.text(r["max"] * scale + upper * .025, y, format(val, precision), va="center",
                        fontsize=9, color="#24313B")
                any_data = True
        ax.set_title(title, loc="left", fontsize=14, fontweight="bold", pad=22, color="#23303B")
        ax.legend([Patch(color=c) for c in palette], [first, second], loc="lower left",
                  bbox_to_anchor=(-.02, 1.0), fontsize=8.5, frameon=False, ncol=2,
                  handlelength=.85, borderpad=0, handletextpad=.45, columnspacing=1.1)
        ax.set_xlabel(units, fontsize=10, labelpad=8)
        ax.set_xlim(0, upper)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DDDFDE", linewidth=.65)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#B8C0C4")
        ax.tick_params(axis="both", length=0, labelsize=9, pad=5)
        if panel == 5 and "trinity" in hosts:
            ax.text(upper * .025, len(hosts) - 1 - hosts.index("trinity"), "Shared memory",
                    va="center", fontsize=9, color="#627177")
        elif not any_data:
            ax.text(.5, .5, "No measured trials", ha="center", transform=ax.transAxes)
    for ax, names in [(axes[0, 0], ordered),
                      (axes[1, 0], [{"trinity": "M4 Max · Trinity", "a100": "A100 VM", "l4": "L4 VM"}[h]
                                     for h in hosts])]:
        ax.set_yticks(range(len(names)), labels=list(reversed(names)))
        ax.tick_params(axis="y", labelsize=10)
        ax.set_ylim(-.48, len(names) - .52)
    fig.text(.027,.97, "Storage reads and memory copies", size=22, weight="bold", color="#162B32", va="top")
    fig.text(.027,.921, "Storage", size=13, weight="bold", color="#162B32", va="top")
    fig.text(.027,.89, "4 MiB sequential reads and 2,764,800-byte random expert reads. Queue depth limits outstanding calls.",
             size=10, color="#414F54", va="top")
    fig.text(.027,.503, "Memory", size=13, weight="bold", color="#162B32", va="top")
    fig.text(.027,.473, "512 MiB buffers. Payload counts copied bytes once. Logical read + write counts both ends of a device copy.",
             size=10, color="#414F54", va="top")
    fig.text(.027,.048, "Bars show medians. Thin marks show the observed trial range. Zero means zero throughput or elapsed time. "
             "The CSV gives trial counts and sample standard deviations.",
             fontsize=9, color="#49575C")
    fig.savefig(target, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path, nargs="?", default=Path("benchmarks/results/systems-20261204"))
    args = p.parse_args()
    output = args.study / "analysis"
    output.mkdir(exist_ok=True)
    rows = summarize(load_observations(args.study))
    if not rows:
        p.error("no measured hardware trials")
    with (output / "hardware-summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    chart(rows, output / "hardware-overview.png")


if __name__ == "__main__":
    main()
