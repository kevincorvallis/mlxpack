"""Rebuild the descriptive analysis of the archived StreamLx runs.

Run with a Python environment that already contains matplotlib:
    python benchmarks/systems/analyze_layouts.py
"""

import hashlib
import json
import statistics as stats
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "benchmarks" / "results"
OUTPUT = RESULTS / "systems-20261204" / "analysis"
LAYOUT_STUDIES = {
    "qwen48_cold": ("decode-layouts-cold", 3),
    "qwen48_os_managed": ("decode-layouts", 3),
    "qwen154_cold": ("decode-qwen-154tok-cold", 2),
    "deepseek24_cold": ("decode-deepseek-cold", 2),
}
TIER_STUDY = "tier-compare-qwen30b-cold"

METRICS = {
    "decode_seconds": "decode_seconds",
    "fetch_seconds": "decode_fetch_seconds",
    "expert_read_calls": "decode_reads",
    "expert_read_bytes": "decode_bytes",
    "process_decode_disk_read_bytes": "darwin_decode_disk_read_bytes",
    "peak_mlx_bytes": "peak_mlx_bytes",
    "load_and_prefill_seconds": "load_and_prefill_seconds",
    "whole_command_seconds": "wall_seconds",
    "expert_hits": "decode_hits",
    "expert_misses": "decode_misses",
    "shard_cache_bytes_at_start": "shard_cache_bytes",
    "pack_cache_bytes_at_start": "pack_cache_bytes",
}


def distribution(values):
    return {
        "n": len(values),
        "median": stats.median(values),
        "mean": stats.mean(values),
        "sd": stats.stdev(values) if len(values) > 1 else None,
        "min": min(values),
        "max": max(values),
    }


def source(stem):
    path = RESULTS / f"{stem}.json"
    return json.loads(path.read_bytes()), {
        "path": str(path.relative_to(ROOT)),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def measurements(row):
    n, seconds = row["completion_tokens"], row["decode_seconds"]
    steps = len(row["token_ids"]) - 1
    result = {name: row[key] for name, key in METRICS.items() if key in row}
    result.update({
        "source_tok_s": row["tokens_per_second"],
        "visible_after_first_tok_s": (n - 1) / seconds,
        "timed_steps_s_including_eos": steps / seconds,
        "expert_MB_per_timed_step": row["decode_bytes"] / 1e6 / steps,
        "process_disk_MB_per_timed_step": row["darwin_decode_disk_read_bytes"] / 1e6 / steps,
    })
    if "decode_hits" in row:
        lookups = row["decode_hits"] + row["decode_misses"]
        result["expert_hit_pct"] = 100 * row["decode_hits"] / lookups
    fetch = row.get("decode_fetch_seconds")
    if fetch:
        result["expert_GB_per_fetch_s"] = row["decode_bytes"] / 1e9 / fetch
        result["fetch_pct_of_decode"] = 100 * fetch / seconds
    if "swap_after_mib" in row:
        result["host_swap_change_MiB"] = row["swap_after_mib"] - row["swap_before_mib"]
    return result


def summarize(rows):
    per_metric = defaultdict(list)
    for row in rows:
        for key, value in measurements(row).items():
            per_metric[key].append(value)
    return {key: distribution(vals) for key, vals in per_metric.items()}


def within_block_effect(blocks, candidate, baseline):
    pairs = []
    for i, block in enumerate(blocks, 1):
        a, b = block[candidate], block[baseline]
        ma, mb = measurements(a), measurements(b)
        relative = {}
        for key in ("visible_after_first_tok_s", "whole_command_seconds", "expert_read_calls",
                    "expert_read_bytes", "fetch_seconds", "process_decode_disk_read_bytes"):
            if key in ma and mb.get(key):
                relative[key] = 100 * (ma[key] / mb[key] - 1)
        pairs.append({
            "block": i, "candidate_run": a["run"], "baseline_run": b["run"],
            "candidate_before_baseline": a["run"] < b["run"], "pct_change": relative,
        })
    summary = {k: distribution([x["pct_change"][k] for x in pairs]) for k in pairs[0]["pct_change"]}
    return {
        "candidate": candidate, "baseline": baseline, "pairs": pairs, "summary_pct": summary,
        "candidate_faster_pairs": sum(x["pct_change"]["visible_after_first_tok_s"] > 0 for x in pairs),
        "candidate_shorter_fetch_pairs": (
            sum(x["pct_change"]["fetch_seconds"] < 0 for x in pairs)
            if "fetch_seconds" in summary else None
        ),
    }


def audit_outputs(rows):
    first = rows[0]
    same = all(r["token_ids"] == first["token_ids"] and r["text"] == first["text"] for r in rows)
    if not same or not all(r["exact"] for r in rows):
        raise ValueError("Output tokens or text differ within this archived workload")
    return {"runs_checked": len(rows), "exact_ids_and_text": same,
            "completion_tokens": first["completion_tokens"], "token_id_count": len(first["token_ids"]),
            "prompt_tokens": first["prompt_tokens"]}


def layout_study(stem, span):
    data, raw = source(stem)
    rows = sorted(data["runs"], key=lambda r: r["run"])
    if [r["run"] for r in rows] != list(range(1, len(rows) + 1)) or len(rows) % span:
        raise ValueError("Unexpected run sequence")
    blocks = [{r["arm"]: r for r in rows[i:i+span]} for i in range(0, len(rows), span)]
    arms = list(blocks[0])
    if any(len(b) != span or set(b) != set(arms) for b in blocks):
        raise ValueError("Incomplete layout comparison block")
    comparisons = [("compact", "stock")]
    if "full" in arms:
        comparisons.extend([("full", "stock"), ("compact", "full")])
    return {
        "raw": raw, "model": data["model"], "revision": data["revision"],
        "settings": data["settings"], "pack_manifest_versions": data.get("pack_manifest_versions"),
        "extra_payload_bytes": data.get("extra_payload_bytes"), "cache_policy": data["file_cache"],
        "outputs": audit_outputs(rows),
        "arm_statistics": {arm: summarize([b[arm] for b in blocks]) for arm in arms},
        "paired_effects": {f"{a}_vs_{b}": within_block_effect(blocks, a, b) for a, b in comparisons},
    }


def tier_study():
    data, raw = source(TIER_STUDY)
    arms = data["runs"]
    arm_stats = {name: summarize(rows) for name, rows in arms.items()}
    warm = data["steady_state_unified_ram"]
    contrasts = {}
    for a, b in [("tb5_compact", "internal_compact"), ("tb5_stock", "internal_stock"),
                 ("tb5_compact", "tb5_stock"), ("internal_compact", "internal_stock")]:
        ma, mb = arm_stats[a], arm_stats[b]
        contrasts[f"{a}_vs_{b}"] = {
            k: 100 * (ma[k]["median"] / mb[k]["median"] - 1)
            for k in ("visible_after_first_tok_s", "whole_command_seconds", "expert_read_bytes",
                      "expert_read_calls", "fetch_seconds", "process_decode_disk_read_bytes")
        }
    return {
        "raw": raw, "model": data["model"], "revision": data.get("revision"),
        "settings": data["settings"], "drives": data["drives"],
        "outputs": audit_outputs([r for rows in arms.values() for r in rows]),
        "arm_statistics": arm_stats, "unpaired_ratio_of_medians_pct": contrasts,
        "warm_resident_source_tok_s": {
            "streamlx_all_held": distribution(warm["streamlx_all_held_runs_tps"]),
            "stock_mlx_lm": distribution(warm["stock_mlx_lm_runs_tps"]),
        },
        "warm_source_notes": warm["note"],
    }


def diagnostic_contrasts(studies, tier):
    cold = studies["qwen48_cold"]
    return {
        "cold_qwen_layout": {
            "condition_held": "Same model, prompt, 8 GiB expert cache, cold starting file cache and external drive, counterbalanced in blocks.",
            "observation": "Compact requests fewer reads than stock at similar logical byte volume. It also reduces fetch time versus full despite issuing more reads.",
            "compact_vs_stock": cold["paired_effects"]["compact_vs_stock"]["summary_pct"],
            "compact_vs_full": cold["paired_effects"]["compact_vs_full"]["summary_pct"],
            "limits": "The design identifies the joint layout effect. Request size, readahead, contiguous copying and realized IO overlap were not independently varied.",
        },
        "qwen30b_storage_device": {
            "condition_held": "Same workload, 2 GiB expert cache and cold SSD file cache for each device comparison within a layout.",
            "observations": {key: val for key, val in tier["unpaired_ratio_of_medians_pct"].items()
                             if key in ["tb5_compact_vs_internal_compact", "tb5_stock_vs_internal_stock"]},
            "limits": "Controller, media, link and device capacity change together. No host or SSD queue-depth samples survive.",
        },
        "cache_policy": {
            "median_ratio_os_managed_over_cold": {
                a: (studies["qwen48_os_managed"]["arm_statistics"][a]["visible_after_first_tok_s"]["median"]
                    / cold["arm_statistics"][a]["visible_after_first_tok_s"]["median"])
                for a in cold["arm_statistics"]
            },
            "limits": "Separate campaigns, unknown OS-managed starting residency, and no logged OS-managed pack versions. Descriptive association only.",
        },
        "resident_vs_tb5": {
            "median_ratio_fresh_resident_over_cold_compact":
                tier["arm_statistics"]["unified_ram"]["source_tok_s"]["median"] /
                tier["arm_statistics"]["tb5_compact"]["source_tok_s"]["median"],
            "median_ratio_warm_resident_over_cold_compact":
                tier["warm_resident_source_tok_s"]["streamlx_all_held"]["median"] /
                tier["arm_statistics"]["tb5_compact"]["source_tok_s"]["median"],
            "limits": "Expert residency, budget and all-held decode scheduling change together. Warm runs also change process lifetime. No isolated hardware-only speedup.",
        },
    }


def save_chart(fig, name):
    fig.savefig(OUTPUT / (name + ".png"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def layouts_chart(studies):
    specs = [
        ("qwen48_cold", "compact_vs_stock", "Qwen3.8, 48 tokens · cold", "Compact vs stock"),
        ("qwen48_os_managed", "compact_vs_stock", "Qwen3.8, 48 tokens · OS-managed", "Compact vs stock"),
        ("qwen154_cold", "compact_vs_stock", "Qwen3.8, 154 tokens · cold", "Compact vs stock"),
        ("deepseek24_cold", "compact_vs_stock", "DeepSeek, 24 tokens · cold", "Compact vs stock"),
        ("qwen48_cold", "compact_vs_full", "Qwen3.8, 48 tokens · cold", "Compact vs full"),
        ("qwen48_os_managed", "compact_vs_full", "Qwen3.8, 48 tokens · OS-managed", "Compact vs full"),
    ]
    fig, ax = plt.subplots(figsize=(10.4, 5.5))
    fig.subplots_adjust(left=.365, right=.965, top=.80, bottom=.17)
    fig.text(.035, .95, "How much did compact packing change decode speed?", size=18, weight="bold")
    fig.text(.035, .893, "M4 Max / external Thunderbolt 5 SSD. Each circle is one counterbalanced block. Diamonds mark medians.", size=10)
    ax.axvline(0, color="#626d77", lw=1)
    colors = {"Compact vs stock": "#11716e", "Compact vs full": "#8d4b24"}
    labels = []
    for i, (key, comparison, label, subtitle) in enumerate(specs):
        item = studies[key]["paired_effects"][comparison]
        values = [p["pct_change"]["visible_after_first_tok_s"] for p in item["pairs"]]
        median = stats.median(values)
        color = colors[subtitle]
        offsets = [(j - (len(values)-1)/2) * .055 for j in range(len(values))]
        ax.hlines(i, min(values), max(values), color=color, lw=1, alpha=.5)
        ax.scatter(values, [i + o for o in offsets], s=28, marker="o", facecolors="white", edgecolors=color, linewidth=1, zorder=2)
        ax.scatter(median, i, s=45, marker="D", color=color, zorder=3)
        labels.append(f"{label}\n{subtitle}  ·  n = {len(values)}")
    ax.set_yticks(range(len(specs)), labels, fontsize=9.2)
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0, pad=9)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}%"))
    ax.set_xlabel("Change in post-first-token throughput  ·  0% = tie  ·  higher favors compact", fontsize=10)
    ax.grid(axis="x", alpha=.15)
    fig.text(.035, .028, "Dots show repeat variation on one prompt per workload. The ranges are observed values, not confidence intervals.", size=9, color="#42515c")
    save_chart(fig, "paired-layout-effects")


def tier_chart(tier):
    fig, ax = plt.subplots(figsize=(9.1, 5.3))
    fig.subplots_adjust(left=.30, right=.90, top=.80, bottom=.20)
    fig.text(.04,.95, "Qwen3-30B decode speed across memory tiers", size=18, weight="bold")
    fig.text(.04,.89, "M4 Max / 128 output tokens. Dots mark medians. Lines span the slowest and fastest reported run.", size=10)
    specs = [
        ("Internal SSD · stock", tier["arm_statistics"]["internal_stock"]["source_tok_s"]),
        ("Internal SSD · compact", tier["arm_statistics"]["internal_compact"]["source_tok_s"]),
        ("Thunderbolt 5 SSD · stock", tier["arm_statistics"]["tb5_stock"]["source_tok_s"]),
        ("Thunderbolt 5 SSD · compact", tier["arm_statistics"]["tb5_compact"]["source_tok_s"]),
        ("Unified RAM · fresh process", tier["arm_statistics"]["unified_ram"]["source_tok_s"]),
        ("Unified RAM · warm process", tier["warm_resident_source_tok_s"]["streamlx_all_held"]),
    ]
    for i, (_, s) in enumerate(specs):
        color = "#11716e" if i < 4 else "#234d80"
        ax.hlines(i, s["min"], s["max"], color=color, lw=2)
        ax.scatter(s["median"], i, s=50, color=color, zorder=2)
        digits = 1 if s["median"] >= 100 else 2
        ax.annotate(f'{s["median"]:.{digits}f}', (s["max"], i), xytext=(8,0), textcoords="offset points", va="center", size=9)
    ax.set_xscale("log"); ax.set_xlim(3.4,195)
    ticks = [4, 6, 10, 20, 40, 80, 120]
    ax.set_xticks(ticks, [str(t) for t in ticks]); ax.minorticks_off()
    ax.set_yticks(range(len(specs)), [f"{name}  ·  n = {s['n']}" for name, s in specs], fontsize=9)
    ax.tick_params(axis="y", length=0, pad=8); ax.invert_yaxis(); ax.grid(axis="x", alpha=.2)
    ax.set_xlabel("Source-reported tokens/s (log scale)  ·  higher is faster", fontsize=10)
    fig.text(.04,.035,"SSD arms used a 2 GiB expert pool and started with an evicted file cache. Resident arms held all experts.\nThe warm series contains four rates after one discarded warmup. These conditions change more than the storage device.", size=9, color="#42515c")
    save_chart(fig, "qwen30b-memory-tiers")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    studies = {key: layout_study(stem, span) for key, (stem, span) in LAYOUT_STUDIES.items()}
    tier = tier_study()
    report = {
        "schema_version": 1,
        "scope": "One M4 Max and one prompt per workload. No comparison across GPU architectures.",
        "methods": [
            "First token comes from prefill. Visible-after-first rate = (completion_tokens - 1) / decode_seconds. Timed step rate = (len(token_ids) - 1) / decode_seconds. The 154-visible-token runs include one extra timed EOS step. Decode_seconds includes emission overhead. No per-token timestamps survive.",
            "Each statistic uses run-level quantities. SD is descriptive sample standard deviation (n - 1); ranges are observed min/max. No confidence intervals or population inference.",
            "Layout effects pair runs in contiguous complete permutation blocks (three arms) or adjacent counterbalanced AB/BA blocks (two arms). Percent changes use the baseline in that block. Positive throughput is faster. Negative time, read counts or bytes mean fewer.",
            "Qwen30B tier logs group runs by arm. Without verified chronology, effects are unpaired ratios of arm medians. Warm steady-state rates have no raw timestamps or token lists; retain only source-reported rates and their descriptive statistics.",
            "Expert bytes count logical reader requests. Process disk bytes come from macOS proc_pid_rusage. Expert hits count expert-cache lookups. Byte counts cannot identify NAND traffic or OS cache hits. Reported fetch time is engine instrumentation, not device-only latency.",
            "Peak MLX bytes describe allocator peak. Host swap changes are system-wide observations. Whole-command latency includes process startup and teardown.",
        ],
        "exclusions": [
            "No raw run was excluded within the five selected files. The cold stock 48-token first run had a long startup and a host swap increase; it remains in the data.",
            "The OS-managed 48-token file does not record expert-cache hits, misses, start cache residency, or fetch seconds. Missing values stay absent.",
            "decode-pilot.json used an earlier two-layout pilot. chat-*.json and omlx-http.json used served requests with different engines, settings or drafting. They are excluded from the layout and tier comparisons.",
            "Do not pool the 24-, 48-, 128- and 154-token workloads. Pool budgets, model shapes, cache policies and warmup also differ. SSD fit and engine constraints exclude a cold/warm inference for larger architectures from the Qwen30B warm arm.",
        ],
        "layout_studies": studies, "qwen30b_tiers": tier,
        "diagnostic_contrasts": diagnostic_contrasts(studies, tier),
    }
    (OUTPUT / "layout-summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,
                         "axes.spines.left":False,"axes.edgecolor":"#a6acb1","text.color":"#1c2e3b",
                         "axes.labelcolor":"#1c2e3b","xtick.color":"#48555c","ytick.color":"#29343d"})
    layouts_chart(studies)
    tier_chart(tier)


if __name__ == "__main__":
    main()
