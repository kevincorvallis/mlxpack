"""Build the study matrix and resident control figure from archived JSON files."""
import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
STUDY = RESULTS / "systems-20261204"
ANALYSIS = STUDY / "analysis"
PINS = json.loads((STUDY / "large/model-identity.json").read_text())


def load(path):
    return json.loads(path.read_text())


def stats(values):
    values = [x for x in values if x is not None]
    if not values:
        return {}
    return {"n": len(values), "median": statistics.median(values),
            "sd": statistics.stdev(values) if len(values) > 1 else None,
            "min": min(values), "max": max(values)}


def archived():
    layout = load(ANALYSIS / "layout-summary.json")
    groups = list(layout["layout_studies"].items()) + [("qwen30b_tiers", layout["qwen30b_tiers"])]
    for study, group in groups:
        for arm, m in group["arm_statistics"].items():
            rate = m["visible_after_first_tok_s"]
            yield dict(model=group["model"], revision=group.get("revision"), host="M4 Max",
                       arm=arm, study=study, status="archived", decoding="greedy",
                       cache=group.get("cache_policy", group["settings"].get("os_file_cache_for_ssd_runs"))
                       if arm != "unified_ram" else "fresh process; all experts held",
                       prompt_tokens=group["outputs"]["prompt_tokens"],
                       output_tokens=group["outputs"]["completion_tokens"], n=rate["n"],
                       decode_tps=rate["median"], decode_sd=rate["sd"],
                       clock="visible after first / CLI decode window (includes finalization)",
                       source=group["raw"]["path"])
    for arm, m in layout["qwen30b_tiers"]["warm_resident_source_tok_s"].items():
        yield dict(model=layout["qwen30b_tiers"]["model"], host="M4 Max", study="qwen30b_tiers",
                   arm=arm, status="archived", cache="resident warm", decoding="greedy",
                   n=m["n"], decode_tps=m["median"], decode_sd=m["sd"],
                   clock="engine-reported warm decode", source=layout["qwen30b_tiers"]["raw"]["path"])
    speculative = defaultdict(list)
    for filename in ("chat-stock-first.json", "chat-packed-first.json", "chat-compact.json"):
        record = load(RESULTS / filename)
        for arm, group in record["arms"].items():
            for run in group["samples"]:
                speculative[(record["model"], arm, run["name"])].append((run, filename))
    for (model, arm, prompt), group in speculative.items():
        times = stats([r["server"]["decode_tps"] for r, _ in group])
        yield dict(model=model, host="M4 Max", study="served speculative " + prompt, arm=arm,
                   cache="zero prompt-cache hits; OS-managed file cache", decoding="native draft head",
                   status="archived", prompt_tokens=group[0][0]["usage"]["prompt_tokens"],
                   output_tokens=group[0][0]["usage"]["completion_tokens"], n=times["n"],
                   prefill_tps=statistics.median(r["server"]["prefill_tps"] for r,_ in group),
                   decode_tps=times["median"], decode_sd=times["sd"],
                   clock="engine-reported decode; first visible text measured separately",
                   source=" | ".join("benchmarks/results/" + f for _,f in group))


def large():
    if not (STUDY / "large/summary.json").exists():
        return
    with (STUDY / "large/trials.csv").open() as stream:
        trials = list(csv.DictReader(stream))
    additional_metrics = ("peak_process_rss_bytes", "peak_mlx_bytes", "disk_bytes_per_output_token",
                          "expert_bytes_per_output_token", "sidecar_bytes_per_output_token",
                          "shard_bytes_per_output_token", "expert_hit_fraction", "expert_fetch_s",
                          "expert_fetch_fraction_plain_decode", "mean_gpu_util_pct",
                          "sampled_system_joules_decode", "energy_covered_decode_s")
    for group in load(STUDY / "large/summary.json"):
        m = group["metrics"]
        trial = next(t for t in trials if t["arm"] == group["arm"] and t["cache"] == group["cache"])
        yield dict(model=trial["repo_id"], revision=trial["revision"], host="M4 Max",
                   study="checkpoint streaming", arm=group["arm"], status="measured",
                   decoding="native draft" if group["draft_head"] else "greedy",
                   cache=group["cache"], n=group["trials"], clock="first-to-last emitted token",
                   prompt_tokens=trial["prompt_tokens"], output_tokens=trial["output_tokens"],
                   prefill_tps=m["prefill_tps"]["median"], decode_tps=m["decode_tps"]["median"],
                   decode_sd=m["decode_tps"].get("sd",m["decode_tps"].get("sample_sd")),
                   ttft_s=m["launch_ttft_s"]["median"], ttft_scope="fresh process launch",
                   itl_p50_ms=m["itl_p50_ms"]["median"], itl_p95_ms=m["itl_p95_ms"]["median"],
                   source="benchmarks/results/systems-20261204/large/trials.csv",
                   disk_read_window="decode",
                   **{k: m.get(k, {}).get("median") for k in additional_metrics})


def controls():
    runs_by_group, summary = {}, {}
    reference = None
    for folder in sorted((STUDY / "control").iterdir()):
        if not (folder / "manifest.json").exists():
            if (folder / "failure.json").exists():
                failure = load(folder / "failure.json")
                runs_by_group[folder.name] = dict(
                    model="allenai/OLMoE-1B-7B-0125-GGUF", host=failure["host"],
                    arm=failure["placement"], study="identical GGUF", cache="unmeasured",
                    status=failure["reason"], n=0, source=str((folder / "failure.json").relative_to(RESULTS.parent.parent)))
            continue
        manifest = load(folder / "manifest.json")
        runs = [load(p) for p in sorted(folder.glob("request-*.json"))]
        identity = (manifest["weight_sha256"],manifest["expected_source"],manifest["input_ids"],
                    manifest["context"], manifest["output_tokens"], manifest["seed"], manifest["batch"],
                    manifest["draft"], manifest["prompt_cache"])
        if reference is None:
            reference = identity
        elif reference != identity:
            raise ValueError(f"unmatched control settings in {folder}")
        expected_files = manifest["replicates"] + 1
        if len(runs) != expected_files or sum(r["phase"] == "first_request" for r in runs) != 1:
            raise ValueError(f"incomplete trial group in {folder}")
        host = "M4 Max" if manifest["backend"] == "Metal" else folder.name.split("-")[0].upper()
        for phase in ("first_request", "resident_repeat"):
            records = [r for r in runs if r["phase"] == phase]
            if not records:
                continue
            metrics = {k:stats([r.get(k) for r in records]) for k in ("prefill_tps","client_decode_tps",
                       "ttft_s","itl_p50_ms","itl_p95_ms","request_disk_read_bytes","request_wall_s")}
            for k in {key for r in records for key in r["device"]}:
                metrics[k] = stats([r["device"].get(k) for r in records])
            first = [x for _,ids in records[0]["token_events"] for x in ids]
            key = f"{folder.name}/{phase}"
            decoding = manifest.get("decoding_mode", "greedy")
            placement = manifest.get("weight_placement", "resident")
            repack_disabled = manifest.get("weight_repack_disabled", False)
            threads = manifest.get("server_threads", 4)
            if repack_disabled and placement == "cpu-experts":
                placement = "cpu-experts (no repack)"
            log = (folder / "server.log").read_text(errors="replace")
            cache_log = re.findall(r"llama_moe_cache: (ubatch\s*[<>=]+\s*8): hits = (\d+), misses = (\d+) "
                                   r"\((\d+) on the CPU\), hit rate = ([\d.]+)%, uploaded = ([\d.]+) MiB", log)
            cache_stats = [dict(batch_class=tag.strip(), hits=int(h), misses=int(m),
                                cpu_misses=int(cpu), hit_pct=float(pct), uploaded_MiB=float(sent))
                           for tag,h,m,cpu,pct,sent in cache_log]
            summary[key] = dict(metrics=metrics, first_output_ids=first, decoding=decoding,
                                placement=placement, server_threads=threads, repack_disabled=repack_disabled, engine_cache_stats_entire_server=cache_stats,
                                all_repetitions_identical=manifest["all_output_tokens_equal"],
                                server_ready_s=manifest["server_ready_s"],
                                child_peak_rss_bytes=manifest["peak_child_rss_bytes"])
            device_metrics = ("peak_sampled_device_used_bytes", "mean_gpu_util_pct",
                              "nvml_request_gpu_joules", "sampled_system_joules",
                              "system_energy_covered_s", "pcie_rx_sampled_KB",
                              "pcie_tx_sampled_KB", "pcie_covered_s")
            disk_bytes = metrics["request_disk_read_bytes"].get("median")
            rate = metrics["client_decode_tps"]
            runs_by_group[key] = dict(model=manifest["model"], revision=manifest["revision"], host=host,
                  study="identical GGUF", arm=placement, server_threads=threads, repack_disabled=repack_disabled, decoding=decoding,
                  cache=phase, status="measured", n=len(records), prompt_tokens=len(manifest["input_ids"]),
                  output_tokens=manifest["output_tokens"], prefill_tps=metrics["prefill_tps"].get("median"),
                  decode_tps=rate.get("median"), decode_sd=rate.get("sd"), ttft_s=metrics["ttft_s"]["median"],
                  ttft_scope="request to preloaded server", itl_p50_ms=metrics["itl_p50_ms"].get("median"),
                  itl_p95_ms=metrics["itl_p95_ms"].get("median"),clock="first-to-last client token",
                  peak_child_rss_bytes=manifest["peak_child_rss_bytes"],
                  disk_bytes_per_output_token=disk_bytes / manifest["output_tokens"] if disk_bytes is not None else None,
                  disk_read_window="whole request, model already loaded",
                  source=str(folder.relative_to(RESULTS.parent.parent)),
                  **{k: metrics.get(k, {}).get("median") for k in device_metrics})
    ref = summary.get("metal-resident/resident_repeat", {}).get("first_output_ids")
    for evidence in summary.values():
        ids = evidence["first_output_ids"]
        first_difference = next((i for i,(a,b) in enumerate(zip(ids, ref or [])) if a != b), None)
        evidence["matches_metal_resident_ids"] = ids == ref
        evidence["first_different_output_position_one_based"] = (
            first_difference + 1 if first_difference is not None else None)
        if evidence["decoding"] == "token_id_grammar_replay" and (
                ids != ref or not evidence["all_repetitions_identical"]):
            raise ValueError("fixed output IDs differ from the Metal reference")
    (ANALYSIS / "control-summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    return list(runs_by_group.values())


def blocked():
    for pin in PINS:
        model = pin["repo_id"]
        yield dict(model=model, revision=pin["revision"], host="M4 Max", study="checkpoint streaming",
                   arm="whole checkpoint internal", status="insufficient internal free space", n=0,
                   source="benchmarks/results/systems-20261204/hardware/storage-inventory.json")
        for gpu in ("A100", "L4"):
            for arm in ("CPU/GPU offload","disk-backed experts"):
                yield dict(model=model, revision=pin["revision"], host=gpu, study="exact checkpoint",
                           arm=arm, status="no verified CUDA loader for exact encoding", n=0,
                           source="docs/systems-engines.md")


def plot(rows, decoding, filename):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    arms = [r for r in rows if r["cache"] == "resident_repeat" and r.get("decode_tps") is not None
            and r.get("decoding") == decoding and r.get("server_threads") == 4]
    order = {"resident": 0, "cpu-experts": 1, "cpu-experts (no repack)": 2, "expert-cache": 3}
    arms.sort(key=lambda r: (order.get(r["arm"], 4), ["M4 Max", "L4", "A100"].index(r["host"])))
    if not arms:
        return
    fig, ax = plt.subplots(figsize=(8.5, max(2.9,1.8+.46*len(arms))))
    colors = {"M4 Max":"#135b79", "A100":"#517631", "L4":"#916322"}
    for i,r in enumerate(arms):
        ax.barh(i,r["decode_tps"],color=colors.get(r["host"],"#686868"),height=.5)
        ax.errorbar(r["decode_tps"],i,xerr=r["decode_sd"] or 0,color="#272727",capsize=3)
        ax.annotate(f'{r["decode_tps"]:.1f}',(r["decode_tps"]+(r["decode_sd"] or 0),i),
                    xytext=(7,0),textcoords="offset points",va="center",fontsize=9)
    labels = []
    for r in arms:
        label = r["arm"].replace("cpu-experts", "CPU experts").replace("expert-cache", "256 MiB cache")
        if r["arm"] == "expert-cache" and r["repack_disabled"]:
            label += " (repack off)"
        labels.append(r["host"] + " · " + label)
    ax.set_yticks(range(len(arms)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0,max(r["decode_tps"]+(r["decode_sd"] or 0) for r in arms)*1.16)
    ax.set_xlabel("Generated tokens/s  ·  higher is faster")
    ax.spines[["top","right","left"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x",alpha=.18)
    title = "OLMoE decode · greedy generation" if decoding == "greedy" else "OLMoE decode · fixed output tokens"
    fig.suptitle(title,x=.03,ha="left",weight="bold",fontsize=16)
    caption = ("Identical weights and input IDs. Generated sequences can differ."
               if decoding == "greedy" else "Identical weights, input IDs and 64 grammar-forced output IDs.")
    fig.text(.03,.02,caption+" Whiskers show one sample SD.",fontsize=9)
    fig.tight_layout(rect=(0,.1,1,.94))
    fig.savefig(ANALYSIS / filename,dpi=180)
    plt.close(fig)


def main():
    control_rows = controls()
    records = [*control_rows,*large(),*archived(),*blocked()]
    fields = list(dict.fromkeys(k for r in records for k in r))
    with (ANALYSIS / "benchmark-matrix.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    plot(control_rows, "greedy", "control-decode.png")
    plot(control_rows, "token_id_grammar_replay", "control-replay.png")


if __name__ == "__main__":
    main()
