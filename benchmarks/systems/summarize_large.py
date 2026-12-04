"""Aggregate measured Streamlx trials; keep cache, drafting and placement distinct."""
import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
import statistics


def read_json(path):
    return json.loads(path.read_text())


def summarize(root):
    rows, groups = [], defaultdict(list)
    outputs = []
    for trial_path in sorted(root.glob("*/pair-*-trial.json")):
        trial = read_json(trial_path)
        directory = trial_path.parent
        manifest = read_json(directory / "manifest.json")
        engine = read_json(directory / trial_path.name.replace("-trial", "-engine"))
        n = engine["completion_tokens"]
        hits, misses = engine["decode_hits"], engine["decode_misses"]
        disk = engine["darwin_decode_disk_read_bytes"]
        copy = directory / "copy.json"
        block = read_json(copy)["block"] if copy.exists() else trial["pair"]
        arm = re.sub(r"-block[0-9]+$", "", directory.name)
        row = {"arm": arm, "repo_id": manifest["model"], "revision": manifest["revision"],
               "pair": block, "cache": trial["cache_class"], "draft_head": engine["draft_head_loaded"],
               "prompt_tokens": engine["prompt_tokens"], "output_tokens": n,
               "token_ids_match_first": trial["matches_first_run"],
               "prefill_tps": engine["prefill_tokens_per_second"],
               "decode_tps": trial["token_interval_decode_tps"],
               "launch_ttft_s": engine["launch_to_first_token_seconds"],
               "first_visible_s": engine["launch_to_first_visible_seconds"],
               "itl_p50_ms": trial["itl_p50_ms"], "itl_p95_ms": trial["itl_p95_ms"],
               "peak_process_rss_bytes": engine["peak_process_rss_bytes"],
               "peak_mlx_bytes": engine["peak_mlx_bytes"],
               "disk_bytes_per_output_token": disk/n if disk is not None else None,
               "expert_bytes_per_output_token": engine["decode_bytes"]/n,
               "sidecar_bytes_per_output_token": engine["decode_pack_requested_bytes"]/n,
               "shard_bytes_per_output_token": engine["decode_shard_requested_bytes"]/n,
               "expert_hit_fraction": hits/(hits+misses) if hits+misses else None,
               "expert_fetch_s": engine["decode_fetch_seconds"],
               "expert_fetch_fraction_plain_decode": (engine["decode_fetch_seconds"] / engine["decode_seconds"]
                                                       if not engine["draft_head_loaded"] else None),
               "expert_request_GB_per_fetch_second": engine["decode_bytes"] / engine["decode_fetch_seconds"] / 1e9
                                                        if engine["decode_fetch_seconds"] > 0 else None,
               "mean_gpu_util_pct": trial["device_during_generation"]["mean_gpu_util_pct"],
               "sampled_system_joules_decode": trial["device_during_generation"].get("sampled_system_joules"),
               "energy_covered_decode_s": trial["device_during_generation"].get("system_energy_covered_s"),
               "sampled_system_joules_command": trial["device_during_command"].get("sampled_system_joules"),
               "energy_covered_command_s": trial["device_during_command"].get("system_energy_covered_s"),
               "cached_shard_bytes_before": trial["cached_before_bytes"]["shards"],
               "cached_sidecar_bytes_before": trial["cached_before_bytes"]["pack"],
               "swap_change_mib": trial["swap_after_mib"]-trial["swap_before_mib"]
               if None not in (trial["swap_before_mib"],trial["swap_after_mib"]) else None,
               "pressure_after": trial["pressure_after"]}
        output = {"arm":arm, "pair":block, "phase":trial["phase"], "model":manifest["model"],
                  "draft_head":engine["draft_head_loaded"]}
        for key in ("prompt_token_ids","token_ids","text"):
            payload = json.dumps(engine[key], ensure_ascii=False, separators=(",", ":")).encode()
            output[key+"_sha256"] = hashlib.sha256(payload).hexdigest()
        outputs.append(output)
        rows.append(row)
        groups[(row["arm"], row["cache"], row["draft_head"])].append(row)
    if not rows:
        raise ValueError("no completed trials found")
    with (root / "trials.csv").open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for output in outputs:
        model = output["model"]
        comparisons = [r for r in outputs if r["model"] == model and not r["draft_head"] and
                       r["arm"] in ("qwen-envoy","deepseek-envoy")]
        if comparisons:
            output["matches_external_greedy_reference"] = all(output[k] == comparisons[0][k] for k in
                ("prompt_token_ids_sha256","token_ids_sha256","text_sha256"))
    (root / "token-comparison.json").write_text(json.dumps(outputs,indent=2)+"\n")
    archived = {}
    for arm, source in [("qwen-envoy","decode-layouts-cold.json"),
                        ("deepseek-envoy","decode-deepseek-cold.json")]:
        original = root.parent.parent / source
        observed = root / arm / "pair-01-cold-engine.json"
        if observed.is_file() and original.is_file():
            prior = read_json(original)
            current = read_json(observed)
            checks = [r["token_ids"] == current["token_ids"] and r["text"] == current["text"]
                      for r in prior["runs"]]
            archived[arm] = {"archive_filename":source,"archive_revision":prior.get("revision"),
                             "archive_trials":len(checks),"matching_token_ids_and_text":sum(checks)}
    (root / "archived-comparison.json").write_text(json.dumps(archived,indent=2)+"\n")
    contrasts = []
    by = {(r["arm"], r["cache"], r["pair"]):r for r in rows}
    for r in rows:
        pair = r["pair"]
        if r["cache"].startswith("primed"):
            baseline = by.get((r["arm"], "cold_verified", pair))
            if baseline:
                contrasts.append({"contrast":"primed vs cold", "arm":r["arm"], "pair":pair,
                                  "phase":"within pair","decode_change_pct":
                                      100*(r["decode_tps"]/baseline["decode_tps"]-1)})
        if r["arm"] == "qwen-split-internal":
            baseline=by.get(("qwen-split-external",r["cache"],pair))
            if baseline:
                contrasts.append({"contrast":"internal sidecar vs external sidecar","arm":"qwen-crossover",
                                  "pair":pair,"phase":r["cache"],"decode_change_pct":
                                      100*(r["decode_tps"]/baseline["decode_tps"]-1)})
    with (root / "paired-contrasts.csv").open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=("contrast","arm","pair","phase","decode_change_pct"))
        w.writeheader()
        w.writerows(contrasts)
    descriptors = {"arm", "repo_id", "revision", "pair", "cache", "draft_head", "prompt_tokens",
                   "output_tokens", "token_ids_match_first"}
    metric_names = [key for key in rows[0] if key not in descriptors]
    summary = []
    for (arm,cache,draft), group in sorted(groups.items()):
        metrics = {}
        for name in metric_names:
            vals=[r[name] for r in group if r[name] is not None]
            if vals:
                metrics[name]={"n":len(vals),"median":statistics.median(vals),
                               "min":min(vals),"max":max(vals),"mean":statistics.mean(vals),
                               "sample_sd":statistics.stdev(vals) if len(vals)>1 else None}
        summary.append({"arm":arm,"cache":cache,"draft_head":draft,"trials":len(group),
                        "matches_first_in_arm":all(r["token_ids_match_first"] for r in group),
                        "metrics":metrics})
    (root / "summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    for r in summary:
        m=r["metrics"]["decode_tps"]
        print(r["arm"],r["cache"],r["trials"],round(m["median"],3),"tok/s")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    summarize(parser.parse_args().results)
