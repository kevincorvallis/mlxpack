"""Measure an exact Streamlx checkpoint on macOS in cold/primed process pairs."""
import argparse
from importlib.metadata import version
import hashlib
import json
import os
from pathlib import Path
import platform
import plistlib
import subprocess
import sys
import time

from telemetry import Sampler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks"))
from compare_pack import evict_file_cache, file_cache_bytes, swap_used_mib

PROMPT = "Write a Python function that returns the first duplicate in a list. Include one test."
CONFIG = {
    "Qwen3.8-Flash-Next-oQ4e-mtp": (48, 8),
    "DeepSeek-V4.1-Flash-1017-oQ2.5e-mtp": (24, 4),
}


def write_json(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


def check_identity(model, pin):
    shard_files = sorted(model.glob("*.safetensors"))
    wanted = {f["file"]: f for f in pin["files"]}
    if {p.name for p in shard_files} != {k for k in wanted if k.endswith(".safetensors")}:
        raise ValueError("weight shard names differ from the study pin")
    for name, ref in wanted.items():
        local = model / name
        metadata = model / ".cache/huggingface/download" / (name + ".metadata")
        rev, tag = metadata.read_text().splitlines()[:2]
        if (rev, tag, local.stat().st_size) != (pin["revision"], ref["download_etag"], ref["size"]):
            raise ValueError(f"checkpoint download metadata differs for {name}")
        if "local_sha256" in ref and hashlib.sha256(local.read_bytes()).hexdigest() != ref["local_sha256"]:
            raise ValueError(f"checkpoint content differs for {name}")
    return shard_files


def volume(path):
    mount = path
    while mount != mount.parent and mount.stat().st_dev == mount.parent.stat().st_dev:
        mount = mount.parent
    info = plistlib.loads(subprocess.check_output(["diskutil", "info", "-plist", str(mount)]))
    return {key: info.get(key) for key in ("VolumeName", "Internal", "BusProtocol", "FilesystemType")}


def pressure():
    return int(subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"]))


def quantile(values, p):
    if not values:
        return None
    a = sorted(values)
    k = (len(a) - 1) * p
    lo = int(k)
    return a[lo] + (k - lo) * (a[min(lo + 1, len(a) - 1)] - a[lo])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--identity", type=Path, required=True)
    ap.add_argument("--pairs", type=int, default=3)
    ap.add_argument("--draft-head", choices=["none", "auto"], default="none")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if platform.system() != "Darwin" or args.pairs < 1:
        ap.error("requires macOS and at least one pair")
    model, pack, out = args.model.resolve(), args.pack.resolve(), args.out.resolve()
    pins = {x["name"]: x for x in json.loads(args.identity.read_text())}
    pin = pins[model.name]
    shards = check_identity(model, pin)
    sidecar = pack / "experts.bin"
    info = json.loads((pack / "manifest.json").read_bytes())
    if (info.get("version"), info.get("layout"), info.get("payload_bytes")) != (3, "compact", sidecar.stat().st_size):
        raise ValueError("requires a complete compact v3 pack")
    if pressure() != 1:
        raise RuntimeError("host memory pressure is elevated before the run")
    tokens, budget = CONFIG[model.name]
    out.mkdir(parents=True, exist_ok=False)
    cmd = [sys.executable, "-B", "-u", "-m", "streamlx", "generate", str(model),
           "--prompt", PROMPT, "--max-tokens", str(tokens), "--budget-gib", str(budget),
           "--draft-head", args.draft_head, "--chat-template-args", '{"enable_thinking":false}']
    env = {**os.environ, "PYTHONPATH": str(ROOT), "HF_HUB_OFFLINE": "1",
           "STREAMLX_EXPERT_PACK": str(pack)}
    manifest = {"model": pin["repo_id"], "revision": pin["revision"],
                "shard_bytes": pin["shard_bytes"], "pack_layout": "compact-v3",
                "pack_bytes": sidecar.stat().st_size, "pack_manifest_sha256":
                    hashlib.sha256((pack / "manifest.json").read_bytes()).hexdigest(),
                "shards_volume": volume(model), "pack_volume": volume(pack),
                "on_same_volume": model.stat().st_dev == pack.stat().st_dev,
                "platform": platform.platform(), "mlx": version("mlx"), "mlx_lm": version("mlx-lm"),
                "mlx_vlm": version("mlx-vlm"), "runner_sha256": {
                    p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
                    for p in ("benchmarks/systems/large.py", "benchmarks/systems/telemetry.py",
                              "benchmarks/compare_pack.py", "streamlx/generate.py", "streamlx/reader.py")},
                "cmd_settings": cmd[7:], "batch": 1, "sampling": "greedy", "pairs": args.pairs,
                "timing": "Fresh process per request. TTFT includes interpreter and checkpoint loading. Prefill times synchronized prompt chunk forwards, excluding model loading, pool setup and first-token selection. ITL uses non-EOS token dispatch after detokenizer stdout flush.",
                "cache": "Cold uses file-scoped MS_INVALIDATE, verified with mincore before spawn. Each primed run follows its cold process on the same prompt; its file-page residency is measured. Engine state resets in every process.",
                "read_scopes": "Expert spans count requested bytes after merging. macOS rusage is process-attributed disk I/O across all files. It cannot distinguish physical reads by storage device.",
                "rss": "Lifetime process high-water resident bytes. MLX peak counts allocator bytes; shared memory makes adding these peaks invalid.",
                "energy": "Trapezoidal integral of macOS SMC PSTR whole-system watts from installed Stats, where available. Includes other workloads. macOS GPU-only energy unavailable.",
                "unavailable": {"pcie_host_to_gpu_bytes": "M4 Max has unified memory"}}
    write_json(out / "manifest.json", manifest)
    reference = None
    for pair in range(1, args.pairs + 1):
        for phase in ("cold", "primed"):
            prefix = f"pair-{pair:02}-{phase}"
            measure = evict_file_cache if phase == "cold" else file_cache_bytes
            cached = {"shards": sum(map(measure, shards)), "pack": measure(sidecar)}
            if phase == "cold" and any(cached.values()):
                write_json(out / (prefix + "-skipped.json"), {"reason": "file eviction incomplete", "cache": cached})
                break
            if pressure() != 1:
                raise RuntimeError("host memory pressure elevated between trials")
            state = {"cached_before_bytes": cached, "load_average_before": os.getloadavg(),
                     "swap_before_mib": swap_used_mib(), "pair": pair, "phase": phase}
            report = out / (prefix + "-engine.json")
            with Sampler(interval=.5) as sampler, (out / (prefix + ".log")).open("x") as log:
                start = time.perf_counter()
                run_env = {**env, "STREAMLX_LAUNCH_PERF_COUNTER": str(start)}
                subprocess.run([*cmd, "--report-json", str(report)], cwd=ROOT, env=run_env,
                               stdout=log, stderr=subprocess.STDOUT, check=True)
                end = time.perf_counter()
            data = json.loads(report.read_text())
            if data["expert_pack"] != str(sidecar) or data["completion_tokens"] < 2:
                raise ValueError("generator did not produce a comparable packed run")
            if args.draft_head == "auto" and not data["draft_head_loaded"]:
                raise RuntimeError("requested speculative arm could not load its native head")
            data["model"] = pin["repo_id"]
            data["expert_pack"] = "compact-v3/experts.bin"
            report.write_text(json.dumps(data, indent=2) + "\n")
            offsets = data["token_emission_offsets_from_model_start_s"]
            if len(offsets) != data["completion_tokens"]:
                raise ValueError("token dispatch count differs from the completion count")
            itls = [(b-a)*1000 for a,b in zip(offsets, offsets[1:])]
            emission_start = start + data["launch_to_first_token_seconds"]
            emission_end = emission_start + offsets[-1] - offsets[0]
            combined = (data["prompt_token_ids"], data["token_ids"], data["text"])
            if reference is None:
                reference = combined
            state.update(wall_s=end-start, swap_after_mib=swap_used_mib(),
                         load_average_after=os.getloadavg(), pressure_after=pressure(),
                         matches_first_run=combined == reference,
                         cache_class=("cold_verified" if phase == "cold" else
                                      "primed_partly_resident" if sum(cached.values()) else "primed_zero_resident"),
                         token_interval_decode_tps=(len(offsets)-1)/(offsets[-1]-offsets[0]),
                         itl_p50_ms=quantile(itls,.50), itl_p95_ms=quantile(itls,.95),
                         device_during_generation=sampler.summarize(emission_start, emission_end),
                         device_during_command=sampler.summarize(start, end))
            sampler.write(out / (prefix + "-device.json"))
            write_json(out / (prefix + "-trial.json"), state)
            print(prefix, state["cache_class"], round(state["token_interval_decode_tps"], 2),
                  state["matches_first_run"], flush=True)
            if not state["matches_first_run"]:
                print("Token streams diverged. Report the run separately.", file=sys.stderr)


if __name__ == "__main__":
    main()
