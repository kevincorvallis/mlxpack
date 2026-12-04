"""Measure one pinned, accelerator-resident llama.cpp control on Metal or CUDA.

Example: python3 resident.py --server /path/to/llama-server --model /path/to/control.gguf \
    --backend Metal --out /path/to/new-directory
The runner owns its localhost server. It never downloads a model or starts a VM.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import resource
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

from telemetry import Sampler

CONTROL = json.loads(Path(__file__).with_name("control.json").read_text())
PROMPT = ("A laboratory records temperature, pressure, and humidity at noon each day. "
          "On Monday the instruments read 18 degrees, 1012 millibars, and 48 percent. "
          "On Tuesday they read 21 degrees, 1008 millibars, and 52 percent. "
          "Explain how to compare the two observations.\nAnswer:")


def write_json(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def percentile(values, fraction):
    values = sorted(values)
    pos = (len(values) - 1) * fraction
    return values[int(pos)] + (pos % 1) * (values[math.ceil(pos)] - values[int(pos)])


def steady_metrics(groups, expected):
    # Text can be buffered for UTF-8. A multi-token event has no per-token timestamp.
    if sum(len(ids) for _, ids in groups) != expected:
        raise ValueError("stream token count differs from server completion count")
    first, last = groups[0][0], groups[-1][0]
    single = all(len(ids) == 1 for _, ids in groups)
    gaps = [1000 * (b[0] - a[0]) for a, b in zip(groups, groups[1:])] if single else []
    return {"ttft_s": first, "client_decode_tps": (expected - 1) / (last - first)
            if single and len(groups) > 1 and last > first else None,
            "itl_p50_ms": percentile(gaps, .5) if gaps else None,
            "itl_p95_ms": percentile(gaps, .95) if gaps else None,
            "single_token_events": single}


def replay_reference(path):
    """Load a saved control sequence after checking its companion run manifest."""
    manifest_path = path.with_name("manifest.json")
    manifest = json.loads(manifest_path.read_text())
    request = json.loads(path.read_text())
    expected = {"model": CONTROL["repo_id"], "revision": CONTROL["revision"],
                "weight_sha256": CONTROL["sha256"], "expected_source": CONTROL["engine_commit"],
                "prompt": PROMPT, "output_tokens": 64, "draft": False}
    if any(manifest.get(k) != v for k, v in expected.items()):
        raise ValueError("replay reference manifest does not match the pinned control")
    if manifest.get("decoding_mode", "greedy") != "greedy":
        raise ValueError("the reference must come from a free-running greedy trial")
    prompt_ids = manifest["input_ids"]
    tokens = [token for _, group in request["token_events"] for token in group]
    if not prompt_ids or request["prompt_tokens"] != len(prompt_ids):
        raise ValueError("reference request and companion manifest disagree on prompt length")
    if request["completion_tokens"] != 64 or len(tokens) != 64:
        raise ValueError("reference request must contain exactly 64 output IDs")
    if any(type(token) is not int or token < 0 for token in [*prompt_ids, *tokens]):
        raise ValueError("reference token IDs must be nonnegative integers")
    return {"request_file": path.name, "request_sha256": file_hash(path),
            "manifest_sha256": file_hash(manifest_path), "input_ids": prompt_ids, "output_ids": tokens}


def completion(url, ids, replay=None):
    body = {"prompt": ids, "n_predict": 64, "temperature": 0, "seed": 1,
            "ignore_eos": replay is None, "cache_prompt": False, "stream": True, "return_tokens": True}
    if replay is not None:
        if ids != replay["input_ids"]:
            raise ValueError("server tokenization differs from the replay reference prompt IDs")
        body["grammar"] = "root ::= " + " ".join(f"<[{t}]>" for t in replay["output_ids"])
    req = urllib.request.Request(url + "/completion", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    start = time.perf_counter()
    groups, terminal = [], None
    with urllib.request.urlopen(req, timeout=120) as response:
        for line in response:
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            elapsed = time.perf_counter() - start
            event = json.loads(line[5:])
            if event.get("stop"):
                terminal = event
            elif event.get("tokens"):
                groups.append((elapsed, event["tokens"]))
    if not terminal or terminal.get("tokens_predicted") != 64:
        raise ValueError(f"incomplete generation: {terminal}")
    if replay is not None:
        generated = [token for _, group in groups for token in group]
        if generated != replay["output_ids"]:
            raise ValueError(f"forced replay differed from the reference: received {generated}")
    timing = terminal["timings"]
    if timing["prompt_n"] != len(ids):
        raise ValueError(f"prefill count {timing['prompt_n']} differs from {len(ids)} input IDs")
    return dict(steady_metrics(groups, 64), prompt_tokens=len(ids), completion_tokens=64,
                prefill_tps=timing["prompt_per_second"], timings=timing,
                token_events=groups, request_wall_s=time.perf_counter() - start)


def physical_read_bytes(pid):
    if sys.platform.startswith("linux"):
        data = dict(line.split(": ", 1) for line in Path(f"/proc/{pid}/io").read_text().splitlines())
        return int(data["read_bytes"])
    if sys.platform == "darwin":
        import ctypes
        # rusage_info_v2 uses the Darwin ABI, with a 16-byte UUID before 64-bit counters.
        # ri_diskio_bytesread follows the 16 v0/v1 counters.
        buffer = ctypes.create_string_buffer(1024)
        libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
        if libproc.proc_pid_rusage(pid, 2, ctypes.byref(buffer)) == 0:
            return int.from_bytes(buffer.raw[144:152], sys.byteorder)
    return None


def wait_ready(proc, url):
    for _ in range(600):
        if proc.poll() is not None:
            raise RuntimeError("llama-server exited. See server.log")
        try:
            with urllib.request.urlopen(url + "/health", timeout=1) as stream:
                if json.load(stream).get("status") == "ok":
                    return
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(.2)
    raise TimeoutError("server startup exceeded two minutes")


def run(args):
    replay = replay_reference(args.replay_reference) if args.replay_reference else None
    if args.model.stat().st_size != CONTROL["size_bytes"] or file_hash(args.model) != CONTROL["sha256"]:
        raise ValueError("resident control GGUF identity differs from the study pin")
    args.out.mkdir(parents=True, exist_ok=False)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    threads = getattr(args, "threads", 4)
    cmd = [str(args.server), "-m", str(args.model), "-lv", "4", "-ngl", "all", "-c", "2048", "-b",
           "512", "-ub", "512", "-np", "1", "-t", str(threads), "--host", "127.0.0.1",
           "--port", str(port), "--no-warmup", "--flash-attn", "off"]
    if args.placement != "resident":
        cmd.append("--cpu-moe")
    if args.placement == "expert-cache":
        cmd.extend(["--moe-cache-mib", "256", "--moe-cache-cpu-share", "0"])
    if args.no_repack:
        cmd.append("--no-repack")
    version = subprocess.run([str(args.server), "--version"], capture_output=True, text=True)
    manifest = {"model": CONTROL["repo_id"], "revision": CONTROL["revision"],
                "weight_sha256": CONTROL["sha256"], "bytes": CONTROL["size_bytes"],
                "expected_source": CONTROL["engine_commit"],
                "engine_version": version.stdout + version.stderr,
                "binary_sha256": file_hash(args.server), "command": cmd, "backend": args.backend,
                "decoding_mode": "token_id_grammar_replay" if replay else "greedy",
                "replay_reference": replay,
                "weight_placement": args.placement, "weight_repack_disabled": args.no_repack,
                "host": platform.platform(), "server_threads": threads, "prompt": PROMPT, "seed": 1, "batch": 1,
                "context": 2048, "ignore_eos": replay is None, "output_tokens": 64, "draft": False,
                "weight_cache": "server resident; GGUF verified before launch; OS cache uncontrolled",
                "prompt_cache": False, "replicates": args.repeats}
    runs = []
    start = time.perf_counter()
    log_path = args.out / "server.log"
    with log_path.open("xb", buffering=0) as log, Sampler() as telemetry:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_ready(proc, url)
            manifest["server_ready_s"] = time.perf_counter() - start
            log_text = log_path.read_text(errors="replace")
            match = re.search(r"offloaded (\d+)/(\d+) layers to GPU", log_text)
            if not match or match[1] != match[2] or int(match[1]) < 2:
                raise RuntimeError("full layer offload unconfirmed; see server.log")
            if not re.search(args.backend, log_text, re.IGNORECASE):
                raise RuntimeError("backend unconfirmed; see server.log")
            manifest["layers_offloaded"] = int(match[1])
            manifest["buffer_placement_log"] = [line for line in log_text.splitlines()
                                                 if "model buffer size" in line]
            if args.placement != "resident":
                cpu_buffers = re.findall(r"(?:CPU\w*|CUDA_Host)\s+model buffer size\s*=\s*([0-9.]+) MiB", log_text)
                if not cpu_buffers or sum(map(float, cpu_buffers)) < 2000:
                    raise RuntimeError("CPU expert buffer unconfirmed; inspect server.log")

            req = urllib.request.Request(url + "/tokenize", json.dumps({
                "content": PROMPT, "add_special": True}).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=5) as stream:
                ids = json.load(stream)["tokens"]
            manifest["input_ids"] = ids
            for i in range(args.repeats + 1):
                before = physical_read_bytes(proc.pid)
                energy_start = telemetry.nvml.energy_mj() if telemetry.nvml else None
                t0 = time.monotonic()
                result = completion(url, ids, replay)
                t1 = time.monotonic()
                energy_end = telemetry.nvml.energy_mj() if telemetry.nvml else None
                result["device"] = telemetry.summarize(t0, t1)
                result["device"]["nvml_request_gpu_joules"] = (
                    (energy_end - energy_start) / 1000
                    if None not in (energy_start, energy_end) and energy_end >= energy_start else None)
                result["monotonic_window_s"] = [t0, t1]
                after = physical_read_bytes(proc.pid)
                result["phase"] = "first_request" if i == 0 else "resident_repeat"
                result["request_disk_read_bytes"] = after - before if None not in (before, after) else None
                result["run"] = i
                write_json(args.out / f"request-{i:02}.json", result)
                runs.append(result)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    final_log = log_path.read_text(errors="replace")
    manifest["expert_cache_log"] = [line for line in final_log.splitlines()
                                     if re.search(r"MoE cache (size|is disabled)|llama_moe_cache:.*(hits|copied)", line, re.I)]
    if args.placement == "expert-cache":
        if not re.search(r"MoE cache size\s*=\s*[1-9]", final_log):
            raise RuntimeError("requested expert cache did not activate; see server.log")
    telemetry.write(args.out / "device.json")
    manifest["peak_child_rss_bytes"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024)
    # Peak over child processes also includes the much smaller telemetry helpers.
    comparison = [[v for _, group in r["token_events"] for v in group] for r in runs]
    manifest["all_output_tokens_equal"] = all(x == comparison[0] for x in comparison)
    write_json(args.out / "manifest.json", manifest)
    for key in ("prefill_tps", "client_decode_tps", "ttft_s", "itl_p50_ms", "itl_p95_ms"):
        values = [r[key] for r in runs[1:] if r[key] is not None]
        if values:
            print(f"{key} median {statistics.median(values):.4f} (n={len(values)})")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", required=True, type=Path)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--backend", choices=["CUDA", "Metal"], required=True)
    p.add_argument("--placement", choices=["resident", "cpu-experts", "expert-cache"],
                   default="resident", help="expert-cache requests a 256 MiB GPU expert cache")
    p.add_argument("--no-repack", action="store_true", help="keep host expert buffers in their original layout")
    p.add_argument("--replay-reference", type=Path, metavar="REQUEST_JSON",
                   help="force the token IDs from a greedy request with its sibling manifest.json")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--threads", type=int, choices=(1, 4), default=4, help="CPU worker count for the host-placement comparison")
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args()
    if args.repeats < 2:
        p.error("at least two measured repetitions are required")
    run(args)
