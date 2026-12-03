"""Replay the two December 2 coding requests on stock and packed Streamlx.

    python benchmarks/compare_chat.py MODEL PACK --stock-source STOCK --out NEW_DIR

Use Streamlx's Python environment. Both arms start their own loopback server.
They use separate empty prompt caches and the original 24 GiB memory limit.
The timer starts after the server has loaded the model and expert pools.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request


def code_prompt(prefix, base_score):
    code = '\n'.join(f'def {prefix}_{i}(items): return sum(x * {base_score + i} for x in items if x > {i})'
                     for i in range(73))
    return ('Review this generated Python module. Propose how to replace these functions '
            'with one tested function and describe two edge cases in detail. '
            'Use fewer than 120 words.\n```python\n' + code + '\n```')


def swap():
    return subprocess.check_output(["/usr/sbin/sysctl", "-n", "vm.swapusage"], text=True).strip()


def ready(proc, base, logfile):
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited: {proc.returncode}")
        if "[streamlx] expert pools:" in logfile.read_text(errors="replace"):
            try:
                with urllib.request.urlopen(base + "/v1/models", timeout=4) as reply:
                    json.load(reply)
                return
            except urllib.error.URLError:
                pass
        time.sleep(.25)
    raise TimeoutError("Server/model load timed out")


def sample(base, name, prompt):
    payload = {"model": "default_model", "stream": True, "temperature": 0,
               "stream_options": {"include_usage": True}, "max_tokens": 128,
               "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(base + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    pieces = []
    usage = first = finish = None
    with urllib.request.urlopen(req, timeout=360) as stream:
        for line in stream:
            line = line.decode().strip()
            if line == "data: [DONE]":
                break
            if not line.startswith("data: "):
                continue
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                finish = choice.get("finish_reason") or finish
                text = choice.get("delta", {}).get("content") or ""
                pieces.append(text)
                if first is None and text.strip():
                    first = time.perf_counter() - start
    elapsed = time.perf_counter() - start
    if not usage or first is None or not finish:
        raise RuntimeError("Incomplete stream")
    answer = "".join(pieces)
    return {"name": name, "first_text_s": first, "total_s": elapsed,
            "usage": usage, "finish": finish, "answer": answer,
            "answer_sha256": hashlib.sha256(answer.encode()).hexdigest(),
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}


def stats(line):
    template = (r"prefill (\d+) tok @ ([\d.]+) tok/s \| decode (\d+) tok @ "
                r"([\d.]+) tok/s \| miss ([\d.]+)% \| ([\d.]+) GB read "
                r"\| kv: (\d+) of (\d+) tok from SSD")
    match = re.search(template, line)
    if not match:
        raise ValueError(line)
    keys = ("prefill_tokens", "prefill_tps", "decode_tokens", "decode_tps",
            "miss_pct", "gb_read", "ssd_restored_tokens", "prompt_tokens")
    row = dict(zip(keys, map(float, match.groups())))
    for name, expression in (("peak_gib", r"peak ([\d.]+) GiB"),
                             ("pools_gib", r"pools ([\d.]+) GiB")):
        row[name] = float(re.search(expression, line)[1])
    drafts = re.search(r"drafts (\d+)/(\d+)", line)
    if drafts:
        row["draft_accepted"], row["draft_tried"] = map(int, drafts.groups())
    row["raw"] = line
    return row


def run(arm, args):
    root = args.out / arm
    root.mkdir()
    log = root / "server.log"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
               PYTHONUNBUFFERED="1", STREAMLX_RUN_METRICS_PATH=str(root / "recent-runs.sqlite3"))
    env.pop("STREAMLX_EXPERT_PACK", None)
    env["PYTHONPATH"] = str(args.stock_source if arm == "stock" else args.packed_source)
    if arm == "packed":
        env["STREAMLX_EXPERT_PACK"] = str(args.pack)
    cmd = [sys.executable, str(Path(__file__).resolve()), "--trace-server", "serve", str(args.model),
           "--host", "127.0.0.1", "--port", str(port),
           "--chat-template-args", '{"enable_thinking": false}', "--memory-gib", str(args.memory_gib),
           "--kv-cache-dir", str(root / "kv"), "--kv-cache-gib", "1", "--draft-head", "auto"]
    info = {"command": cmd, "source": env["PYTHONPATH"],
            "pack": env.get("STREAMLX_EXPERT_PACK"), "swap_before": swap(),
            "model": str(args.model), "samples": []}
    begin = time.perf_counter()
    with log.open("x") as stdout:
        proc = subprocess.Popen(cmd, env=env, stdout=stdout, stderr=subprocess.STDOUT)
        try:
            ready(proc, base, log)
            info["server_ready_s"] = time.perf_counter() - begin
            for name, coefficient in (("score", 2), ("measure", 101)):
                sample_result = sample(base, name, code_prompt(name, coefficient))
                info["samples"].append(sample_result)
                (root / "results.json").write_text(json.dumps(info, indent=2) + "\n")
                print(arm, name, sample_result["first_text_s"], sample_result["total_s"],
                      sample_result["usage"], flush=True)
            for _ in range(150):
                if log.read_text().count("[request-io]") == 2:
                    break
                time.sleep(.1)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=12)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    lines = log.read_text().splitlines()
    summaries = [stats(x) for x in lines if "[streamlx] prefill " in x]
    reads = [json.loads(x.split("[request-io] ")[1]) for x in lines if "[request-io] " in x]
    if len(summaries) != 2 or len(reads) != 2:
        raise RuntimeError("Missing server statistics. See " + str(log))
    for row, summary, io in zip(info["samples"], summaries, reads):
        row["server"] = {**summary, **io}
    info["swap_after"] = swap()
    (root / "results.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path, help="Local Qwen checkpoint")
    parser.add_argument("pack", type=Path, help="Existing expert pack for this checkpoint")
    parser.add_argument("--stock-source", type=Path, required=True, help="Unmodified Streamlx source")
    parser.add_argument("--packed-source", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Packed Streamlx source (default: this fork)")
    parser.add_argument("--out", type=Path, required=True, help="New directory for results and logs")
    parser.add_argument("--memory-gib", type=float, default=24, help="Memory limit on both servers")
    parser.add_argument("--order", choices=("stock-first", "packed-first"), default="stock-first",
                        help="Which layout runs first")
    args = parser.parse_args()
    for field in ("model", "pack", "stock_source", "packed_source", "out"):
        setattr(args, field, getattr(args, field).resolve())
    for source in (args.stock_source, args.packed_source):
        if not (source / "streamlx/serve.py").is_file():
            parser.error(f"Missing Streamlx source under {source}")
    if not args.model.is_dir() or not args.pack.is_dir():
        parser.error("Provide the local model and pack directories")
    if args.memory_gib <= 0:
        parser.error("Provide a positive memory limit")
    args.out.mkdir(parents=True, exist_ok=False)
    order = ("stock", "packed") if args.order == "stock-first" else ("packed", "stock")
    receipt = {"started_utc": datetime.now(timezone.utc).isoformat(), "order": order, "arms": {}}
    for arm in order:
        receipt["arms"][arm] = run(arm, args)
        (args.out / "results.json").write_text(json.dumps(receipt, indent=2) + "\n")
    old, new = (receipt["arms"][arm]["samples"] for arm in ("stock", "packed"))
    receipt["exact_visible_text"] = [a["answer"] == b["answer"] for a, b in zip(old, new)]
    receipt["zero_cached_tokens"] = all(
        row["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
        and row["server"]["ssd_restored_tokens"] == 0 for row in old + new
    )
    receipt["matched_usage"] = [a["usage"] == b["usage"] for a, b in zip(old, new)]
    receipt["finished_utc"] = datetime.now(timezone.utc).isoformat()
    (args.out / "results.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("Exact visible answers:", receipt["exact_visible_text"], "Zero cached tokens:",
          receipt["zero_cached_tokens"], "Matched usage:", receipt["matched_usage"], flush=True)
    return 0 if (all(receipt["exact_visible_text"]) and all(receipt["matched_usage"])
                 and receipt["zero_cached_tokens"]) else 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["--trace-server"]:
        # Import the selected server from this child process's PYTHONPATH.
        from streamlx import cli, serve

        original = serve.srv.stream_generate

        def measured(*args, **kwargs):
            reader = serve._STATE["reader"]
            before = reader.reads, reader.bytes_read
            try:
                yield from original(*args, **kwargs)
            finally:
                counters = {"read_calls": reader.reads - before[0],
                            "bytes_requested": reader.bytes_read - before[1]}
                print("[request-io] " + json.dumps(counters), file=sys.stderr, flush=True)

        serve.srv.stream_generate = measured
        del sys.argv[1]
        cli.main()
    else:
        raise SystemExit(main())
