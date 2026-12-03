"""Run the short Qwen chat benchmark with a loaded, isolated compact-pack server."""
import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

import http_compare


def serve_instrumented():
    from streamlx import cli, serve
    original = serve.srv.stream_generate

    def pool_state(pools):
        groups = {}
        for p in pools.values():
            key = (p.n_slots, p.n_experts, p.expert_bytes)
            groups[key] = groups.get(key, 0) + 1
        return {"bytes": sum(p.n_slots * p.expert_bytes for p in pools.values()),
                "layers": len(pools), "groups": [
                    {"slots": s, "experts": n, "expert_bytes": w, "layers": qty}
                    for (s, n, w), qty in groups.items()]}

    def measured(*args, **kwargs):
        pools, reader = serve._STATE["pools"], serve._STATE["reader"]
        start = pool_state(pools)
        reads, volume = reader.reads, reader.bytes_read
        first, last = None, None
        try:
            for last in original(*args, **kwargs):
                if first is None:
                    first = pool_state(pools)
                yield last
        finally:
            observed = {"before_request": start, "first_token": first, "after_request": pool_state(pools),
                        "read_calls": reader.reads - reads, "bytes_requested": reader.bytes_read - volume,
                        "generation_tokens": last.generation_tokens if last else None,
                        "generation_tps": last.generation_tps if last else None}
            print("[http-benchmark] " + json.dumps(observed), file=sys.stderr, flush=True)

    serve.srv.stream_generate = measured
    del sys.argv[1]
    cli.main()


def ready(proc, url, log):
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited. See {log}")
        if "[streamlx] expert pools:" in log.read_text(errors="replace"):
            try:
                with urlopen(url, timeout=3) as response:
                    json.load(response)
                return
            except URLError:
                pass
        time.sleep(.1)
    raise TimeoutError("Model did not become ready")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--reference", type=Path)
    args = p.parse_args()
    source, model, pack = (path.resolve(strict=True) for path in (args.source, args.model, args.pack))
    target = args.out.resolve()
    target.mkdir(parents=True, exist_ok=False)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}/v1"
    command = [sys.executable, str(Path(__file__).resolve()), "--serve-instrumented", "serve", str(model),
               "--host", "127.0.0.1", "--port", str(port), "--budget-gib", "8",
               "--memory-gib", "24", "--draft-head", "none", "--chat-template-args",
               '{"enable_thinking":false}', "--kv-cache-dir", str(target/"kv"), "--kv-cache-gib", "0"]
    env = {k:v for k,v in os.environ.items() if not k.startswith("STREAMLX_")}
    env.update(PYTHONPATH=str(source), STREAMLX_EXPERT_PACK=str(pack), STREAMLX_LOOKUP="0",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
    log = target / "server.log"
    begin = time.monotonic()
    with log.open("x") as output:
        proc = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT, env=env)
        try:
            ready(proc, base + "/models", log)
            startup = time.monotonic() - begin
            receipt = http_compare.measure(base + "/chat/completions", model.name, args.label, None)
            for _ in range(100):
                if "[http-benchmark] " in log.read_text():
                    break
                time.sleep(.05)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    observed = next(json.loads(x.split("[http-benchmark] ",1)[1]) for x in log.read_text().splitlines()
                    if x.startswith("[http-benchmark] "))
    receipt["server_decode_tps"] = observed["generation_tps"]
    receipt["server_instrumentation"] = observed
    receipt["ready_before_request_s"] = startup
    receipt["engine_versions"] = {name: version(name) for name in ("mlx", "mlx-lm")}
    receipt["source_files_sha256"] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((source / "streamlx").glob("*.py"))
    }
    receipt["configuration"] = {"budget_gib": 8, "memory_gib": 24, "draft_head": "none",
                                "lookup": False, "kv_cache_gib": 0, "pack": "compact"}
    if args.reference:
        reference = json.loads(args.reference.read_bytes())
        receipt["matches_reference_utf8"] = receipt["output"].encode() == reference["output"].encode()
    (target / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(args.label, receipt["total_s"], receipt["server_decode_tps"],
          receipt["output_sha256"], observed["first_token"], flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--serve-instrumented"]:
        serve_instrumented()
    else:
        main()
