"""Run one Qwen chat request against a fresh, local oMLX release server."""

import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--cli", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--label", required=True)
    ap.add_argument("--port", type=int, default=18772)
    args = ap.parse_args()
    model = args.model.resolve(strict=True)
    if not (model / "config.json").is_file():
        ap.error("Checkpoint must contain config.json")
    target = args.out.resolve()
    target.mkdir(mode=0o700, parents=True, exist_ok=False)
    state = target / "state"
    state.mkdir()
    models = target / "models"
    models.mkdir()
    (models / args.model.name).symlink_to(model, target_is_directory=True)
    settings = {
        "moe_expert_offload_enabled": True, "moe_expert_offload_resident_fraction": 0.125,
        "qwen4_ple_ssd_offload": True, "mtp_enabled": False, "vlm_mtp_enabled": False,
        "dflash_enabled": False, "enable_thinking": False, "temperature": 0.0,
        "repetition_penalty": 1.0,
    }
    (state / "model_settings.json").write_text(json.dumps({"version": 3, "models": {
        args.model.name: settings
    }}, indent=2))
    command = [str(args.cli.resolve(strict=True)), "serve", "--base-path", str(state),
               "--model-dir", str(models), "--headless", "--host", "127.0.0.1",
               "--port", str(args.port), "--memory-guard-gb", "24",
               "--max-concurrent-requests", "1", "--no-cache", "--no-hf-cache"]
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "HF_HOME": str(target / "hf"), "XDG_CACHE_HOME": str(target / "cache"),
           "MPLCONFIGDIR": str(target / "matplotlib"), "PYTHONUNBUFFERED": "1"}
    base = "http://127.0.0.1:" + str(args.port)
    with socket.socket() as check:
        check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        check.bind(("127.0.0.1", args.port))
    client = Path(__file__).with_name("http_compare.py")
    log = target / "server.log"
    with log.open("xb") as output:
        proc = subprocess.Popen(command, env=env, stdout=output, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            until = time.monotonic() + 240
            while time.monotonic() < until:
                if proc.poll() is not None:
                    raise RuntimeError(f"oMLX exited with {proc.returncode} during startup")
                try:
                    with urlopen(base + "/v1/models", timeout=3) as resp:
                        ids = [m["id"] for m in json.load(resp)["data"]]
                    if args.model.name not in ids:
                        raise ValueError(f"Checkpoint was not discovered: {ids}")
                    break
                except URLError:
                    time.sleep(0.5)
            else:
                raise TimeoutError("No usable oMLX server")
            start = time.monotonic()
            req = Request(base + "/v1/models/" + args.model.name + "/load", data=b"", method="POST")
            try:
                with urlopen(req, timeout=300) as resp:
                    ack = json.load(resp)
            except HTTPError as error:
                raise RuntimeError(f"Model load returned {error.code}: {error.read(1200).decode()}") from error
            if ack.get("status") != "ok":
                raise ValueError(ack)
            prep = {"model": args.model.name, "preload_seconds": time.monotonic() - start,
                    "settings": settings, "memory_guard_gib": 24, "port": args.port}
            (target / "load.json").write_text(json.dumps(prep, indent=2) + "\n")
            if "moe expert offload: wrapped 48 layers at 12.5%" not in log.read_text(errors="replace"):
                raise ValueError("Server did not confirm 48 offloaded layers at 12.5% residency")
            subprocess.run([sys.executable, str(client), "--endpoint", base + "/v1/chat/completions",
                            "--model", args.model.name, "--label", args.label,
                            "--out", str(target / "receipt.json")], check=True)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


if __name__ == "__main__":
    main()
