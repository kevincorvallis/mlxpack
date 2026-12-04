"""Compare disk layouts on one Mac using the same local checkpoint.

Run with the Python environment used by Streamlx. For example:

    python benchmarks/compare_pack.py MODEL PACK --out NEW_RESULTS
    python benchmarks/compare_pack.py MODEL FULL --compact COMPACT --out NEW_RESULTS

Each arm starts a fresh generator. One block runs stock, packed, packed,
stock. A second block reverses the order. With --compact, each block runs all
six permutations of stock, full and compact. The OS controls its file cache
unless --evict-file-cache is given. Each run records the bytes of the shards
and of its pack that the cache holds at the start: a read with F_NOCACHE set
still comes from the cache when the cache holds the page.
The CLI decode timer starts after prefill selects the first output token.
Its token rate includes that token, just like the upstream CLI.
"""

import argparse
import ctypes
from itertools import permutations
import json
import mmap
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import time
from importlib.metadata import version


_LIBC = None
_RESIDENT = bytes(byte & 1 for byte in range(256))   # mincore's "in core" bit


def _mapped(path, call):
    """call(libc, address, size) on a read-only mapping of the file; 0 if it is empty."""
    global _LIBC
    if _LIBC is None:
        _LIBC = ctypes.CDLL(None, use_errno=True)
        _LIBC.mmap.restype = ctypes.c_void_p
        _LIBC.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                               ctypes.c_int, ctypes.c_longlong]
        _LIBC.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
        _LIBC.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        _LIBC.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    fd = os.open(path, os.O_RDONLY)
    try:
        size = os.fstat(fd).st_size
        if not size:
            return 0
        address = _LIBC.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        if address == ctypes.c_void_p(-1).value:
            raise OSError(ctypes.get_errno(), "mmap failed", str(path))
        try:
            return call(_LIBC, address, size)
        finally:
            _LIBC.munmap(address, size)
    finally:
        os.close(fd)


def file_cache_bytes(path):
    """Bytes of the file that the OS file cache holds now."""
    def count(libc, address, size):
        pages = -(-size // mmap.PAGESIZE)
        vector = ctypes.create_string_buffer(pages)
        if libc.mincore(address, size, vector):
            raise OSError(ctypes.get_errno(), "mincore failed", str(path))
        held = vector.raw.translate(_RESIDENT)
        partial = pages * mmap.PAGESIZE - size if held[-1] else 0
        return held.count(1) * mmap.PAGESIZE - partial
    return _mapped(path, count)


def evict_file_cache(path):
    """Drop the file from the macOS file cache. Returns the bytes still held."""
    def drop(libc, address, size):
        if libc.msync(address, size, 0x0002):   # MS_INVALIDATE
            raise OSError(ctypes.get_errno(), "msync failed", str(path))
    left = file_cache_bytes(path)
    for _ in range(5):   # pages in use during a first pass go on the next
        if not left:
            break
        _mapped(path, drop)
        left = file_cache_bytes(path)
        if left:
            time.sleep(0.05)
    return left


def swap_used_mib():
    result = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True,
                            text=True, check=True)
    match = re.search(r"used\s*=\s*([\d.]+)M", result.stdout)
    return float(match.group(1)) if match else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("--compact", type=Path, help="also compare a compact pack")
    parser.add_argument("--out", type=Path, required=True,
                        help="new directory for raw JSON and generation logs")
    parser.add_argument("--blocks", type=int, default=1,
                        help="four runs per block for two arms, eighteen for three")
    parser.add_argument("--tokens", type=int, default=48)
    parser.add_argument("--budget-gib", type=float, default=8.0)
    parser.add_argument("--prompt", default="Write a Python function that returns the "
                        "first duplicate in a list. Include one test.")
    parser.add_argument("--evict-file-cache", action="store_true",
                        help="before each run, drop the shards and all packs from "
                             "the macOS file cache")
    args = parser.parse_args()
    if min(args.tokens, args.blocks, args.budget_gib) <= 0:
        parser.error("--tokens, --blocks and --budget-gib must all be positive")
    model, pack, out = (p.resolve() for p in (args.model, args.pack, args.out))
    arms = {"stock": None, "packed": pack}
    if args.compact:
        arms = {"stock": None, "full": pack, "compact": args.compact.resolve()}
    if not model.is_dir():
        parser.error(f"missing checkpoint directory: {model}")
    sizes = {"stock": 0}
    for mode, directory in arms.items():
        if directory is None:
            continue
        manifest = directory / "manifest.json"
        if not manifest.is_file():
            parser.error(f"missing pack manifest: {manifest}")
        meta = json.loads(manifest.read_text())
        if args.compact and meta.get("layout", "full") != mode:
            parser.error(f"the {mode} directory does not contain a {mode} pack")
        sizes[mode] = meta["payload_bytes"]
    shards = sorted(model.glob("model*.safetensors"))
    all_packs = [p / "experts.bin" for p in arms.values() if p is not None]
    out.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve().parents[1]
    command = [sys.executable, "-B", "-u", "-m", "streamlx", "generate", str(model),
               "--budget-gib", str(args.budget_gib), "--max-tokens", str(args.tokens),
               "--draft-head", "none", "--chat-template-args", '{"enable_thinking":false}',
               "--prompt", args.prompt]
    env = {**os.environ, "PYTHONPATH": str(source), "HF_HUB_OFFLINE": "1"}
    env.pop("STREAMLX_EXPERT_PACK", None)
    results = []
    reference = None
    for block in range(args.blocks):
        order = ("stock", "packed", "packed", "stock")
        if block % 2:
            order = ("packed", "stock", "stock", "packed")
        if args.compact:
            order = [arm for sequence in permutations(arms) for arm in sequence]
        for arm in order:
            run = len(results) + 1
            prefix = out / f"{run:02d}-{arm}"
            report = prefix.with_suffix(".json")
            arm_pack = arms[arm]
            run_env = env if arm_pack is None else {**env, "STREAMLX_EXPERT_PACK": str(arm_pack)}
            print(f"Run {run}: {arm}", flush=True)
            payload = [arm_pack / "experts.bin"] if arm_pack else []
            if args.evict_file_cache:
                shard_cached = sum(evict_file_cache(path) for path in shards)
                pack_left = {path: evict_file_cache(path) for path in all_packs}
                cached = {"shard_cache_bytes": shard_cached,
                          "pack_cache_bytes": sum(pack_left[path] for path in payload)}
            else:
                cached = {"shard_cache_bytes": sum(map(file_cache_bytes, shards)),
                          "pack_cache_bytes": sum(map(file_cache_bytes, payload))}
            swap_before = swap_used_mib()
            start = time.perf_counter()
            with prefix.with_suffix(".log").open("x") as log:
                subprocess.run([*command, "--report-json", str(report)], env=run_env,
                               cwd=source, stdout=log, stderr=subprocess.STDOUT, check=True)
            wall = time.perf_counter() - start
            record = json.loads(report.read_text())
            expected_payload = str(arm_pack / "experts.bin") if arm_pack else None
            if record["expert_pack"] != expected_payload:
                raise RuntimeError(f"{arm} did not use the requested disk layout")
            if not record["completion_tokens"] or not record["text"].strip():
                raise RuntimeError(f"{arm} produced no visible answer")
            if reference is None:
                reference = record
            exact = (record["token_ids"] == reference["token_ids"]
                     and record["text"] == reference["text"])
            result = dict(run=run, arm=arm, report=report.name, exact=exact,
                          wall_seconds=wall, swap_before_mib=swap_before,
                          swap_after_mib=swap_used_mib(), **cached)
            for field in ("prompt_tokens", "completion_tokens", "tokens_per_second",
                          "decode_reads", "decode_bytes", "peak_mlx_bytes",
                          "load_and_prefill_seconds", "decode_seconds",
                          "decode_fetch_seconds", "decode_hits", "decode_misses",
                          "darwin_decode_disk_read_bytes", "darwin_process_disk_read_bytes"):
                result[field] = record[field]
            results.append(result)
            print(f"  {record['tokens_per_second']:.2f} tok/s, "
                  f"{record['decode_reads']:,} reads, "
                  f"{record['decode_bytes'] / 1e9:.2f} GB, "
                  f"{record['decode_fetch_seconds']:.2f} s in reads, "
                  f"{sum(cached.values()) / 1e9:.2f} GB in the file cache at the start, "
                  f"exact={exact}", flush=True)

    medians = {}
    for arm in arms:
        group = [r for r in results if r["arm"] == arm]
        medians[arm] = {k: statistics.median(r[k] for r in group)
                        for k in ("tokens_per_second", "decode_reads", "decode_bytes",
                                  "wall_seconds", "peak_mlx_bytes",
                                  "load_and_prefill_seconds", "decode_seconds",
                                  "decode_fetch_seconds", "decode_hits", "decode_misses",
                                  "shard_cache_bytes", "pack_cache_bytes",
                                  "darwin_decode_disk_read_bytes", "darwin_process_disk_read_bytes")
                        if all(r[k] is not None for r in group)}
    matched = all(r["exact"] for r in results)
    summary = dict(model=str(model), pack=str(pack), command=command,
                   arms={arm: str(path) if path else None for arm, path in arms.items()},
                   extra_payload_bytes=sizes,
                   file_cache=("shards and packs evicted before each run (msync MS_INVALIDATE)"
                               if args.evict_file_cache else
                               "OS-managed across fresh processes; no eviction or volume remount"),
                   disk_accounting="macOS proc_pid_rusage v2 process I/O; independent of Streamlx read counts",
                   machine=platform.machine(), macos=platform.mac_ver()[0],
                   chip=subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                                text=True).strip(),
                   python=platform.python_version(), mlx=version("mlx"), mlx_lm=version("mlx-lm"),
                   runs=results, medians=medians, exact_tokens_and_text=matched)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for arm, values in medians.items():
        print(f"{arm}: median {values['tokens_per_second']:.2f} tok/s, "
              f"{values['decode_reads']:,.0f} reads, "
              f"{values['decode_fetch_seconds']:.2f}s read wait, "
              f"{values['wall_seconds']:.2f}s wall")
    print(f"All token IDs and output text match: {matched}")
    return 0 if matched else 1


if __name__ == "__main__":
    raise SystemExit(main())
