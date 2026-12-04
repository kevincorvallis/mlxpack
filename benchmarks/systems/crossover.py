"""Compare two placements of the same small expert sidecar, keeping the checkpoint fixed."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--pack", type=Path, required=True, help="original compact pack on the external volume")
    p.add_argument("--internal-temp", type=Path, required=True, help="temporary parent directory on the internal drive")
    p.add_argument("--identity", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="shared results directory")
    p.add_argument("--blocks", type=int, default=3)
    args = p.parse_args()
    source = args.pack.resolve()
    internal = args.internal_temp.resolve()
    if args.blocks < 2 or internal.stat().st_dev == source.stat().st_dev:
        p.error("requires at least two blocks and a distinct destination volume")
    if args.model.stat().st_dev != source.stat().st_dev:
        p.error("the original model and pack must share the external volume")
    size = (source / "experts.bin").stat().st_size
    if shutil.disk_usage(internal).free < size + 16 * 2**30:
        p.error("insufficient room for the copy plus 16 GiB of free space")
    if list(args.out.glob("qwen-split-*-block*")):
        p.error("the result directory already has crossover trials")
    args.out.mkdir(parents=True, exist_ok=True)
    runner = Path(__file__).resolve().with_name("large.py")
    with tempfile.TemporaryDirectory(prefix="streamlx-compact-", dir=internal) as scratch:
        copy = Path(scratch)
        for name in ("manifest.json", "experts.bin"):
            shutil.copy2(source / name, copy / name)
        source_hash, copy_hash = (checksum(d / "experts.bin") for d in (source,copy))
        if source_hash != copy_hash:
            raise RuntimeError("the cross-volume copy differs")
        for block in range(1, args.blocks + 1):
            order = ("external", "internal") if block % 2 else ("internal", "external")
            for device in order:
                dst = args.out / f"qwen-split-{device}-block{block}"
                sidecar = source if device == "external" else copy
                cmd = [sys.executable, "-B", str(runner), "--model", str(args.model),
                       "--pack", str(sidecar), "--identity", str(args.identity),
                       "--out", str(dst), "--pairs", "1"]
                subprocess.run(cmd, check=True)
                with (dst / "copy.json").open("x") as f:
                    json.dump({"source_payload_sha256":source_hash,"internal_copy_sha256":copy_hash,
                               "block":block,"order":list(order)}, f, indent=2)
                    f.write("\n")


if __name__ == "__main__":
    main()
