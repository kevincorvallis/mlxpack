"""Fingerprint a finished local capture, its extracted table, and the control's token IDs."""
import argparse
import hashlib
import json
from pathlib import Path


def file_identity(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return {"size": path.stat().st_size, "sha256": digest.hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    control = root / "control"
    manifest = json.loads((control / "manifest.json").read_text())
    keys = ("weight_sha256", "binary_sha256", "all_output_tokens_equal", "decoding_mode", "prompt_cache",
            "output_tokens", "weight_placement", "weight_repack_disabled", "seed", "context")
    tokens = {}
    for index in range(3):
        path = control / f"request-{index:02d}.json"
        request = json.loads(path.read_text())
        ids = [v for _, group in request["token_events"] for v in group]
        if len(ids) != manifest["output_tokens"]:
            raise ValueError(f"Token count mismatch in {path}")
        encoded = json.dumps(ids, separators=(",", ":")).encode()
        tokens[path.stem] = {"n": len(ids), "phase": request["phase"],
                             "sha256_json_array_no_spaces": hashlib.sha256(encoded).hexdigest()}
    info = {"nsys_version": (root / "nsys-version.txt").read_text().strip(),
            "files": {name: file_identity(root / name) for name in ("trace.nsys-rep", "trace.sqlite", "memcpy.json")},
            "request_ids": tokens, "profiled_control": {key: manifest[key] for key in keys}}
    with (root / "trace-receipt.json").open("x") as stream:
        json.dump(info, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
