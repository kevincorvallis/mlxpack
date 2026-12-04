"""Store each expert's projection rows together in an optional, read-only copy."""

from __future__ import annotations

import argparse
import ctypes
import errno
import hashlib
import json
import operator
import os
import re
import shutil
import stat
import sys
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from .stindex import PARTS, SafetensorsIndex, TensorLoc


_PAYLOAD = "experts.bin"
_MANIFEST = "manifest.json"
_BLOCK = 4 * 1024 * 1024
_TILE = 32 * 1024 * 1024
_PARTS_BY_LAYOUT = {"full": PARTS, "compact": ("scales", "biases")}
_SAMPLE = 64 * 1024
_SAMPLES = 16
_STAT = ("device", "inode", "size", "modification time", "change time")
_FINGERPRINT = {"size": "size", "mtime_ns": "modification time", "sample_sha256": "content"}
_TRUNK = re.compile(
    r"^(?:language_model\.)?(?:model\.)?(?:language_model\.|llm\.)?layers\.(\d+)\."
    r"(?:mlp|ffn)\.(?:switch_mlp\.|experts\.(?:w13|w[123]|gate_up_proj|down_proj)[._])"
)


@dataclass(frozen=True)
class _Layer:
    number: int
    count: int
    start: int
    stride: int
    tensors: tuple[TensorLoc, ...]


def _plan(index, layers, layout):
    if not isinstance(layout, str) or layout not in _PARTS_BY_LAYOUT:
        raise ValueError(f"Unknown expert pack layout: {layout!r}")
    keys = _PARTS_BY_LAYOUT[layout]
    available = {int(m[1]) for name in index.tensors if (m := _TRUNK.match(name))}
    selected = available if layers is None else set(layers)
    if not selected or any(type(n) is not int or n not in available for n in selected):
        raise ValueError("Select at least one existing trunk expert layer. "
                         f"Available layers: {sorted(available)}")
    result = []
    offset = 0
    for number in sorted(selected):
        triples = index.switch_triples(number)
        locs = tuple(parts[key] for parts in triples.values() for key in keys
                     if key in parts and len(parts[key].shape) > 1 and not parts[key].derived)
        if not locs:
            if layout == "compact":
                continue
            raise ValueError(f"Layer {number} has no rows to pack")
        count = next(iter(triples.values()))["weight"].shape[0]
        if any(loc.shape[0] != count or any(type(d) is not int or d <= 0 for d in loc.shape)
               for loc in locs):
            raise ValueError(f"Inconsistent expert dimensions in layer {number}")
        stride = sum(loc.row_stride for loc in locs)
        result.append(_Layer(number, count, offset, stride, locs))
        offset += count * stride
    if not result:
        raise ValueError("The selected layers have no scale or bias matrices for a compact pack")
    return result, offset


def pack_size(index, layers=None, *, layout="full"):
    """Exact payload size in bytes, excluding the manifest and filesystem overhead."""
    return _plan(index, layers, layout)[1]


def _identity(info):
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("Expert data must reside in regular files")
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def _fingerprint(path):
    """Size, modification time, and a hash of sampled blocks. A metadata change,
    or a copy that keeps the modification time, leaves the result as it was."""
    with open(path, "rb", buffering=0) as source:
        info = os.fstat(source.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Expert data must reside in regular files")
        size, digest = info.st_size, hashlib.sha256()
        # Hash a small file whole. A larger file gives evenly spaced blocks,
        # always with its first and its last.
        offsets = (range(0, size, _SAMPLE) if size <= _SAMPLE * _SAMPLES else
                   [(size - _SAMPLE) * i // (_SAMPLES - 1) for i in range(_SAMPLES)])
        for offset in offsets:
            need = min(_SAMPLE, size - offset)
            block = os.pread(source.fileno(), need, offset)
            if len(block) != need:
                raise OSError(f"Short read from {path} at {offset}")
            digest.update(block)
    return {"size": size, "mtime_ns": info.st_mtime_ns, "sample_sha256": digest.hexdigest()}


def _source_paths(index):
    return sorted({Path(loc.path) for loc in index.tensors.values()})


def _source_stats(index):
    return {p.name: _identity(p.stat()) for p in _source_paths(index)}


def _source_fingerprints(index):
    return {p.name: _fingerprint(p) for p in _source_paths(index)}


def _layout_digest(plan, sizes):
    # Fingerprint the byte layout, including normalized views of source-format tensors.
    records = []
    for layer in plan:
        for loc in layer.tensors:
            name = Path(loc.path).name
            end = loc.abs_start + layer.count * loc.row_stride
            if loc.abs_start < 0 or end > sizes[name]:
                raise ValueError(f"Expert rows extend outside the shard: {loc.name}")
            records.append((layer.number, loc.name, name, loc.abs_start, loc.dtype, loc.shape))
    encoded = json.dumps(records, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _manifest(plan, size, layout, layout_digest, sources, version):
    # Versions 1 (full) and 2 (compact) identify each file by device, inode and
    # timestamps. Version 3 stores a fingerprint that survives a copy.
    fields = ({"version": 3, "layout": layout} if version == 3 else
              {"version": 1} if layout == "full" else {"version": 2, "layout": layout})
    return {
        **fields,
        "layers": [layer.number for layer in plan],
        "payload_bytes": size,
        "layout_sha256": layout_digest,
        "sources": sources,
    }


def _changed_fields(stored, current):
    if isinstance(current, dict):
        if not isinstance(stored, dict) or set(stored) != set(current):
            return ["manifest entry"]
        return [label for key, label in _FINGERPRINT.items() if stored[key] != current[key]]
    if not isinstance(stored, list) or len(stored) != len(current):
        return ["manifest entry"]
    return [label for label, a, b in zip(_STAT, stored, current) if a != b]


def _difference(manifest, expected):
    """Name what differs between a pack's manifest and this checkpoint and payload."""
    prefix = "Expert pack does not match the checkpoint"
    for key in ("version", "layout", "layers", "payload_bytes", "layout_sha256"):
        if manifest.get(key) != expected.get(key):
            return f"{prefix}: its {key.replace('_', ' ')} differs"
    stored, current = manifest.get("sources"), expected["sources"]
    if not isinstance(stored, dict) or set(stored) != set(current):
        return f"{prefix}: its list of shard files differs"
    key = "payload" if "payload" in expected else "payload_stat"
    files = [(name, stored[name], current[name]) for name in current]
    for name, old, new in [*files, (_PAYLOAD, manifest.get(key), expected[key])]:
        fields = _changed_fields(old, new)
        if fields:
            advice = "Rebuild the pack."
            if key == "payload_stat" and set(fields) <= {"device", "inode", "change time"}:
                advice += (" A new pack accepts metadata changes and copies that keep"
                           " modification times.")
            return (f"{prefix}: {name} changed since the pack was built "
                    f"({', '.join(fields)}). {advice}")
    return f"{prefix}, layout, or payload"


class ExpertPack:
    """Maps original indexed tensor rows to verified offsets in the packed payload."""

    def __init__(self, path, layout, payload_stat):
        self.path = str(path)
        self._payload_stat = payload_stat
        self._rows = {}
        for layer in layout:
            start = layer.start
            for loc in layer.tensors:
                self._rows[loc] = (start, layer.stride, loc.row_stride)
                start += loc.row_stride

    def check_fd(self, fd):
        if _identity(os.fstat(fd)) != self._payload_stat:
            raise ValueError("Expert pack payload changed before its first read")

    def row(self, loc, expert):
        entry = self._rows.get(loc)
        if entry is None:
            return None
        expert = operator.index(expert)
        if not 0 <= expert < loc.shape[0]:
            raise IndexError(f"expert {expert} out of range {loc.shape[0]}")
        start, stride, length = entry
        return self.path, start + expert * stride, length

    @classmethod
    def open(cls, index, directory, *, verify=False, expected_layout=None):
        directory = Path(directory).resolve()
        with (directory / _MANIFEST).open("rb") as source:
            data = source.read(4 * 1024 * 1024 + 1)
        if len(data) > 4 * 1024 * 1024:
            raise ValueError("Expert pack manifest is too large")
        manifest = json.loads(data)
        if not isinstance(manifest, dict) or not isinstance(manifest.get("layers"), list):
            raise ValueError("Invalid expert pack manifest")
        version = manifest.get("version")
        if type(version) is not int or version not in (1, 2, 3):
            raise ValueError("Unsupported expert pack version")
        layers = manifest["layers"]
        if not all(type(n) is int for n in layers):
            raise ValueError("Invalid layer number in expert pack")
        layout = manifest.get("layout", "full")
        if expected_layout is not None and layout != expected_layout:
            raise ValueError(f"Expected a {expected_layout} pack, found {layout!r}")
        plan, size = _plan(index, layers, layout)
        path = directory / _PAYLOAD
        payload_stat = _identity(path.lstat())
        digest = manifest.get("payload_sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Invalid expert pack checksum")
        if version == 3:
            sources, payload = _source_fingerprints(index), {"payload": _fingerprint(path)}
            sizes = {name: source["size"] for name, source in sources.items()}
        else:
            sources, payload = _source_stats(index), {"payload_stat": payload_stat}
            sizes = {name: source[2] for name, source in sources.items()}
        expected = {**_manifest(plan, size, layout, _layout_digest(plan, sizes), sources, version),
                    **payload, "payload_sha256": digest}
        if manifest != expected:
            raise ValueError(_difference(manifest, expected))
        if payload_stat[2] != size:
            raise ValueError(f"Expert pack payload holds {payload_stat[2]} bytes. "
                             f"This checkpoint and layout need {size}.")
        if verify:
            actual = hashlib.sha256()
            with path.open("rb") as payload:
                while block := payload.read(_BLOCK):
                    actual.update(block)
            if actual.hexdigest() != digest or _identity(path.lstat()) != payload_stat:
                raise ValueError("Expert pack checksum verification failed")
        return cls(path, plan, payload_stat)


def _write_layer(layer, output, digest, sources):
    with ExitStack() as stack:
        descriptors = {}
        for loc in layer.tensors:
            if loc.path not in descriptors:
                source = stack.enter_context(open(loc.path, "rb", buffering=0))
                if _identity(os.fstat(source.fileno())) != sources[Path(loc.path).name]:
                    raise ValueError(f"Shard changed while building: {loc.path}")
                descriptors[loc.path] = source.fileno()
        # Transpose small groups in RAM. Each part comes from one contiguous
        # read, which keeps large external-SSD builds from seeking for each row.
        group = max(1, _TILE // layer.stride)
        for first in range(0, layer.count, group):
            count = min(group, layer.count - first)
            if layer.stride > _TILE:
                for loc in layer.tensors:
                    path, off, left = loc.expert_range(first)
                    while left:
                        block = os.pread(descriptors[path], min(left, _BLOCK), off)
                        if not block:
                            raise OSError(f"Short read from {path} at {off}")
                        output.write(block)
                        digest.update(block)
                        left -= len(block)
                        off += len(block)
                continue
            chunks = []
            for loc in layer.tensors:
                path, off, n = loc.expert_range(first)
                data = os.pread(descriptors[path], count * n, off)
                if len(data) != count * n:
                    raise OSError(f"Short read from {path} at {off}")
                chunks.append((memoryview(data), n))
            for expert in range(count):
                for chunk, width in chunks:
                    row = chunk[expert * width:(expert + 1) * width]
                    output.write(row)
                    digest.update(row)


def _publish(stage, destination):
    # POSIX rename alone can replace another process's empty directory.
    libc = ctypes.CDLL(None, use_errno=True)
    args = [os.fsencode(stage), os.fsencode(destination)]
    if sys.platform == "darwin":
        result = libc.renamex_np(*args, 0x4)  # RENAME_EXCL
    elif sys.platform.startswith("linux"):
        result = libc.renameat2(-100, args[0], -100, args[1], 1)  # RENAME_NOREPLACE
    else:
        raise OSError("Atomic pack publication requires macOS or Linux")
    if result:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), str(destination))


def build_pack(index, directory, layers=None, *, layout="full", progress=None):
    """Build and publish a complete pack in a new directory. Keep the checkpoint intact."""
    destination = Path(directory).absolute()
    if os.path.lexists(destination):
        raise FileExistsError(errno.EEXIST, "Choose a new pack directory", str(destination))
    plan, size = _plan(index, layers, layout)
    stats = _source_stats(index)
    layout_digest = _layout_digest(plan, {name: source[2] for name, source in stats.items()})
    destination.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(destination.parent).free < size:
        raise OSError(errno.ENOSPC, f"The payload needs {size} bytes", str(destination))
    stage = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent))
    try:
        payload = stage / _PAYLOAD
        digest = hashlib.sha256()
        with payload.open("xb") as output:
            for layer in plan:
                _write_layer(layer, output, digest, stats)
                if progress:
                    progress(layer.number, output.tell(), size)
            output.flush()
            os.fsync(output.fileno())
        sources = _source_fingerprints(index)
        if _source_stats(index) != stats:
            raise ValueError("A checkpoint shard changed while building the pack")
        manifest = {**_manifest(plan, size, layout, layout_digest, sources, 3),
                    "payload": _fingerprint(payload), "payload_sha256": digest.hexdigest()}
        if manifest["payload"]["size"] != size:
            raise OSError("Incomplete expert pack payload")
        with (stage / _MANIFEST).open("x") as output:
            json.dump(manifest, output, indent=2, sort_keys=True)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        _publish(stage, destination)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return ExpertPack.open(index, destination)


def _parse_layers(value):
    try:
        nums = [int(x) for x in value.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError("Use comma-separated layer numbers") from None
    if any(x < 0 for x in nums) or len(set(nums)) != len(nums):
        raise argparse.ArgumentTypeError("Use distinct, nonnegative layer numbers")
    return nums


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local checkpoint directory")
    parser.add_argument("--output", required=True, help="Expert pack directory")
    parser.add_argument("--layers", type=_parse_layers, help="Select trunk layers, e.g. 0,2")
    parser.add_argument("--layout", choices=tuple(_PARTS_BY_LAYOUT),
                        help="full packs include weights (default); compact packs only scales and biases")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true", help="Print payload bytes without writing")
    action.add_argument("--verify", action="store_true", help="Check the checkpoint and hash the entire payload")
    args = parser.parse_args()
    if args.verify and args.layers is not None:
        parser.error("--verify checks all layers in the pack; omit --layers")
    try:
        index = SafetensorsIndex(args.model)
        if args.verify:
            ExpertPack.open(index, args.output, verify=True, expected_layout=args.layout)
            print("Verified the checkpoint, layout, and payload SHA-256.")
        elif args.dry_run:
            size = pack_size(index, args.layers, layout=args.layout or "full")
            print(f"Expert payload: {size} bytes (plus a small manifest).")
        else:
            def progress(layer, done, total):
                print(f"Packed layer {layer}: {done}/{total} bytes", file=sys.stderr, flush=True)
            pack = build_pack(index, args.output, args.layers,
                              layout=args.layout or "full", progress=progress)
            print(f"Created {pack.path}")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
