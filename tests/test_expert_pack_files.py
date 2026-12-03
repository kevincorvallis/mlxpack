"""Exercise the pack file format and CLI using plain Python and real shards."""

import hashlib
import io
import json
import os
import struct
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

from streamlx import cli, expert_pack
from streamlx.expert_pack import ExpertPack, build_pack, pack_size
from streamlx.stindex import DTYPE_SIZE, SafetensorsIndex


def write_shard(path, shapes, dtypes=None):
    header = {}
    payload = bytearray()
    for name, shape in shapes.items():
        dtype = (dtypes or {}).get(name, "U8")
        size = DTYPE_SIZE[dtype]
        for d in shape:
            size *= d
        header[name] = {"dtype": dtype, "shape": shape,
                        "data_offsets": [len(payload), len(payload) + size]}
        payload.extend(hashlib.shake_128(name.encode()).digest(size))
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)


def read_row(location):
    path, offset, size = location
    with open(path, "rb") as source:
        source.seek(offset)
        return source.read(size)


class PackedCheckpoint(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.model = self.root / "model"
        self.model.mkdir()
        for shard, proj in enumerate(("gate_proj", "up_proj", "down_proj")):
            shapes = {}
            for layer in (0, 2):
                for prefix in ("model.", "mtp."):
                    for part in ("weight", "scales", "biases", "global_scale"):
                        name = f"{prefix}layers.{layer}.mlp.switch_mlp.{proj}.{part}"
                        shapes[name] = [10] if part == "global_scale" else [10, 3, 8 + shard]
            write_shard(self.model / f"model-{shard}.safetensors", shapes)
        self.index = SafetensorsIndex(self.model)
        self.dest = self.root / "packed"

    def test_tiled_and_oversize_experts_preserve_bytes(self):
        # Small tiles force reads across tile boundaries and the fallback for oversized experts.
        for tile in (1000, 8):
            with self.subTest(tile=tile), patch.object(expert_pack, "_TILE", tile):
                dest = self.root / str(tile)
                pack = build_pack(self.index, dest, layers=[2])
                self.assertEqual(Path(pack.path).stat().st_size, pack_size(self.index, [2]))
                pack = ExpertPack.open(self.index, dest, verify=True)
                end = 0
                for expert in range(10):
                    for parts in self.index.switch_triples(2).values():
                        for part in ("weight", "scales", "biases"):
                            loc = parts[part]
                            row = pack.row(loc, expert)
                            self.assertEqual(row[1], end)
                            end += row[2]
                            self.assertEqual(read_row(row), read_row(loc.expert_range(expert)))
                        self.assertIsNone(pack.row(parts["global_scale"], expert))
                self.assertEqual(end, pack_size(self.index, [2]))
                for layer, tag in ((0, None), (2, "mtp.layers.2")):
                    for parts in self.index.switch_triples(layer, tag).values():
                        self.assertIsNone(pack.row(parts["weight"], 0))
                for expert in (-1, 10):
                    with self.assertRaises(IndexError):
                        pack.row(self.index.switch_triples(2)["up_proj"]["weight"], expert)

    def test_source_format_views_and_derived_scales(self):
        folder = self.root / "inkling"
        folder.mkdir()
        names = {f"model.llm.layers.0.mlp.experts.{proj}_weight{suffix}": [5, 2, 8]
                 for proj in ("w13", "w2") for suffix in ("", "_scale", "_amax")}
        write_shard(folder / "model.safetensors", names)
        index = SafetensorsIndex(folder)
        pack = build_pack(index, self.dest)
        for parts in index.switch_triples(0).values():
            self.assertTrue(parts["global_scale"].derived)
            self.assertIsNone(pack.row(parts["global_scale"], 3))
            for part in ("weight", "scales"):
                loc = parts[part]
                self.assertEqual(read_row(pack.row(loc, 3)), read_row(loc.expert_range(3)))

    def test_compact_mixed_quantization_exact_size_and_legacy_full_pack(self):
        # Native 4- and 8-bit affine projections and an MXFP4 projection without biases.
        folder = self.root / "mixed"
        folder.mkdir()
        shapes, dtypes = {}, {}
        modes = {
            "w1": (8, 1, "BF16", True),
            "w3": (8, 2, "U8", False),
            "w2": (16, 1, "F16", True),
        }
        for proj, (packed, groups, dtype, biases) in modes.items():
            name = f"model.layers.0.ffn.experts.{proj}."
            shapes[name + "weight"] = [4, 3, packed]
            dtypes[name + "weight"] = "U32"
            shapes[name + "scales"] = [4, 3, groups]
            dtypes[name + "scales"] = dtype
            if biases:
                shapes[name + "biases"] = [4, 3, groups]
                dtypes[name + "biases"] = dtype
        config = {"bits": 4, "group_size": 64,
                  "model.layers.0.ffn.experts.w3": {"bits": 4, "group_size": 32, "mode": "mxfp4"},
                  "model.layers.0.ffn.experts.w2": {"bits": 8, "group_size": 64}}
        (folder / "config.json").write_text(json.dumps({"quantization": config}))
        write_shard(folder / "model.safetensors", shapes, dtypes)
        index = SafetensorsIndex(folder)
        triples = index.switch_triples(0)
        self.assertEqual([index.quant_params(t)[2:] for t in triples.values()],
                         [(4, 64, "affine"), (4, 32, "mxfp4"), (8, 64, "affine")])
        full = build_pack(index, self.root / "full")
        full_meta = json.loads((Path(full.path).parent / "manifest.json").read_text())
        self.assertEqual(full_meta["version"], 1)
        self.assertNotIn("layout", full_meta)
        self.assertEqual(ExpertPack.open(index, self.root / "full", verify=True).path, full.path)

        pack = build_pack(index, self.dest, layout="compact")
        # gate 48 + up 24 + down 48 bytes. The three weights add 1,536 bytes.
        self.assertEqual(pack_size(index, layout="compact"), 120)
        self.assertEqual(Path(pack.path).stat().st_size, 120)
        self.assertEqual(pack_size(index), 1656)
        ExpertPack.open(index, self.dest, verify=True, expected_layout="compact")
        for parts in triples.values():
            self.assertIsNone(pack.row(parts["weight"], 0))
            for part, loc in parts.items():
                if part == "weight":
                    continue
                for expert in range(4):
                    self.assertEqual(read_row(pack.row(loc, expert)),
                                     read_row(loc.expert_range(expert)))

    def test_compact_filters_exclude_other_layers_draft_and_derived_parts(self):
        pack = build_pack(self.index, self.dest, layers=[2], layout="compact")
        for layer, tag in ((2, None), (0, None), (2, "mtp.layers.2")):
            for parts in self.index.switch_triples(layer, tag).values():
                for part, loc in parts.items():
                    row = pack.row(loc, 9)
                    if layer == 2 and tag is None and part in ("scales", "biases"):
                        self.assertEqual(read_row(row), read_row(loc.expert_range(9)))
                    else:
                        self.assertIsNone(row)

        folder = self.root / "inkling"
        folder.mkdir()
        shapes = {f"model.llm.layers.0.mlp.experts.{proj}_weight{suffix}": [5, 2, 8]
                  for proj in ("w13", "w2") for suffix in ("", "_scale", "_amax")}
        write_shard(folder / "model.safetensors", shapes)
        index = SafetensorsIndex(folder)
        pack = build_pack(index, self.root / "fused", layout="compact")
        self.assertEqual(pack_size(index, layout="compact"), 160)
        for parts in index.switch_triples(0).values():
            self.assertIsNone(pack.row(parts["weight"], 4))
            self.assertIsNone(pack.row(parts["global_scale"], 4))
            loc = parts["scales"]
            self.assertEqual(read_row(pack.row(loc, 4)), read_row(loc.expert_range(4)))

    def test_empty_compact_selection_and_unknown_layout_fail_without_writes(self):
        folder = self.root / "vector-scales"
        folder.mkdir()
        shapes = {}
        for proj in ("gate_proj", "up_proj", "down_proj"):
            for layer in (0, 1):
                prefix = f"model.layers.{layer}.mlp.switch_mlp.{proj}."
                shapes[prefix + "weight"] = [4, 3, 8]
                shapes[prefix + "scales"] = [4] if layer == 0 else [4, 1]
        write_shard(folder / "model.safetensors", shapes)
        index = SafetensorsIndex(folder)
        with self.assertRaisesRegex(ValueError, "no scale or bias matrices"):
            pack_size(index, [0], layout="compact")
        with self.assertRaisesRegex(ValueError, "no scale or bias matrices"):
            build_pack(index, self.dest, [0], layout="compact")
        with self.assertRaisesRegex(ValueError, "Unknown"):
            build_pack(index, self.dest, layout="unexpected")
        self.assertFalse(self.dest.exists())
        self.assertEqual(pack_size(index, layout="compact"), 12)
        pack = build_pack(index, self.dest, layout="compact")
        self.assertIsNone(pack.row(index.switch_triples(0)["up_proj"]["scales"], 2))

    def test_compact_manifest_rejects_wrong_layout_version_and_payload(self):
        pack = build_pack(self.index, self.dest, layout="compact")
        manifest = self.dest / "manifest.json"
        original = json.loads(manifest.read_text())
        self.assertEqual((original["version"], original["layout"]), (2, "compact"))
        with self.assertRaisesRegex(ValueError, "Expected a full pack"):
            ExpertPack.open(self.index, self.dest, expected_layout="full")
        for delta in ({"version": 1}, {"version": 2.0}, {"layout": "unknown"}, {"layout": "full"},
                      {"layout_sha256": "a" * 64}, {"sources": {}}):
            with self.subTest(delta=delta):
                manifest.write_text(json.dumps(dict(original, **delta)))
                with self.assertRaises(ValueError):
                    ExpertPack.open(self.index, self.dest)
        manifest.write_text(json.dumps(original))
        with open(pack.path, "r+b") as out:
            out.write(b"x")
        with self.assertRaises(ValueError):
            ExpertPack.open(self.index, self.dest, verify=True)

    def test_compact_cli_dry_run_build_and_verify(self):
        base = ["streamlx", "pack", str(self.model), "--output", str(self.dest)]
        for options in (["--layout", "compact", "--layers", "2", "--dry-run"],
                        ["--layout", "compact", "--layers", "2"],
                        ["--layout", "compact", "--verify"], ["--verify"]):
            output = io.StringIO()
            with patch("sys.argv", base + options), redirect_stdout(output), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as result:
                    cli.main()
            self.assertIsNone(result.exception.code)
            if "--dry-run" in options:
                self.assertIn(f"{pack_size(self.index, [2], layout='compact')} bytes", output.getvalue())
                self.assertFalse(self.dest.exists())
        with patch("sys.argv", base + ["--layout", "full", "--verify"]), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as result:
                cli.main()
        self.assertEqual(result.exception.code, 1)

    def test_rejects_another_checkpoint_and_same_size_source_change(self):
        build_pack(self.index, self.dest)
        model_copy = self.root / "copy"
        model_copy.mkdir()
        for shard in self.model.iterdir():
            (model_copy / shard.name).write_bytes(shard.read_bytes())
        with self.assertRaises(ValueError):
            ExpertPack.open(SafetensorsIndex(model_copy), self.dest)
        shard = next(self.model.iterdir())
        with shard.open("r+b") as source:
            source.seek(-1, os.SEEK_END)
            source.write(b"x")
        with self.assertRaises(ValueError):
            ExpertPack.open(self.index, self.dest)

    def test_rejects_damaged_manifest_replaced_payload_and_bad_checksum(self):
        pack = build_pack(self.index, self.dest)
        manifest = self.dest / "manifest.json"
        original = json.loads(manifest.read_text())
        for changed in ({"layers": [999]}, {"layout_sha256": "0" * 64}, {"sources": {}}):
            with self.subTest(changed=changed):
                manifest.write_text(json.dumps(dict(original, **changed)))
                with self.assertRaises(ValueError):
                    ExpertPack.open(self.index, self.dest)
        manifest.write_text(json.dumps(dict(original, payload_sha256="0" * 64)))
        with self.assertRaisesRegex(ValueError, "checksum"):
            ExpertPack.open(self.index, self.dest, verify=True)
        manifest.write_text(json.dumps(original))
        copy = self.root / "copied.bin"
        copy.write_bytes(Path(pack.path).read_bytes())
        copy.replace(pack.path)
        with self.assertRaises(ValueError):
            ExpertPack.open(self.index, self.dest)

    def test_failed_build_cleans_up_and_keeps_existing_paths(self):
        def stop(*_):
            raise RuntimeError("interrupted build")
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            build_pack(self.index, self.dest, progress=stop)
        self.assertEqual(list(self.root.iterdir()), [self.model])
        self.dest.mkdir()
        with self.assertRaises(FileExistsError):
            build_pack(self.index, self.dest)
        self.assertEqual(list(self.dest.iterdir()), [])

    def test_competing_publishers_keep_exactly_one_complete_pack(self):
        barrier = Barrier(2, timeout=10)

        def publish():
            def pause(*_):
                barrier.wait()
            try:
                build_pack(self.index, self.dest, [0], progress=pause)
            except FileExistsError:
                return False
            return True

        with ThreadPoolExecutor(max_workers=2) as threads:
            results = [threads.submit(publish) for _ in range(2)]
            self.assertEqual(sorted(f.result() for f in results), [False, True])
        ExpertPack.open(self.index, self.dest, verify=True)
        self.assertEqual(set(self.root.iterdir()), {self.model, self.dest})

    def test_cli_dry_run_reports_exact_size_without_creating_directory(self):
        args = ["streamlx", "pack", str(self.model), "--output", str(self.dest),
                "--layers", "0,2", "--dry-run"]
        output = io.StringIO()
        with patch("sys.argv", args), redirect_stdout(output), self.assertRaises(SystemExit) as result:
            cli.main()
        self.assertIsNone(result.exception.code)
        self.assertIn(f"{pack_size(self.index)} bytes", output.getvalue())
        self.assertFalse(self.dest.exists())


if __name__ == "__main__":
    unittest.main()
