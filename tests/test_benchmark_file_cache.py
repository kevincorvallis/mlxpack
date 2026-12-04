"""The file-cache checks of the layout benchmark. Plain Python, macOS only."""
import io
import json
import os
from contextlib import redirect_stdout
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import compare_pack  # noqa: E402


def new_file(path, size):
    """A synced file that no other process is still reading. Indexers and
    security scanners read a new file once, soon after it appears, and that
    read puts it back in the cache: wait until an eviction holds."""
    with open(path, "wb") as output:
        output.write(os.urandom(size))
        output.flush()
        os.fsync(output.fileno())
    for _ in range(40):
        compare_pack.evict_file_cache(path)
        time.sleep(0.15)
        if not compare_pack.file_cache_bytes(path):
            return
    raise unittest.SkipTest("another process keeps reading new files")


@unittest.skipUnless(sys.platform == "darwin", "the benchmark measures the macOS file cache")
class FileCache(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "payload.bin"
        self.size = 4 * 1024 * 1024
        new_file(self.path, self.size)

    def test_a_file_read_through_the_cache_is_resident(self):
        self.path.read_bytes()
        self.assertEqual(compare_pack.file_cache_bytes(self.path), self.size)

    def test_eviction_leaves_no_resident_bytes(self):
        self.path.read_bytes()
        self.assertEqual(compare_pack.evict_file_cache(self.path), 0)
        self.assertEqual(compare_pack.file_cache_bytes(self.path), 0)

    def test_eviction_leaves_the_identity_that_packs_record_unchanged(self):
        # Version 1 and 2 packs record these five values for every file.
        def identity():
            info = self.path.stat()
            return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        self.path.read_bytes()
        before = identity()
        compare_pack.evict_file_cache(self.path)
        self.assertEqual(identity(), before)

    def test_eviction_keeps_the_content_of_a_file_not_yet_synced(self):
        content = os.urandom(self.size)
        self.path.write_bytes(content)   # still dirty in the cache: no fsync
        compare_pack.evict_file_cache(self.path)
        self.assertEqual(self.path.read_bytes(), content)

    def test_an_empty_file_has_no_resident_bytes(self):
        self.path.write_bytes(b"")
        self.assertEqual(compare_pack.file_cache_bytes(self.path), 0)
        self.assertEqual(compare_pack.evict_file_cache(self.path), 0)


@unittest.skipUnless(sys.platform == "darwin", "the benchmark measures the macOS file cache")
class LayoutRunner(unittest.TestCase):
    """The runner around a stand-in for `streamlx generate`: real files, real cache."""

    SIZE = 1024 * 1024

    def run_benchmark(self, *flags):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name).resolve()
        model, pack, out = root / "model", root / "pack", root / "out"
        model.mkdir()
        pack.mkdir()
        for path in (model / "model.safetensors", pack / "experts.bin"):
            new_file(path, self.SIZE)
            path.read_bytes()   # in the cache again, as after a build or a verify
        (pack / "manifest.json").write_text(json.dumps({"payload_bytes": self.SIZE}))
        real_run = subprocess.run

        def generate(command, **options):
            if "generate" not in command:
                return real_run(command, **options)
            directory = options["env"].get("STREAMLX_EXPERT_PACK")
            report = {"expert_pack": directory and str(Path(directory) / "experts.bin"),
                      "prompt_tokens": 3, "completion_tokens": 2, "token_ids": [1, 2],
                      "text": "ok", "tokens_per_second": 4.0, "decode_reads": 5,
                      "decode_bytes": 6, "peak_mlx_bytes": 7, "load_and_prefill_seconds": 0.5,
                      "decode_seconds": 0.5, "decode_fetch_seconds": 0.25,
                      "decode_hits": 8, "decode_misses": 9,
                      "darwin_decode_disk_read_bytes": 6, "darwin_process_disk_read_bytes": 6}
            Path(command[command.index("--report-json") + 1]).write_text(json.dumps(report))
            return subprocess.CompletedProcess(command, 0)

        argv = ["compare_pack.py", str(model), str(pack), "--out", str(out), *flags]
        with mock.patch("sys.argv", argv), redirect_stdout(io.StringIO()), \
                mock.patch.object(compare_pack.subprocess, "run", side_effect=generate), \
                mock.patch.object(compare_pack, "version", return_value="test"):
            self.assertEqual(compare_pack.main(), 0)
        return json.loads((out / "summary.json").read_text())

    def test_each_run_records_the_cache_state_it_started_with(self):
        summary = self.run_benchmark()
        self.assertEqual([run["arm"] for run in summary["runs"]],
                         ["stock", "packed", "packed", "stock"])
        for run in summary["runs"]:
            with self.subTest(run=run["run"]):
                self.assertEqual(run["shard_cache_bytes"], self.SIZE)
                self.assertEqual(run["pack_cache_bytes"],
                                 self.SIZE if run["arm"] == "packed" else 0)
        self.assertEqual(summary["medians"]["packed"]["pack_cache_bytes"], self.SIZE)

    def test_eviction_flag_starts_every_run_with_nothing_in_the_cache(self):
        summary = self.run_benchmark("--evict-file-cache")
        for run in summary["runs"]:
            with self.subTest(run=run["run"]):
                self.assertEqual((run["shard_cache_bytes"], run["pack_cache_bytes"]), (0, 0))
        self.assertIn("evicted", summary["file_cache"])

    def test_eviction_drops_every_arms_pack_before_stock_runs(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name).resolve()
        model, full, compact, out = root / "model", root / "full", root / "compact", root / "out"
        for d in (model, full, compact):
            d.mkdir()
        shard = model / "model.safetensors"
        full_bin, compact_bin = full / "experts.bin", compact / "experts.bin"
        for path in (shard, full_bin, compact_bin):
            new_file(path, self.SIZE)
            path.read_bytes()
        (full / "manifest.json").write_text(json.dumps({"layout": "full", "payload_bytes": self.SIZE}))
        (compact / "manifest.json").write_text(json.dumps({"layout": "compact", "payload_bytes": self.SIZE}))
        seen_during_stock = []
        real_run = subprocess.run

        def generate(command, **options):
            if "generate" not in command:
                return real_run(command, **options)
            directory = options["env"].get("STREAMLX_EXPERT_PACK")
            if directory is None:
                seen_during_stock.append((
                    compare_pack.file_cache_bytes(full_bin),
                    compare_pack.file_cache_bytes(compact_bin),
                ))
            else:
                (Path(directory) / "experts.bin").read_bytes()
            report = {"expert_pack": directory and str(Path(directory) / "experts.bin"),
                      "prompt_tokens": 3, "completion_tokens": 2, "token_ids": [1, 2],
                      "text": "ok", "tokens_per_second": 4.0, "decode_reads": 5,
                      "decode_bytes": 6, "peak_mlx_bytes": 7, "load_and_prefill_seconds": 0.5,
                      "decode_seconds": 0.5, "decode_fetch_seconds": 0.25,
                      "decode_hits": 8, "decode_misses": 9,
                      "darwin_decode_disk_read_bytes": 6, "darwin_process_disk_read_bytes": 6}
            Path(command[command.index("--report-json") + 1]).write_text(json.dumps(report))
            return subprocess.CompletedProcess(command, 0)

        argv = ["compare_pack.py", str(model), str(full), "--compact", str(compact),
                "--out", str(out), "--evict-file-cache"]
        with mock.patch("sys.argv", argv), redirect_stdout(io.StringIO()), \
                mock.patch.object(compare_pack.subprocess, "run", side_effect=generate), \
                mock.patch.object(compare_pack, "version", return_value="test"):
            self.assertEqual(compare_pack.main(), 0)
        self.assertEqual(len(seen_during_stock), 6)
        self.assertTrue(all(pair == (0, 0) for pair in seen_during_stock))

    def test_read_wait_and_miss_counts_reach_the_summary(self):
        summary = self.run_benchmark()
        self.assertEqual(summary["runs"][0]["decode_misses"], 9)
        self.assertEqual(summary["medians"]["stock"]["decode_hits"], 8)
        self.assertEqual(summary["medians"]["stock"]["decode_fetch_seconds"], 0.25)


if __name__ == "__main__":
    unittest.main()
