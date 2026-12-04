"""The JSON report of `streamlx generate`, run on the toy checkpoint."""
import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import unittest
from unittest import mock

import toy
from streamlx import generate
from streamlx.integrate import aggregate_stats


class _Detokenizer:
    last_segment = text = ""

    def reset(self):
        pass

    def add_token(self, _token):
        pass

    def finalize(self):
        pass


class _Tokenizer:
    eos_token_ids = ()
    detokenizer = _Detokenizer()

    def encode(self, _prompt):
        return toy.prompt()


class GenerateReport(unittest.TestCase):
    def test_report_separates_read_wait_from_decode_time(self):
        ck = toy.Checkpoint()
        self.addCleanup(ck.close)
        model, pools = ck.streaming(2)
        reader = pools[0].reader
        self.addCleanup(reader.close)
        report = Path(ck.dir) / "report.json"
        # Eight of 32 experts a layer: decode steps miss, and none is a sweep.
        budget = 8 * sum(pool.expert_bytes for pool in pools.values()) / 2**30
        argv = ["generate", "--model", ck.dir, "--budget-gib", repr(budget), "--raw",
                "--max-tokens", "6", "--draft-head", "none", "--report-json", str(report)]
        loaded = (model, _Tokenizer(), pools, reader)
        with mock.patch("sys.argv", argv), \
                mock.patch.object(generate, "load_streaming_model", return_value=loaded), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(generate.main(), 0)
        record = json.loads(report.read_text())
        stats = aggregate_stats(pools)
        self.assertGreater(stats["misses"], 0)
        self.assertEqual(record["decode_misses"], stats["misses"])
        self.assertEqual(record["decode_hits"], stats["hits"])
        self.assertEqual(record["decode_fetch_seconds"], stats["fetch_s"])
        self.assertLessEqual(record["decode_fetch_seconds"], record["decode_seconds"])


if __name__ == "__main__":
    unittest.main()
