"""The JSON report of `streamlx generate`, run on the toy checkpoint."""
import io
import json
import os
import time
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import unittest
from unittest import mock

import toy
from streamlx import generate
from streamlx.integrate import aggregate_stats
from streamlx.session import StreamingSession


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
        sess = StreamingSession(model=model, tokenizer=_Tokenizer(), pools=pools,
                                reader=reader, drafter=None, adapter=None, draft_k=0)
        with mock.patch.dict(os.environ, {"STREAMLX_LAUNCH_PERF_COUNTER": str(time.perf_counter())}), \
                mock.patch.object(generate, "process_disk_read_bytes", return_value=None), \
                mock.patch("sys.argv", argv), \
                mock.patch.object(generate, "load_session", return_value=sess), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(generate.main(), 0)
        record = json.loads(report.read_text())
        stats = aggregate_stats(pools)
        offsets = record["token_emission_offsets_from_model_start_s"]
        self.assertEqual(len(offsets), 6)
        self.assertIsNone(record["darwin_decode_disk_read_bytes"])
        self.assertEqual(record["decode_pack_reads"], 0)
        self.assertEqual(record["decode_bytes"], record["decode_shard_requested_bytes"])
        self.assertEqual(offsets, sorted(offsets))
        self.assertEqual(record["prompt_token_ids"], list(toy.prompt()))
        self.assertGreaterEqual(record["launch_to_first_token_seconds"], offsets[0])
        self.assertIsNone(record["launch_to_first_visible_seconds"])
        self.assertGreater(record["peak_process_rss_bytes"], 0)
        self.assertGreaterEqual(offsets[0], record["prefill_forward_seconds"])
        self.assertAlmostEqual(record["prefill_tokens_per_second"] * record["prefill_forward_seconds"],
                               record["prompt_tokens"])
        self.assertGreater(stats["misses"], 0)
        self.assertEqual(record["decode_misses"], stats["misses"])
        self.assertEqual(record["decode_hits"], stats["hits"])
        self.assertEqual(record["decode_fetch_seconds"], stats["fetch_s"])
        self.assertLessEqual(record["decode_fetch_seconds"], record["decode_seconds"])


if __name__ == "__main__":
    unittest.main()
