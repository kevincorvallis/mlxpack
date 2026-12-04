"""Client latency metrics must describe individual tokens, never buffered chunks."""
import io
import json
import sys
from unittest import mock
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks/systems"))
from resident import completion, replay_reference, steady_metrics


class ResidentControlTest(unittest.TestCase):
    def test_first_token_excluded_from_decode(self):
        result = steady_metrics([(1., [2]), (1.5, [3]), (3., [4])], 3)
        self.assertEqual(result["ttft_s"], 1.)
        self.assertEqual(result["client_decode_tps"], 1.)
        self.assertEqual(result["itl_p50_ms"], 1000.)
        self.assertEqual(result["itl_p95_ms"], 1450.)

    def test_buffered_tokens_have_no_individual_timing(self):
        result = steady_metrics([(1., [2, 3]), (1.1, [4])], 3)
        self.assertFalse(result["single_token_events"])
        self.assertIsNone(result["itl_p95_ms"])
        self.assertIsNone(result["client_decode_tps"])

    def test_missing_tokens_invalidate_the_run(self):
        with self.assertRaises(ValueError):
            steady_metrics([(1., [3])], 2)


    def test_replay_checks_prompt_and_every_returned_id(self):
        study = Path(__file__).resolve().parents[1] / "benchmarks/results/systems-20261204/control"
        replay = replay_reference(study / "metal-resident/request-01.json")
        self.assertEqual(len(replay["input_ids"]), 61)
        self.assertEqual(len(replay["output_ids"]), 64)
        with self.assertRaisesRegex(ValueError, "prompt IDs"):
            completion("http://localhost", [0], replay)

        def response(request, **kwargs):
            params = json.loads(request.data)
            forced = "root ::= " + " ".join(f"<[{token}]>" for token in replay["output_ids"])
            self.assertEqual(params["grammar"], forced)
            self.assertFalse(params["ignore_eos"])
            events = [{"tokens": [t]} for t in emitted]
            events.append({"stop": True, "tokens_predicted": 64,
                           "timings": {"prompt_n": 61, "prompt_per_second": 10}})
            return io.BytesIO(b"".join(b"data: " + json.dumps(e).encode() + b"\n" for e in events))

        emitted = list(replay["output_ids"])
        with mock.patch("urllib.request.urlopen", side_effect=response):
            actual = completion("http://localhost", replay["input_ids"], replay)
            self.assertEqual(actual["completion_tokens"], 64)
            emitted[-1] += 1
            with self.assertRaisesRegex(ValueError, "forced replay differed"):
                completion("http://localhost", replay["input_ids"], replay)


if __name__ == "__main__":
    unittest.main()
