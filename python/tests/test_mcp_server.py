"""Unit tests for the MCP server's pure helpers (no `mcp` package needed:
the module imports it lazily inside create_server())."""

import os
import sys
import types
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from weightsmithy import mcp_server as ms


class TestArgBuilders(unittest.TestCase):
    def test_diff_args_positional_out_and_flags(self):
        args = ms.build_diff_args("b.safetensors", "t.safetensors", "r", "r.ws.json",
                                  max_rel_err=0.1, max_rank=4, progress=True)
        self.assertEqual(args[0], "diff-recipe")
        self.assertIn("--progress", args)
        self.assertIn("--max-rel-err", args)
        self.assertEqual(args[-1], "r.ws.json")

        dry = ms.build_diff_args("b", "t", "r", "r.ws.json", dry_run=True)
        self.assertIn("--dry-run", dry)
        self.assertNotIn("--progress", dry)

    def test_fidelity_args_backend_inference(self):
        candle = ms.build_fidelity_args("m.safetensors", "r.ws.json", ["p1", "p2"],
                                        config="c.json", tokenizer="t.json", attach=True)
        self.assertIn("--backend", candle)
        self.assertIn("candle", candle)
        self.assertIn("--config", candle)
        self.assertIn("--attach", candle)
        self.assertIn("p1,p2", candle)

        llama = ms.build_fidelity_args("m.gguf", "r.ws.json", ["p1"],
                                       config="ignored.json", tokenizer="ignored.json")
        self.assertIn("llama", llama)
        self.assertNotIn("--config", llama)

    def test_generate_args_modes_join(self):
        args = ms.build_generate_args("m.gguf", "hi", modes=["a.ws.json", "b.ws.json"])
        self.assertIn("--modes", args)
        self.assertIn("a.ws.json,b.ws.json", args)
        self.assertIn("llama", args)


class TestParsing(unittest.TestCase):
    def test_parse_events_skips_human_lines(self):
        stderr = 'unmatched: x\n{"type":"progress","done":1,"total":2}\n{"type":"done","passed":true}\n'
        events = ms.parse_events(stderr)
        self.assertEqual([e["type"] for e in events], ["progress", "done"])

    def test_summarize_extract_from_done_event_and_report(self):
        proc = types.SimpleNamespace(
            returncode=1,  # incomplete recipes exit nonzero but still write output
            stdout='{"passed": false, "refused": 1, "tensors": [1, 2], "total_bytes_est": 99}',
            stderr=(
                '{"type":"refused","tensor":"a.weight","reason":"budget"}\n'
                '{"type":"unmatched","tensor":"z.weight: only in tuned"}\n'
                '{"type":"progress","done":2,"total":2}\n'
                '{"type":"done","passed":false,"refused":1,"unmatched":1,"patches":1,"bytes_est":99}\n'
            ),
        )
        s = ms.summarize_extract(proc, "out.ws.json")
        self.assertFalse(s["passed"])
        self.assertEqual(s["refused"], ["a.weight"])
        self.assertEqual(s["unmatched"], ["z.weight: only in tuned"])
        self.assertEqual(s["bytes_est"], 99)
        self.assertEqual(s["mode_path"], "out.ws.json")

    def test_token_prefix_agreement(self):
        self.assertEqual(ms.token_prefix_agreement(["a", "b"], ["a", "b"]), 1.0)
        self.assertAlmostEqual(ms.token_prefix_agreement(["a", "b", "c", "d"], ["a", "x"]), 0.25)
        self.assertEqual(ms.token_prefix_agreement([], []), 1.0)

    def test_first_divergence_char(self):
        self.assertEqual(ms.first_divergence_char("hello sea", "hello sky"), 7)
        self.assertEqual(ms.first_divergence_char("", "abc"), 0)

    def test_backend_for_path(self):
        self.assertEqual(ms.backend_for_path("m.gguf"), "llama")
        self.assertEqual(ms.backend_for_path("M.GGUF"), "llama")
        self.assertEqual(ms.backend_for_path("m.safetensors"), "candle")


if __name__ == "__main__":
    unittest.main(verbosity=2)
