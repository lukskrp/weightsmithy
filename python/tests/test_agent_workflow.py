"""Agent-workflow rehearsal: drive the CLI exactly as an autonomous agent
would (shell out, parse JSON contracts, act on reports) to extract a
fine-tune recipe from a base+tuned pair WITHOUT any GUI.

Leg A (tiny safetensors pair, always runs): dry-run plan -> --progress
extraction event stream -> verify -> refusal/budget loop.
Leg B (SmolLM2 fixtures under data/pretrained, skipped when absent):
verify -> fidelity (parse report) -> fidelity --attach + verify
--require-fidelity consistency -> generate base-vs-patched compare.

Run:  python -m unittest python.tests.test_agent_workflow  (from repo root)
  or: python python/tests/test_agent_workflow.py
Binary discovery follows the shim rules ($WEIGHTSMITHY_BIN, repo builds,
bundled _bin). See AGENTS.md for the human-readable workflow.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    import numpy as np
    from safetensors.numpy import save_file

    HAVE_ST = True
except Exception:
    HAVE_ST = False

from weightsmithy._core import find_binary

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def run_cli(args):
    exe = find_binary()
    return subprocess.run(
        [exe, *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=900,
    )


def first_json(text):
    dec = json.JSONDecoder()
    i = text.find("{")
    while i != -1:
        try:
            obj, _ = dec.raw_decode(text[i:])
            return obj
        except Exception:
            i = text.find("{", i + 1)
    return None


def jsonl_events(stderr):
    events = []
    for line in stderr.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return events


def make_tiny_pair(workdir, noisy=False):
    rng = np.random.default_rng(7)
    embed = rng.standard_normal((8, 16), dtype=np.float32)
    q = rng.standard_normal((8, 8), dtype=np.float32)
    down = rng.standard_normal((8, 16), dtype=np.float32)
    if noisy:
        q_t = q + rng.standard_normal((8, 8), dtype=np.float32) * 0.5
    else:
        u = rng.standard_normal((8, 1), dtype=np.float32)
        v = rng.standard_normal((1, 8), dtype=np.float32)
        q_t = q + (u @ v) * 0.5
    down_t = down.copy()
    down_t[0, 0] += 0.25
    down_t[3, 5] -= 0.2
    base = os.path.join(workdir, "base.safetensors")
    tuned = os.path.join(workdir, "tuned.safetensors")
    save_file(
        {
            "model.embed_tokens.weight": embed,
            "model.layers.0.self_attn.q_proj.weight": q,
            "model.layers.0.mlp.down_proj.weight": down,
        },
        base,
    )
    save_file(
        {
            "model.embed_tokens.weight": embed,
            "model.layers.0.self_attn.q_proj.weight": q_t,
            "model.layers.0.mlp.down_proj.weight": down_t,
        },
        tuned,
    )
    return base, tuned


@unittest.skipUnless(HAVE_ST, "safetensors/numpy not available")
class TestAgentWorkflowTiny(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="ws-agent-tiny-")
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))

    def test_plan_extract_verify(self):
        base, tuned = make_tiny_pair(self.tmp)
        out = os.path.join(self.tmp, "recipe.ws.json")

        # 1) dry-run plan: JSON on stdout, no mode file written
        p = run_cli(["diff-recipe", "--base", base, "--tuned", tuned,
                     "--name", "agent-tiny", "--dry-run", out])
        self.assertEqual(p.returncode, 0, p.stderr)
        plan = json.loads(p.stdout)
        self.assertGreaterEqual(plan["total_slices"], 2)
        self.assertIn("patch_name", plan["slices"][0])
        self.assertFalse(os.path.exists(out))

        # 2) extraction with progress events; done event carries the verdict
        p = run_cli(["diff-recipe", "--base", base, "--tuned", tuned,
                     "--name", "agent-tiny", "--progress", out])
        events = jsonl_events(p.stderr)
        progress = [e for e in events if e.get("type") == "progress"]
        done = [e for e in events if e.get("type") == "done"]
        self.assertTrue(progress, p.stderr)
        self.assertEqual(progress[-1]["done"], progress[-1]["total"])
        self.assertEqual(len(done), 1)
        self.assertTrue(done[0]["passed"], done[0])
        self.assertEqual(done[0]["refused"], 0)
        report = first_json(p.stdout)
        self.assertIsNotNone(report)
        self.assertTrue(report["passed"])
        self.assertTrue(os.path.exists(out))

        # 3) verify against the frozen base
        p = run_cli(["verify", base, out])
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertTrue(first_json(p.stdout)["passed"])

    def test_refusal_budget_loop(self):
        base, tuned = make_tiny_pair(self.tmp, noisy=True)
        out = os.path.join(self.tmp, "recipe.ws.json")

        # Starved budget -> refusals (mode still written; done event says so)
        p = run_cli(["diff-recipe", "--base", base, "--tuned", tuned,
                     "--name", "agent-tiny", "--max-bytes", "300",
                     "--progress", out])
        done = [e for e in jsonl_events(p.stderr) if e.get("type") == "done"]
        self.assertEqual(len(done), 1)
        self.assertGreaterEqual(done[0]["refused"], 1, done[0])

        # Agent loop: restore the default budget and re-extract cleanly
        p = run_cli(["diff-recipe", "--base", base, "--tuned", tuned,
                     "--name", "agent-tiny", "--progress", out])
        done = [e for e in jsonl_events(p.stderr) if e.get("type") == "done"]
        self.assertEqual(len(done), 1)
        self.assertEqual(done[0]["refused"], 0, done[0])
        self.assertTrue(done[0]["passed"])


SMOL_DIR = os.path.join(ROOT, "data", "pretrained", "smollm2-135M")
FIXTURES = [
    os.path.join(SMOL_DIR, "model.safetensors"),
    os.path.join(SMOL_DIR, "config.json"),
    os.path.join(SMOL_DIR, "tokenizer.json"),
    os.path.join(ROOT, "data", "real-terse-lora.json"),
]


@unittest.skipUnless(all(os.path.exists(p) for p in FIXTURES),
                     "SmolLM2 fixtures not present under data/pretrained")
class TestAgentWorkflowSmolLM2(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="ws-agent-smol-")
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))
        self.base, self.config, self.tokenizer = FIXTURES[0], FIXTURES[1], FIXTURES[2]
        # Attach mutates the mode file — always work on a copy.
        self.mode = os.path.join(self.tmp, "recipe.ws.json")
        shutil.copy(FIXTURES[3], self.mode)

    def test_verify_fidelity_generate(self):
        # verify (structural gate)
        p = run_cli(["verify", self.base, self.mode])
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertTrue(first_json(p.stdout)["passed"])

        # fidelity WITHOUT attach: report JSON on stdout even on failure
        p = run_cli(["fidelity", "--model", self.base, "--backend", "candle",
                     "--config", self.config, "--tokenizer", self.tokenizer,
                     "--mode", self.mode,
                     "--prompts", "Write a haiku about the sea:,Answer tersely: photosynthesis.",
                     "--max-tokens", "8"])
        report = first_json(p.stdout)
        self.assertIsNotNone(report, p.stdout[-500:])
        self.assertIn("agreement", report)
        self.assertIn("passed", report)

        # fidelity WITH attach -> verify --require-fidelity must agree with it
        p = run_cli(["fidelity", "--model", self.base, "--backend", "candle",
                     "--config", self.config, "--tokenizer", self.tokenizer,
                     "--mode", self.mode,
                     "--prompts", "Write a haiku about the sea:,Answer tersely: photosynthesis.",
                     "--max-tokens", "8", "--attach"])
        attached = first_json(p.stdout)
        self.assertIsNotNone(attached, p.stdout[-500:])
        p = run_cli(["verify", self.base, self.mode, "--require-fidelity"])
        self.assertEqual(p.returncode == 0, bool(attached["passed"]),
                         "verify --require-fidelity must mirror the attached report")

        # generate base vs patched; compare token-prefix agreement
        outs = {}
        for label, extra in (("base", []), ("patched", ["--modes", self.mode])):
            p = run_cli(["generate-real", "--model", self.base, "--backend", "candle",
                         "--config", self.config, "--tokenizer", self.tokenizer,
                         "--prompt", "Write a haiku about the sea:",
                         "--max-tokens", "16", *extra])
            self.assertEqual(p.returncode, 0, p.stderr[-400:])
            outs[label] = first_json(p.stdout)
            self.assertTrue(outs[label]["text"])
        a, b = outs["base"]["tokens"], outs["patched"]["tokens"]
        prefix = 0
        while prefix < min(len(a), len(b)) and a[prefix] == b[prefix]:
            prefix += 1
        agreement = prefix / max(len(a), len(b), 1)
        self.assertGreater(agreement, 0.5, f"base/patched agreement too low: {agreement}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
