"""MCP server for WeightSmithy (optional extra: `pip install weightsmithy[mcp]`).

Thin wrapper over the `weightsmithy` CLI: the CLI remains the source of
truth (same binary the GUI and shell agents drive); this module only adds
typed tools + JSON contracts for MCP clients without shell access.

Run:  weightsmithy-mcp          (console script)
  or: python -m weightsmithy.mcp_server     (stdio transport)

The `mcp` package is imported lazily inside create_server(), so the pure
helpers (arg builders, event/report parsing) stay importable — and unit
testable — without the extra installed.
"""

import json
import os
import subprocess
from typing import Optional

from ._core import _first_json, find_binary


# ---------------------------------------------------------------------------
# Pure helpers (no mcp import needed)
# ---------------------------------------------------------------------------

def backend_for_path(path: str) -> str:
    return "llama" if str(path).lower().endswith(".gguf") else "candle"


def build_diff_args(base, tuned, name, out, max_rel_err=0.05, max_rank=8,
                    max_bytes=100_000_000, progress=False, dry_run=False):
    args = ["diff-recipe", "--base", str(base), "--tuned", str(tuned),
            "--name", str(name),
            "--max-rel-err", str(max_rel_err),
            "--max-rank", str(max_rank),
            "--max-bytes", str(max_bytes)]
    if progress:
        args.append("--progress")
    if dry_run:
        args.append("--dry-run")
    args.append(str(out))  # positional
    return args


def build_fidelity_args(base, mode, prompts, backend=None, config=None,
                        tokenizer=None, attach=False, max_tokens=32):
    args = ["fidelity", "--model", str(base),
            "--backend", backend or backend_for_path(base),
            "--mode", str(mode),
            "--prompts", ",".join(prompts),
            "--max-tokens", str(max_tokens)]
    if attach:
        args.append("--attach")
    if (backend or backend_for_path(base)) == "candle":
        if config:
            args += ["--config", str(config)]
        if tokenizer:
            args += ["--tokenizer", str(tokenizer)]
    return args


def build_generate_args(base, prompt, modes=None, backend=None, config=None,
                        tokenizer=None, max_tokens=32, temperature=0.0):
    args = ["generate-real", "--model", str(base),
            "--backend", backend or backend_for_path(base),
            "--prompt", str(prompt),
            "--max-tokens", str(max_tokens)]
    if temperature and float(temperature) > 0:
        args += ["--temperature", str(temperature)]
    if modes:
        if isinstance(modes, (str, os.PathLike)):
            modes = [modes]
        args += ["--modes", ",".join(str(m) for m in modes)]
    backend_eff = backend or backend_for_path(base)
    if backend_eff == "candle":
        if config:
            args += ["--config", str(config)]
        if tokenizer:
            args += ["--tokenizer", str(tokenizer)]
    return args


def parse_events(stderr_text: str):
    events = []
    for line in (stderr_text or "").splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return events


def summarize_extract(proc, out_path) -> dict:
    """Reduce a diff-recipe run (any exit code) to an agent-friendly summary."""
    report = None
    try:
        report = _first_json(proc.stdout or "")
    except Exception:
        report = None
    events = parse_events(proc.stderr or "")
    done = next((e for e in reversed(events) if e.get("type") == "done"), {})
    return {
        "exit_code": proc.returncode,
        "mode_path": str(out_path),
        "passed": bool(report.get("passed", done.get("passed", False))) if report or done else False,
        "refused": [e.get("tensor") for e in events if e.get("type") == "refused"],
        "unmatched": [e.get("tensor") for e in events if e.get("type") == "unmatched"],
        "patches": done.get("patches", len(report.get("tensors", [])) if report else 0),
        "bytes_est": done.get("bytes_est", report.get("total_bytes_est") if report else None),
        "report": report,
    }


def token_prefix_agreement(a, b) -> float:
    if not a and not b:
        return 1.0
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n / max(len(a), len(b), 1)


def first_divergence_char(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def _run(args, binary=None):
    exe = find_binary(binary)
    return subprocess.run([exe, *args], capture_output=True, text=True,
                          encoding="utf-8", errors="replace")


def _report_or_none(stdout):
    try:
        return _first_json(stdout or "")
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Server (mcp import lives here so helpers stay importable without the extra)
# ---------------------------------------------------------------------------

def create_server():
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError:  # mcp >= 2 renamed FastMCP -> MCPServer
        from mcp.server.mcpserver import MCPServer as FastMCP

    mcp = FastMCP("weightsmithy")

    @mcp.tool()
    def plan_diff(base: str, tuned: str, name: str = "recipe",
                  max_rel_err: float = 0.05, max_rank: int = 8) -> dict:
        """Dry-run the diff planner: slice plan + unmatched tensors as JSON.
        Fits nothing, writes nothing. Start here to sanity-check a pair."""
        args = build_diff_args(base, tuned, name, out="unused.ws.json",
                               max_rel_err=max_rel_err, max_rank=max_rank,
                               dry_run=True)
        proc = _run(args)
        plan = _report_or_none(proc.stdout)
        if plan is None:
            return {"error": "dry-run produced no JSON plan",
                    "exit_code": proc.returncode,
                    "stderr_tail": (proc.stderr or "")[-1000:]}
        return plan

    @mcp.tool()
    def extract_recipe(base: str, tuned: str, out: str, name: str = "recipe",
                       max_rel_err: float = 0.05, max_rank: int = 8,
                       max_bytes: int = 100_000_000) -> dict:
        """Extract a fine-tune recipe (mode JSON) from base+tuned.
        Always returns the report + refused/unmatched lists (exit code is
        informational: incomplete recipes still write the mode file)."""
        args = build_diff_args(base, tuned, name, out,
                               max_rel_err=max_rel_err, max_rank=max_rank,
                               max_bytes=max_bytes, progress=True)
        proc = _run(args)
        return summarize_extract(proc, out)

    @mcp.tool()
    def verify_recipe(base: str, mode: str, max_bytes: Optional[int] = None,
                      require_fidelity: bool = False) -> dict:
        """Verify a recipe against its frozen base (hash binding + budgets)."""
        args = ["verify", str(base), str(mode)]
        if max_bytes is not None:
            args += ["--max-bytes", str(max_bytes)]
        if require_fidelity:
            args.append("--require-fidelity")
        proc = _run(args)
        report = _report_or_none(proc.stdout)
        return {
            "passed": bool(report.get("passed")) if report else proc.returncode == 0,
            "exit_code": proc.returncode,
            "report": report,
            "output_tail": ((proc.stdout or "") + (proc.stderr or ""))[-1000:],
        }

    @mcp.tool()
    def fidelity_check(base: str, mode: str, prompts: list,
                       backend: Optional[str] = None, config: Optional[str] = None,
                       tokenizer: Optional[str] = None, attach: bool = False,
                       max_tokens: int = 32) -> dict:
        """Measure behavior preservation (greedy agreement + ppl drift).
        The report JSON is returned even when thresholds fail."""
        args = build_fidelity_args(base, mode, list(prompts), backend=backend,
                                   config=config, tokenizer=tokenizer,
                                   attach=attach, max_tokens=max_tokens)
        proc = _run(args)
        report = _report_or_none(proc.stdout)
        return {
            "exit_code": proc.returncode,
            "report": report,
            "passed": bool(report.get("passed")) if report else None,
            "output_tail": ((proc.stdout or "") + (proc.stderr or ""))[-1000:],
        }

    @mcp.tool()
    def generate_compare(base: str, mode: str, prompt: str,
                         backend: Optional[str] = None,
                         config: Optional[str] = None,
                         tokenizer: Optional[str] = None,
                         max_tokens: int = 32) -> dict:
        """Generate pristine vs patched and compare token-prefix agreement."""
        outs = {}
        for label, modes in (("base", None), ("patched", [mode])):
            args = build_generate_args(base, prompt, modes=modes, backend=backend,
                                       config=config, tokenizer=tokenizer,
                                       max_tokens=max_tokens)
            proc = _run(args)
            parsed = _report_or_none(proc.stdout)
            if parsed is None:
                return {"error": f"generate-real ({label}) produced no JSON",
                        "exit_code": proc.returncode,
                        "output_tail": ((proc.stdout or "") + (proc.stderr or ""))[-1000:]}
            outs[label] = parsed
        a_tokens = outs["base"].get("tokens", [])
        b_tokens = outs["patched"].get("tokens", [])
        return {
            "base_text": outs["base"].get("text", ""),
            "patched_text": outs["patched"].get("text", ""),
            "token_prefix_agreement": token_prefix_agreement(a_tokens, b_tokens),
            "first_divergence_char": first_divergence_char(
                outs["base"].get("text", ""), outs["patched"].get("text", "")),
        }

    return mcp


def main():
    create_server().run()


if __name__ == "__main__":
    main()
