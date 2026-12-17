"""Thin Python shim over the Rust `weightsmithy` CLI.

Positioning: train elsewhere (PEFT/TRL/…), patch here. This module shells
out to the CLI binary — no PyO3, no reimplementation of mode math in Python.
Binary discovery order:

1. explicit `binary=` argument,
2. `$WEIGHTSMITHY_BIN`,
3. bundled `<package>/_bin/weightsmithy(.exe)`,
4. `weightsmithy` on `PATH`,
5. repo-checkout fallbacks (`target/debug`, then `target/release`).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional, Sequence


class WeightSmithyError(RuntimeError):
    """CLI invocation failed (carries returncode/stdout/stderr)."""

    def __init__(self, message: str, returncode: Optional[int] = None,
                 stdout: str = "", stderr: str = ""):
        super().__init__(message)
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def find_binary(binary: Optional[str | os.PathLike] = None) -> str:
    """Locate the `weightsmithy` CLI binary (see module docstring)."""
    candidates: list[Path] = []
    if binary:
        candidates.append(Path(binary))
    env = os.environ.get("WEIGHTSMITHY_BIN")
    if env:
        candidates.append(Path(env))
    pkg = Path(__file__).resolve().parent
    exe = "weightsmithy.exe" if os.name == "nt" else "weightsmithy"
    # Repo-checkout builds win over a stale bundled _bin from an old wheel build.
    repo = pkg.parents[1]
    if (repo / "Cargo.toml").is_file():
        candidates.append(repo / "target" / "debug" / exe)
        candidates.append(repo / "target" / "release" / exe)
    candidates.append(pkg / "_bin" / exe)
    which = shutil.which("weightsmithy")
    if which:
        candidates.append(Path(which))
    candidates.append(repo / "target" / "debug" / exe)
    candidates.append(repo / "target" / "release" / exe)
    for c in candidates:
        if c.is_file():
            return str(c)
    raise WeightSmithyError(
        "weightsmithy CLI binary not found. Build it "
        "(`cargo build -p weightsmithy-cli`), set $WEIGHTSMITHY_BIN, "
        "or place it on PATH / in weightsmithy/_bin/."
    )


def _child_env(binary: str) -> dict:
    """Child-process env with bundled CUDA libs (if any) on the loader path.

    CUDA-flavored wheels ship cublas/cudart beside the exe in `_bin/`;
    Windows finds them via the exe dir + PATH, Linux needs LD_LIBRARY_PATH.
    """
    env = dict(os.environ)
    bindir = Path(binary).resolve().parent
    has_cuda_libs = any(bindir.glob("*cublas*")) or any(bindir.glob("*cudart*"))
    if has_cuda_libs:
        if os.name == "nt":
            env["PATH"] = str(bindir) + os.pathsep + env.get("PATH", "")
        else:
            prev = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = str(bindir) + (os.pathsep + prev if prev else "")
    return env


def run_cli(args: Sequence[str], binary: Optional[str | os.PathLike] = None,
            check: bool = True) -> subprocess.CompletedProcess:
    exe = find_binary(binary)
    proc = subprocess.run(
        [exe, *[str(a) for a in args]],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_child_env(exe),
    )
    if check and proc.returncode != 0:
        raise WeightSmithyError(
            f"weightsmithy {' '.join(str(a) for a in args)} failed (exit {proc.returncode})",
            returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr,
        )
    return proc


def _first_json(text: str) -> Any:
    start = text.find("{")
    if start < 0:
        raise WeightSmithyError(f"no JSON object in CLI output: {text[:200]!r}")
    value, _ = json.JSONDecoder().raw_decode(text[start:])
    return value


def run_json(args: Sequence[str], binary: Optional[str | os.PathLike] = None,
             check: bool = True) -> Any:
    """Run the CLI and parse the first JSON object from stdout."""
    proc = run_cli(args, binary=binary, check=check)
    try:
        return _first_json(proc.stdout)
    except WeightSmithyError:
        raise WeightSmithyError(
            f"could not parse JSON from weightsmithy output (exit {proc.returncode})",
            returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr,
        )


# ---------------------------------------------------------------------------
# Mode files (pure Python; no binary needed)
# ---------------------------------------------------------------------------

def load_mode(path: str | os.PathLike) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def save_mode(mode: dict, path: str | os.PathLike) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(mode, fh, indent=2)
        fh.write("\n")


# ---------------------------------------------------------------------------
# CLI-backed helpers
# ---------------------------------------------------------------------------

def verify(model, mode, *, max_touched_fraction=None, max_abs_delta=None,
           max_norm_drift=None, max_bytes=None, require_fidelity=False,
           binary=None) -> dict:
    """Verify a mode against a base; returns the JSON report dict."""
    args = ["verify", str(model), str(mode)]
    if max_touched_fraction is not None:
        args += ["--max-touched-fraction", str(max_touched_fraction)]
    if max_abs_delta is not None:
        args += ["--max-abs-delta", str(max_abs_delta)]
    if max_norm_drift is not None:
        args += ["--max-norm-drift", str(max_norm_drift)]
    if max_bytes is not None:
        args += ["--max-bytes", str(max_bytes)]
    if require_fidelity:
        args += ["--require-fidelity"]
    proc = run_cli(args, binary=binary, check=False)
    report = _first_json(proc.stdout)
    if proc.returncode != 0 and report["passed"]:
        # CLI bails after printing a passing report only on file-level
        # failures already reflected in `passed`; surface anything else.
        raise WeightSmithyError(
            f"verify failed (exit {proc.returncode})",
            returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr,
        )
    return report


def apply_mode(model, mode, binary=None) -> str:
    """Apply one mode in-memory (PoC path); returns CLI stdout."""
    return run_cli(["apply", str(model), str(mode)], binary=binary).stdout


def import_lora(adapter, base, name, out, *, alpha=None, adapter_config=None,
                binary=None) -> str:
    """Import a PEFT safetensors or GGUF llama.cpp adapter as a v2 mode."""
    args = ["import-lora", "--adapter", str(adapter), "--base", str(base),
            "--name", str(name)]
    if alpha is not None:
        args += ["--alpha", str(alpha)]
    if adapter_config is not None:
        args += ["--adapter-config", str(adapter_config)]
    args.append(str(out))
    return run_cli(args, binary=binary).stdout


def export_lora(base, modes, out, binary=None) -> str:
    """Export LoRA mode(s) as a standard llama.cpp adapter GGUF.

    Needs a llama-featured CLI build.
    """
    if isinstance(modes, (str, os.PathLike)):
        modes = [modes]
    args = ["export-lora", "--base", str(base),
            "--modes", ",".join(str(m) for m in modes), "--out", str(out)]
    return run_cli(args, binary=binary).stdout


def diff_recipe(base, tuned, name, out, *, max_rel_err=0.05, max_rank=8,
                max_bytes=100_000_000, noise_mult=1.0, tensors=None,
                emit_script=None, base_repo=None, tuned_repo=None,
                binary=None) -> dict:
    """Diff a finetune against its original; returns the recipe report.

    The CLI writes the mode even when the recipe is incomplete/refused and
    exits nonzero in that case; this helper always parses the report from
    stdout (check `report["passed"]` / `report["refused"]`) and only raises
    if no report was produced at all.
    """
    args = ["diff-recipe", "--base", str(base), "--tuned", str(tuned),
            "--name", str(name),
            "--max-rel-err", str(max_rel_err),
            "--max-rank", str(max_rank),
            "--max-bytes", str(max_bytes),
            "--noise-mult", str(noise_mult)]
    if tensors:
        if isinstance(tensors, (str, os.PathLike)):
            tensors = [tensors]
        args += ["--tensors", ",".join(str(t) for t in tensors)]
    if emit_script is not None:
        args += ["--emit-script", str(emit_script)]
    if base_repo is not None:
        args += ["--base-repo", str(base_repo)]
    if tuned_repo is not None:
        args += ["--tuned-repo", str(tuned_repo)]
    args.append(str(out))
    return run_json(args, binary=binary, check=False)


def generate_real(model, prompt, *, config=None, tokenizer=None, modes=None,
                  backend=None, max_tokens=32, temperature=0.0, top_k=0,
                  seed=42, n_gpu_layers=0, binary=None) -> dict:
    """Generate with a (patched) model; returns the JSON output dict.

    Candle backend needs `config`/`tokenizer`; llama backend
    (`backend="llama"`, featured build) needs neither.
    """
    args = ["generate-real", "--model", str(model), "--prompt", str(prompt),
            "--max-tokens", str(max_tokens)]
    if config is not None:
        args += ["--config", str(config)]
    if tokenizer is not None:
        args += ["--tokenizer", str(tokenizer)]
    if modes:
        if isinstance(modes, (str, os.PathLike)):
            modes = [modes]
        args += ["--modes", ",".join(str(m) for m in modes)]
    if backend is not None:
        args += ["--backend", str(backend)]
    if temperature:
        args += ["--temperature", str(temperature)]
    if top_k:
        args += ["--top-k", str(top_k)]
    if n_gpu_layers:
        args += ["--n-gpu-layers", str(n_gpu_layers)]
    args += ["--seed", str(seed)]
    return run_json(args, binary=binary)


# ---------------------------------------------------------------------------
# Hugging Face Hub fetch/push (optional dep: weightsmithy[hub])
# ---------------------------------------------------------------------------

def _hf_module(hf=None):
    if hf is not None:
        return hf
    try:
        import huggingface_hub
        return huggingface_hub
    except ImportError as e:
        raise WeightSmithyError(
            "huggingface_hub is not installed; install with `pip install weightsmithy[hub]`"
        ) from e


def hub_fetch(repo_id, filename=None, local_dir=None, revision=None, hf=None) -> str:
    """Download a model/file from the Hub; returns the local path.

    With `filename`: single-file download (`hf_hub_download`). Without:
    whole-repo snapshot (`snapshot_download`). Uses $HF_TOKEN if set by the
    hub library itself.
    """
    mod = _hf_module(hf)
    try:
        if filename:
            return str(mod.hf_hub_download(repo_id=repo_id, filename=filename,
                                           local_dir=local_dir, revision=revision))
        return str(mod.snapshot_download(repo_id=repo_id, local_dir=local_dir,
                                         revision=revision))
    except Exception as e:
        raise WeightSmithyError(f"hub fetch failed for {repo_id}: {e}") from e


def push_mode(mode_path, repo_id, *, path_in_repo=None, commit_message=None,
              token=None, private=None, create=True, hf=None) -> str:
    """Upload a mode file to a Hub repo (creating it if needed).

    Returns the upload result (commit URL/handle as str). Needs a token with
    write access: pass `token=` or set $HF_TOKEN.
    """
    mod = _hf_module(hf)
    api = mod.HfApi(token=token)
    try:
        if create:
            api.create_repo(repo_id, private=private, exist_ok=True)
        result = api.upload_file(
            path_or_fileobj=str(mode_path),
            path_in_repo=path_in_repo or os.path.basename(str(mode_path)),
            repo_id=repo_id,
            commit_message=commit_message or f"Add {os.path.basename(str(mode_path))} (WeightSmithy mode)",
        )
    except Exception as e:
        raise WeightSmithyError(f"hub push failed for {repo_id}: {e}") from e
    return str(result)


def console_main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point for the `weightsmithy` console script (passthrough)."""
    args = list(sys.argv[1:] if argv is None else argv)
    exe = find_binary()
    proc = subprocess.run([exe, *args], env=_child_env(exe))
    return proc.returncode


__all__ = [
    "WeightSmithyError",
    "find_binary",
    "run_cli",
    "run_json",
    "load_mode",
    "save_mode",
    "verify",
    "apply_mode",
    "import_lora",
    "export_lora",
    "diff_recipe",
    "generate_real",
    "hub_fetch",
    "push_mode",
    "console_main",
]
