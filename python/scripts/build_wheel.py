"""Build a platform wheel with the Rust CLI binary bundled in.

Usage (from anywhere):
    python python/scripts/build_wheel.py [--llama]

Steps: cargo build --release (-p weightsmithy-cli [--features llama]),
copy the binary into python/weightsmithy/_bin/, then `pip wheel`.
The resulting wheel is platform-tagged (win_amd64 / manylinux / macosx)
because it carries the native binary as package data.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYDIR = ROOT / "python"
BIN_DIR = PYDIR / "weightsmithy" / "_bin"
EXE = "weightsmithy.exe" if os.name == "nt" else "weightsmithy"


def main() -> int:
    llama = "--llama" in sys.argv[1:] or os.environ.get("WEIGHTSMITHY_LLAMA") == "1"
    env = dict(os.environ)
    env.setdefault("CARGO_INCREMENTAL", "0")
    if llama:
        # Toolchain defaults for the llama.cpp (C++) build; harmless if the
        # vars are already set by the caller/CI.
        env["WEIGHTSMITHY_LLAMA_WHEEL"] = "1"
        if os.name == "nt":
            llvm_bin = r"C:\Program Files\LLVM\bin"
            if os.path.isdir(llvm_bin):
                env.setdefault("LIBCLANG_PATH", llvm_bin)
            env.setdefault("CMAKE_MSVC_RUNTIME_LIBRARY", "MultiThreaded")
            env.setdefault("RUSTFLAGS", "-C target-feature=+crt-static")
    cmd = ["cargo", "build", "--release", "-p", "weightsmithy-cli"]
    if llama:
        cmd += ["--features", "llama"]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    src = ROOT / "target" / "release" / EXE
    dst = BIN_DIR / EXE
    shutil.copy2(src, dst)
    print(f"bundled {src} -> {dst}", flush=True)
    dist = PYDIR / "dist"
    dist.mkdir(exist_ok=True)
    wheel_cmd = [sys.executable, "-m", "pip", "wheel", str(PYDIR), "-w", str(dist), "--no-deps"]
    print("+", " ".join(wheel_cmd), flush=True)
    subprocess.run(wheel_cmd, cwd=ROOT, env=env, check=True)
    wheels = sorted(dist.glob("*.whl"))
    for w in wheels:
        print("wheel:", w)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
