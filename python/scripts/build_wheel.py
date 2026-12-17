"""Build a platform wheel with the Rust CLI binary bundled in.

Usage (from anywhere):
    python python/scripts/build_wheel.py [--llama] [--cuda]

Flavors: core (default), llama (--llama), cuda (--cuda, implies llama).
Steps: cargo build --release (-p weightsmithy-cli [--features llama[-cuda]]),
copy the binary into python/weightsmithy/_bin/ (plus CUDA runtime libs for
the cuda flavor), then `pip wheel`. The resulting wheel is platform-tagged
(win_amd64 / manylinux / macosx) because it carries the native binary as
package data. CUDA arch list: $WEIGHTSMITHY_CUDA_ARCHS or $CMAKE_CUDA_ARCHITECTURES,
default "80;86;89;90".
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


def _pick_soname(names) -> str:
    """Shortest versioned (*.so.*) name in a symlink chain is the SONAME."""
    versioned = [n for n in names if ".so." in n]
    return min(versioned, key=len) if versioned else names[0]


def _cuda_runtime_libs(env) -> list:
    """Locate CUDA runtime libraries to bundle (cublas family).

    Returns (source_path, dest_name) pairs. On Linux the toolkit ships
    symlink chains (libcublas.so -> .so.12 -> .so.12.x.y real file); bundle
    one copy per real library under its SONAME (the name the loader needs).
    """
    cuda_path = env.get("CUDA_PATH")
    roots = []
    if cuda_path:
        roots.append(Path(cuda_path))
    if os.name == "nt":
        base = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
        if base.is_dir():
            roots.extend(sorted(base.glob("v*"), reverse=True))
        lib_dirs = []
        for r in roots:
            lib_dirs += [r / "bin" / "x64", r / "bin"]
        pats = ["cublas*.dll", "cudart*.dll"]
    else:
        roots += [Path("/usr/local/cuda"), Path("/usr/lib/x86_64-linux-gnu")]
        lib_dirs = [r / "lib64" for r in roots[:1]] + roots[1:]
        pats = ["libcublas.so*", "libcublasLt.so*", "libcudart.so*"]
    found = []
    for d in lib_dirs:
        if not d.is_dir():
            continue
        for pat in pats:
            found.extend(sorted(d.glob(pat)))
        if found:
            break
    if not found:
        print(f"CUDA runtime lib search: roots={[str(r) for r in roots]}", flush=True)
        print(f"CUDA runtime lib search: dirs={[str(d) for d in lib_dirs]}", flush=True)
    if os.name == "nt":
        return [(p, p.name) for p in found]
    groups = {}
    for p in found:
        groups.setdefault(p.resolve(), []).append(p.name)
    return [(real, _pick_soname(names)) for real, names in sorted(groups.items())]


def main() -> int:
    argv = sys.argv[1:]
    cuda = "--cuda" in argv or os.environ.get("WEIGHTSMITHY_CUDA") == "1"
    llama = cuda or "--llama" in argv or os.environ.get("WEIGHTSMITHY_LLAMA") == "1"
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
    if cuda:
        env["WEIGHTSMITHY_CUDA_WHEEL"] = "1"
        archs = (os.environ.get("WEIGHTSMITHY_CUDA_ARCHS")
                 or os.environ.get("CMAKE_CUDA_ARCHITECTURES")
                 or "80;86;89;90")
        env["CMAKE_CUDA_ARCHITECTURES"] = archs
        print(f"CUDA architectures: {archs}", flush=True)
    cmd = ["cargo", "build", "--release", "-p", "weightsmithy-cli"]
    if cuda:
        cmd += ["--features", "llama-cuda"]
    elif llama:
        cmd += ["--features", "llama"]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    src = ROOT / "target" / "release" / EXE
    dst = BIN_DIR / EXE
    shutil.copy2(src, dst)
    print(f"bundled {src} -> {dst}", flush=True)
    # CUDA runtime libs travel with the exe in _bin/ (Windows loader finds
    # them beside the exe; Linux via the shim's LD_LIBRARY_PATH injection).
    for stale in BIN_DIR.glob("*cublas*"):
        stale.unlink()
    for stale in BIN_DIR.glob("*cudart*"):
        stale.unlink()
    if cuda:
        libs = _cuda_runtime_libs(env)
        if not libs:
            raise SystemExit("cuda flavor: no CUDA runtime libs found (set CUDA_PATH)")
        for lib, dest_name in libs:
            target = BIN_DIR / dest_name
            if not target.exists():
                shutil.copy2(lib, target)
                print(f"bundled CUDA lib {dest_name} ({lib.stat().st_size // (1024*1024)} MB)", flush=True)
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
