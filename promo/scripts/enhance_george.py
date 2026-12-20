"""Enhance the bm_george audition renders (clarity / depth / emphasis).

Variants (per promo line + concatenated reels in promo/audition/):
  george_v1  bm_george@0.85 + mastering: rubberband pitch -2st,
             highpass 70Hz, -2dB @300Hz (mud), +4dB @3.5kHz (presence),
             treble shelf, loudnorm -16 LUFS.
  george_v2  same chain at -3st (deeper).
  george_blend  Kokoro voice blend 0.7*george + 0.3*lewis regenerated
             at speed 0.9, then the V1 mastering chain.

Run with the Kokoro venv:
    .kokoro-venv\\Scripts\\python scripts/enhance_george.py
Requires ffmpeg on PATH (rubberband filter preferred; falls back to
asetrate+atempo pitch shift when unavailable).
"""

import os
import subprocess

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUD = os.path.join(ROOT, "audition")
SR = 24000
GAP = np.zeros(int(0.4 * SR), dtype=np.float32)

LINES = [
    "Stop downloading the same model ten times.",
    "WeightSmithy flips the model.",
    "One frozen base. Every fine-tune as a small recipe: kilobytes, not gigabytes.",
    "Write the recipe, delete the fine-tune: keep base plus recipe. Forever.",
    "One base file. Infinite recipes.",
    "WeightSmithy. Train elsewhere. Patch here.",
]


def pitch_chain(pitch: float) -> str:
    eq = (
        "highpass=f=70,"
        "equalizer=f=300:width_type=o:width=1:g=-2,"
        "equalizer=f=3500:width_type=o:width=1:g=4,"
        "treble=g=2:f=8000,"
        "loudnorm=I=-16:TP=-1.5:LRA=11"
    )
    return f"rubberband=pitch={pitch},{eq}"


def pitch_chain_fallback(pitch: float) -> str:
    tempo = 1.0 / pitch
    eq = (
        "highpass=f=70,"
        "equalizer=f=300:width_type=o:width=1:g=-2,"
        "equalizer=f=3500:width_type=o:width=1:g=4,"
        "treble=g=2:f=8000,"
        "loudnorm=I=-16:TP=-1.5:LRA=11"
    )
    return f"asetrate={SR}*{pitch},aresample={SR},atempo={tempo:.4f},{eq}"


def apply_chain(src: str, dst: str, pitch: float) -> None:
    for chain in (pitch_chain(pitch), pitch_chain_fallback(pitch)):
        p = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", src, "-af", chain, dst],
            capture_output=True, text=True,
        )
        if p.returncode == 0 and os.path.exists(dst):
            return
    raise RuntimeError(f"ffmpeg chain failed for {src}:\n{p.stderr[-500:]}")


def concat_reel(paths, out_path):
    chunks = []
    for p in paths:
        audio, _ = sf.read(p)
        chunks.append(audio.astype(np.float32))
        chunks.append(GAP.copy())
    reel = np.concatenate(chunks[:-1]) if len(chunks) > 1 else chunks[0]
    sf.write(out_path, reel, SR)


def master_set(tag: str, pitch: float):
    outs = []
    for i in range(1, 7):
        src = os.path.join(AUD, f"bm_george_0.85_{i:02d}.wav")
        dst = os.path.join(AUD, f"george_{tag}_{i:02d}.wav")
        apply_chain(src, dst, pitch)
        outs.append(dst)
    concat_reel(outs, os.path.join(AUD, f"george_{tag}_all.wav"))
    print(f"{tag}: wrote {len(outs)} lines + reel")


def blend_set():
    try:
        import torch
        from huggingface_hub import hf_hub_download
        from kokoro import KPipeline
    except Exception as e:  # pragma: no cover - environment dependent
        print(f"blend skipped (import failed): {e}")
        return

    def load_voice(name):
        path = hf_hub_download(
            repo_id="hexgrad/Kokoro-82M", filename=f"voices/{name}.pt"
        )
        return torch.load(path, weights_only=True)

    try:
        blended = 0.7 * load_voice("bm_george") + 0.3 * load_voice("bm_lewis")
    except Exception as e:
        print(f"blend skipped (voice load failed): {e}")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = KPipeline(lang_code="b", device=device)
    outs = []
    for i, line in enumerate(LINES, 1):
        audio = np.concatenate(
            [a for _, _, a in pipe(line, voice=blended, speed=0.9)]
        ).astype(np.float32)
        raw = os.path.join(AUD, f"george_blend_raw_{i:02d}.wav")
        sf.write(raw, audio, SR)
        dst = os.path.join(AUD, f"george_blend_{i:02d}.wav")
        apply_chain(raw, dst, 0.8909)
        outs.append(dst)
        os.remove(raw)
    concat_reel(outs, os.path.join(AUD, "george_blend_all.wav"))
    print(f"blend: wrote {len(outs)} lines + reel")


def main():
    master_set("v1", 0.8909)  # -2 semitones
    master_set("v2", 0.8409)  # -3 semitones (deeper)
    blend_set()
    print(f"done -> {AUD}")


if __name__ == "__main__":
    main()
