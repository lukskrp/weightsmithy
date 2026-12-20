"""Audition Kokoro British-male voices for the promo narration.

Generates promo/audition/*.wav for bm_george (0.85/0.80), bm_lewis (0.85)
and bm_fable (0.85) on six representative promo lines, peak-normalised,
plus one concatenated reel per candidate for easy listening. Prints a
duration table next to the current Ryan (Edge TTS) reference durations
from src/voiceover/timings.json.

Setup (isolated venv, Windows):
    python -m venv .kokoro-venv
    .kokoro-venv\\Scripts\\pip install "kokoro>=0.9.4" soundfile
    .kokoro-venv\\Scripts\\pip install "misaki[en]" "torch==2.8.0"
    .kokoro-venv\\Scripts\\python -m spacy download en_core_web_sm
    # torch pinned: >=2.16 removed torch.jit.script which
    # curated-transformers (misaki dep) still uses. CPU wheel is fine
    # for audition-length lines; swap for a CUDA wheel to use the GPU.
    # if the phonemizer complains, install espeak-ng from
    # https://github.com/espeak-ng/espeak-ng/releases (.msi) and ensure
    # `espeak-ng --version` works from a fresh terminal.
Run:
    .kokoro-venv\\Scripts\\python scripts/audition_kokoro.py
"""

import json
import os

import numpy as np
import soundfile as sf
import torch
from kokoro import KPipeline

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "audition")
os.makedirs(OUT, exist_ok=True)

LINES = [
    "Stop downloading the same model ten times.",
    "WeightSmithy flips the model.",
    "One frozen base. Every fine-tune as a small recipe: kilobytes, not gigabytes.",
    "Write the recipe, delete the fine-tune: keep base plus recipe. Forever.",
    "One base file. Infinite recipes.",
    "WeightSmithy. Train elsewhere. Patch here.",
]

CANDIDATES = [
    ("bm_george", 0.85),
    ("bm_george", 0.8),
    ("bm_lewis", 0.85),
    ("bm_fable", 0.85),
]

SR = 24000
GAP = np.zeros(int(0.4 * SR), dtype=np.float32)


def peak_normalize(audio):
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak <= 0:
        return audio
    return (audio * (0.89 / peak)).astype(np.float32)


def ryan_durations():
    path = os.path.join(ROOT, "src", "voiceover", "timings.json")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    by_text = {}
    for scene in data["scenes"]:
        for s in scene["sentences"]:
            by_text[s["text"]] = s["frames"] / data["fps"]
    return by_text


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    pipe = KPipeline(lang_code="b", device=device)
    ryan = ryan_durations()

    print(f"{'voice':12s} {'spd':>5s}  " + "  ".join(f"L{i+1:02d}" for i in range(len(LINES))) + "   Ryan")
    for voice, speed in CANDIDATES:
        chunks = []
        durs = []
        for li, line in enumerate(LINES, 1):
            audio = np.concatenate(
                [a for _, _, a in pipe(line, voice=voice, speed=speed)]
            ).astype(np.float32)
            audio = peak_normalize(audio)
            name = f"{voice}_{speed}_{li:02d}.wav"
            sf.write(os.path.join(OUT, name), audio, SR)
            chunks.append(audio)
            chunks.append(GAP.copy())
            durs.append(len(audio) / SR)
        reel = np.concatenate(chunks[:-1]) if len(chunks) > 1 else chunks[0]
        sf.write(os.path.join(OUT, f"{voice}_{speed}_all.wav"), reel, SR)
        ryan_durs = [ryan.get(line) for line in LINES]
        print(
            f"{voice:12s} {speed:5.2f}  "
            + "  ".join(f"{d:4.1f}s" for d in durs)
            + "   "
            + "  ".join(f"{d:4.1f}s" if d else "  - " for d in ryan_durs)
        )
    print(f"wrote reels + per-line WAVs to {OUT}")


if __name__ == "__main__":
    main()
