"""Round-2 voice audition: raw Kokoro variants (no pitch/EQ processing).

The processing chain in enhance_george.py (pitch-down + EQ + loudnorm)
tends to turn a low male voice growly, so this round isolates the raw
model output:
  - george_095 / george_100 : bm_george at speed 0.95 / 1.0 (faster
    delivery often articulates clearer than stretched 0.85)
  - raw_blend               : 0.7*bm_george + 0.3*bm_lewis at 0.9,
    peak-normalised only

Outputs (per-line WAVs + concatenated reels) in promo/audition/.
Run with the Kokoro venv:
    .kokoro-venv\\Scripts\\python scripts/audition_round2.py
"""

import os

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from kokoro import KPipeline

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUD = os.path.join(ROOT, "audition")
os.makedirs(AUD, exist_ok=True)

LINES = [
    "Stop downloading the same model ten times.",
    "WeightSmithy flips the model.",
    "One frozen base. Every fine-tune as a small recipe: kilobytes, not gigabytes.",
    "Write the recipe, delete the fine-tune: keep base plus recipe. Forever.",
    "One base file. Infinite recipes.",
    "WeightSmithy. Train elsewhere. Patch here.",
]

SR = 24000
GAP = np.zeros(int(0.4 * SR), dtype=np.float32)


def peak_normalize(audio):
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak <= 0:
        return audio
    return (audio * (0.89 / peak)).astype(np.float32)


def load_voice(name):
    path = hf_hub_download(repo_id="hexgrad/Kokoro-82M", filename=f"voices/{name}.pt")
    return torch.load(path, weights_only=True)


def render(pipe, voice, speed, tag):
    chunks = []
    durs = []
    for i, line in enumerate(LINES, 1):
        audio = np.concatenate(
            [a for _, _, a in pipe(line, voice=voice, speed=speed)]
        ).astype(np.float32)
        audio = peak_normalize(audio)
        sf.write(os.path.join(AUD, f"{tag}_{i:02d}.wav"), audio, SR)
        chunks.append(audio)
        chunks.append(GAP.copy())
        durs.append(len(audio) / SR)
    reel = np.concatenate(chunks[:-1]) if len(chunks) > 1 else chunks[0]
    sf.write(os.path.join(AUD, f"{tag}_all.wav"), reel, SR)
    print(f"{tag}: " + "  ".join(f"{d:.1f}s" for d in durs))


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    pipe = KPipeline(lang_code="b", device=device)

    render(pipe, "bm_george", 0.95, "george_095")
    render(pipe, "bm_george", 1.0, "george_100")

    blended = 0.7 * load_voice("bm_george") + 0.3 * load_voice("bm_lewis")
    render(pipe, blended, 0.9, "raw_blend")
    print("done")


if __name__ == "__main__":
    main()
