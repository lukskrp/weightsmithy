"""Generate per-sentence narration with Kokoro bm_george (Apache-2.0),
plus promo/src/voiceover/timings.json consumed by the Remotion timeline.

Voice: hexgrad/Kokoro-82M, British male `bm_george` at speed 0.95 —
chosen over Edge en-GB-RyanNeural for its older documentary register
(and clean local licensing). Each sentence is synthesized separately
so burned-in captions sync exactly; scene tails pad the total to ~90s.

Setup (isolated venv; see scripts/audition_kokoro.py for rationale):
    python -m venv .kokoro-venv
    .kokoro-venv\\Scripts\\pip install "kokoro>=0.9.4" soundfile
    .kokoro-venv\\Scripts\\pip install "misaki[en]" "torch==2.8.0"
    .kokoro-venv\\Scripts\\python -m spacy download en_core_web_sm
Run:
    .kokoro-venv\\Scripts\\python scripts/generate-voiceover.py
"""

import json
import math
import os

import numpy as np
import soundfile as sf
import torch
from kokoro import KPipeline

VOICE = "bm_george"
SPEED = 0.95
SR = 24000
FPS = 30
TARGET_FRAMES = 90 * FPS
SENTENCE_GAP = 8  # frames between sentences inside a scene
BASE_TAIL = 24  # frames after a scene's last sentence

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VO_DIR = os.path.join(ROOT, "public", "vo")
TIMINGS_PATH = os.path.join(ROOT, "src", "voiceover", "timings.json")

SCENES = [
    ("hook", [
        "Stop downloading the same model ten times.",
        "Every fine-tune arrives as another giant file.",
    ]),
    ("problem", [
        "Abliterated. Terse. Persona. Roleplay.",
        "Each: hundreds of megabytes. Nearly identical weights.",
        "Your disk fills up: the differences are tiny.",
    ]),
    ("idea", [
        "WeightSmithy flips the model.",
        "One frozen base. Every fine-tune as a small recipe: kilobytes, not gigabytes.",
        "Sparse, direction, or LoRA: the smallest fit that works.",
    ]),
    ("how", [
        "Download the base and the fine-tune.",
        "Diff them tensor by tensor; fit each change low-rank or sparse.",
        "Write the recipe, delete the fine-tune: keep base plus recipe. Forever.",
    ]),
    ("honest", [
        "It is honest about limits.",
        "LoRA-born fine-tunes extract exactly.",
        "Heavy retrains fit within tolerance, or are refused. Loudly. Never faked.",
    ]),
    ("verify", [
        "Recipes are verified against the exact base they came from.",
        "Fidelity checks agreement and perplexity: evidence stored in the recipe.",
    ]),
    ("apply", [
        "Apply in memory, quantized on a GPU, or expert by expert.",
        "Drive it from a terminal, teach your agent with MCP, or use the wizard.",
        "Windows, Linux, macOS.",
    ]),
    ("cta", [
        "One base file. Infinite recipes.",
        "WeightSmithy. Train elsewhere. Patch here.",
    ]),
]


def peak_normalize(audio):
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak <= 0:
        return audio
    return (audio * (0.89 / peak)).astype(np.float32)


def main():
    os.makedirs(VO_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(TIMINGS_PATH), exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}  voice: {VOICE} @ {SPEED}")
    pipe = KPipeline(lang_code="b", device=device)

    scenes = []
    n = 0
    total = 0
    for scene_id, sentences in SCENES:
        rows = []
        for sentence in sentences:
            n += 1
            fname = f"vo/{n:02d}.wav"
            fpath = os.path.join(ROOT, "public", fname)
            audio = np.concatenate(
                [a for _, _, a in pipe(sentence, voice=VOICE, speed=SPEED)]
            ).astype(np.float32)
            audio = peak_normalize(audio)
            sf.write(fpath, audio, SR)
            secs = len(audio) / SR
            frames = max(1, math.ceil(secs * FPS))
            rows.append({"file": fname, "text": sentence, "frames": frames})
            print(f"[{n:02d}] {secs:5.2f}s  {sentence}")
        scene_frames = sum(r["frames"] for r in rows) + SENTENCE_GAP * (len(rows) - 1) + BASE_TAIL
        scenes.append({"id": scene_id, "tailFrames": BASE_TAIL, "sentences": rows})
        total += scene_frames
        print(f"scene {scene_id}: {scene_frames} frames ({scene_frames / FPS:.1f}s)")

    # Distribute extra tail padding round-robin to land near the 90s target.
    idx = 0
    while total < TARGET_FRAMES:
        scenes[idx % len(scenes)]["tailFrames"] += 1
        total += 1
        idx += 1
    # If overshot, trim tails (floor 10 frames each).
    idx = 0
    while total > TARGET_FRAMES and any(s["tailFrames"] > 10 for s in scenes):
        s = scenes[idx % len(scenes)]
        if s["tailFrames"] > 10:
            s["tailFrames"] -= 1
            total -= 1
        idx += 1

    data = {"fps": FPS, "gapFrames": SENTENCE_GAP, "totalFrames": total, "scenes": scenes}
    with open(TIMINGS_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"TOTAL {total} frames = {total / FPS:.1f}s -> {TIMINGS_PATH}")


if __name__ == "__main__":
    main()
