"""Generate per-sentence British-male TTS narration (Edge neural voice)
plus promo/src/voiceover/timings.json consumed by the Remotion timeline.

Voice: en-GB-RyanNeural at -8% rate (crisp older British male narrator).
Each sentence is synthesized separately so burned-in captions can sync
exactly; scene tails are padded so the total lands near 90 seconds.

Usage:  pip install edge-tts mutagen && npm run voiceover
"""

import asyncio
import json
import math
import os

import edge_tts
from mutagen.mp3 import MP3

VOICE = "en-GB-RyanNeural"
RATE = "+12%"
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


async def synth(text, path):
    await edge_tts.Communicate(text, voice=VOICE, rate=RATE).save(path)


async def main():
    os.makedirs(VO_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(TIMINGS_PATH), exist_ok=True)
    scenes = []
    n = 0
    total = 0
    for si, (scene_id, sentences) in enumerate(SCENES):
        rows = []
        for sentence in sentences:
            n += 1
            fname = f"vo/{n:02d}.mp3"
            fpath = os.path.join(ROOT, "public", fname)
            await synth(sentence, fpath)
            secs = MP3(fpath).info.length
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
    asyncio.run(main())
