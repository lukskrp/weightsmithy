# WeightSmithy promo video (Remotion)

A ~100-second, 1920×1080, 30 fps promotional video for WeightSmithy,
built entirely in code with [Remotion](https://www.remotion.dev):
animated diagrams, a simulated terminal, and burned-in captions over
a Kokoro `bm_george` narration (Apache-2.0, local, speed 0.95 — an
older British documentary register chosen after A/B auditions against
Edge Ryan/Thomas voices; see `scripts/audition_*.py`). The earlier
Ryan-narrated render is kept backed up at
`out/weightsmithy-promo-ryan.mp4` (gitignored).

## Regenerate

```sh
# prerequisites: Node 22+, ffmpeg on PATH (or Remotion's bundled compositor)
# voiceover needs the Kokoro venv (see scripts/generate-voiceover.py docstring):
#   python -m venv .kokoro-venv
#   .kokoro-venv\Scripts\pip install "kokoro>=0.9.4" soundfile "misaki[en]" "torch==2.8.0"
#   .kokoro-venv\Scripts\python -m spacy download en_core_web_sm
npm install
.kokoro-venv\Scripts\python scripts/generate-voiceover.py   # optional: re-synthesize TTS + timings
npm run dev                         # Remotion Studio preview
npm run render                      # -> out/weightsmithy-promo.mp4
```

Changing the script: edit `SCENES` in `scripts/generate-voiceover.py`,
re-run `npm run voiceover` (regenerates `public/vo/*.mp3` +
`src/voiceover/timings.json` with per-sentence durations padded to
~90 s), then `npm run render`. Scene timing, audio placement and
captions all derive from `timings.json` — never hand-edit frame counts.

## Structure

- `src/Root.tsx` — composition registration (duration from timings)
- `src/Promo.tsx` — scene sequencing + transitions
- `src/lib/timeline.ts` — lays out sentences within scenes with gaps/tails
- `src/scenes/` — Hook/Problem, Idea/How, Honest/Verify, Apply/CTA
- `src/components/` — SceneFade (audio + captions), CaptionBar, shared bits
- `src/theme.ts` — palette/type tokens (mirrors `gui/src/styles.css`)
- `public/vo/` — per-sentence narration MP3s; `public/icon.png` — logo

## Taglines

Chosen for the end card: **“One base file. Infinite recipes.”** with
subline “WeightSmithy — Train elsewhere. Patch here.”

Alternatives considered:

1. “Train elsewhere. Patch here.” (project tagline — used as subline)
2. “Fine-tunes as recipes, not downloads.”
3. “Keep the base. Carry the recipe.”
4. “Stop downloading the same model ten times.” (hook line, scene 1)

## Specs (current render)

2989 frames ≈ 99.6 s · 1920×1080@30 · H.264 MP4 ≈ 9.0 MB · AAC narration
(Kokoro `bm_george` @0.95, 24 kHz WAV sources, peak-normalised).
Numbers shown on screen are measured alpha results (SQuAD 3.6e-6 exact
recovery; SmolLM2 fidelity agreement 0.81 / ppl −0.3%).
