# WeightSmithy promo video (Remotion)

A ~90-second, 1920×1080, 30 fps promotional video for WeightSmithy,
built entirely in code with [Remotion](https://www.remotion.dev):
animated diagrams, a simulated terminal, and burned-in captions over
a British male neural TTS narration (`en-GB-RyanNeural`, +12% rate).

## Regenerate

```sh
# prerequisites: Node 22+, ffmpeg on PATH (or Remotion's bundled compositor)
pip install edge-tts mutagen        # only needed to regenerate narration
npm install
npm run voiceover                   # optional: re-synthesize TTS + timings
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

2736 frames ≈ 91.2 s · 1920×1080@30 · H.264 MP4 ≈ 8.5 MB · AAC narration.
Numbers shown on screen are measured alpha results (SQuAD 3.6e-6 exact
recovery; SmolLM2 fidelity agreement 0.81 / ppl −0.3%).
