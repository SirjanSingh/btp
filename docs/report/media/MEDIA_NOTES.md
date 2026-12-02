# Animated clips for the Round 2 deck

Rendered with **HyperFrames 0.9.91** (HTML + GSAP to MP4, GPU capture). No fallback was needed. All clips are
1920x1080, 30 fps, H.264, no audio, and end on a clean frame held for at least 2 s so they can sit on a slide.

| File | Length | Size | Slide |
|---|---|---|---|
| `method_flow.mp4` | 14.5 s | 0.9 MB | 9 (method overview) |
| `cutoff_sweep.mp4` | 14.0 s | 1.1 MB | 10 (calibrated pseudo-labels) |
| `pixels_to_energy.mp4` | 12.5 s | 1.5 MB | 11 (pixels to energy) |

## What each clip shows
- **method_flow**: AIRS model fails on Jaipur (0.154*) -> CrossEarth teacher (0.677 zero-shot, TTA; 8,920 unlabelled tiles) ->
  branch (a) calibrated hard labels, self-train adapters + head, 0.717; branch (b) soft maps, ResNet-34 student, 0.706 +- 0.005.
  Separate route: Open Buildings shifted 7 px S / 3 px W -> ResNet-34 U-Net 0.706 -> city run (168 km2) -> 5.3 to 6.0 GWp, 8.2 to 9.3 TWh/yr.
  Dashed "next step" link from the student to the city run. Footnote: all 152 crops at fixed 0.5 for the starred score, 76 test crops for the rest.
  Same content as the static slide 9 diagram in the spec.
- **cutoff_sweep**: a real teacher probability map (mean of WHU-A2S and WHU-S2A, class-0 files, 8-way TTA) on the test-half crop
  `map67_1-1_008192_002560.png` (the same crop as `figs/v2/chain_tile.png`). A marker sweeps down from 0.73 to 0.50 and pixels at or above it
  turn green; a second sweeps up from 0.27 to 0.30 and pixels at or below it turn pale blue; the rest becomes the grey ignored band.
  Live pixel shares on this tile at the end: roof 22.9%, ignored 4.5%, background 72.6% (one tile; the 152-crop shares are in
  `figs/v2/FIGS_V2_NOTES.md`: 21.2 / 14.9 / 63.9). The axis shows the squeezed 0.27 to 0.73 band.
  This illustrates the rule on a hand crop; the real pseudo-labels were produced on the 8,920 unlabelled tiles.
- **pixels_to_energy**: one 40 x 25 block (1,000 px) of hand-labelled roof on `map67_3-3_001024_009728.png`, then
  1,000 px -> 70.8 m2 (x 0.266^2) -> 42.5 m2 usable (x 0.60) -> 8.5 kWp (x 0.20 x 1 kW/m2) -> 13.1 MWh/yr (x 1,630 kWh/kWp x 0.95).
  Arithmetic checked: 70.756, 42.454, 8.491 kWp, 13,148 kWh = 13.1 MWh/yr. PVOUT 1,630 is inside the Global Solar Atlas range on slide 11 (1,627 to 1,641).

## Source and re-render
Sources are in `src/<clip>/index.html` (cutoff_sweep embeds its probability map as a base64 PNG, built from `src/cutoff_sweep/_build/template.html`;
the template sits in `_build/` because two root HTML files trip the HyperFrames lint). To re-render, from a source folder:
`npx hyperframes@0.9.91 render -o <out>.mp4 -f 30` (GSAP loads from jsdelivr, so it needs a network connection). Caches were kept on D:.

## Caveats
- `hyperframes check` on method_flow reported contrast errors that were fixed (grey and orange text darkened). The footnote now appears at 8 s so it is on screen about 6 s.
- HyperFrames lint still warns about missing element ids and nested structure (Studio editing only); it does not affect the render.
- Frames were checked as contact sheets (6 frames per clip). Not checked inside Canva: how the video scales when placed on a slide.
- Roof share on the cutoff clip is for one tile, so it will not match the 23% / 16% in the repo (those are over the training tiles).
