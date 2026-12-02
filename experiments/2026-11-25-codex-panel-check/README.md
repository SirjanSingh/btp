# 2026-11-25-codex-panel-check: is the Jaipur panel area a lower bound, and by how much?

| | |
|---|---|
| **Status** | done, labels PENDING Sirjan's visual confirmation (`sheets/`) |
| **Question** | The solar model (BDAPPV + negatives, `2026-11-20-solar-with-negatives`) finds 0.467 km2 / 93 MWp of panels on Jaipur roofs. There are no Jaipur panel labels. How much does it miss? |
| **Reference labels** | Codex CLI 0.155.1 (`codex exec`, read-only, reasoning effort high), one call per crop, image upsampled 2x to 1024 px, asked for one polygon per PV array in pixel coordinates (`prompt2x.txt`, `schema.json`). Polygons halved back to 512 px (`halve.py`). NOT human ground truth. |
| **Crops** | 30 of the locally available hand-label crops (`selection.csv`): the 20 from the scale-2.6 detection gallery (model fired) + 10 random (seed 7). |
| **Model masks** | `pred/` = saved scale-2.6 panel masks from the DGX (`data/jaipur_panel_s2.6`), not re-run. |

A first try at native 512 px and default effort (`codex_v1_512/`) missed the obvious array in crop #5 and marked only an
edge strip, so the run used 2x images and high effort.

## Result (Codex as reference, `scores.json`; `python score.py --exclude a,b` after review)
| Group | Crops | Codex area | Model area | Pixel precision | Pixel recall | Pixel IoU | Codex arrays found by model | Model blobs touching a Codex array |
|---|---|---|---|---|---|---|---|---|
| detected | 20 | 9,280 m2 | 4,832 m2 | 0.79 | 0.41 | 0.37 | 67 / 98 | 79 / 96 |
| random | 10 | 423 m2 | 236 m2 | 0.78 | 0.43 | 0.39 | 4 / 8 | 3 / 5 |
| all | 30 | 9,703 m2 | 5,068 m2 | 0.79 | 0.41 | 0.37 | 71 / 106 | 82 / 101 |

Codex area / model area = **1.91** (detected 1.92, random 1.79).

## What the review showed (Claude's own look at the renders, before Sirjan's check)
Codex errs both ways:
- **Too much:** the boxes are loose rectangles around arrays, so they are larger than the panels.
  - #3: it outlined a whole white skylight roof.
  - Residential crops: some boxes sit on plain dark roofs.
- **Too little:** in #3 it missed the long panel rows on the left building, which the model found.

The model's misses are real, though. Small home systems and edges of arrays are frequently not detected (#2, #4, #5).

## Reading
- Model precision about 0.8 holds up: most model detections are real panels.
- If the Codex labels were right everywhere, existing PV would be about 1.9x the model's:

  | | Model (0.467 km2) | x1.91 |
  |---|---|---|
  | Area | 0.467 km2 | 0.89 km2 |
  | Capacity | 93 MWp | 179 MWp |
  | Energy | 0.145 TWh/yr | 0.28 TWh/yr |

- Because Codex over-outlines, 1.9x is an upper-side guess. Treat existing PV as **93 to about 180 MWp** (main scale 2.6), with
  the model figure as the lower bound.
- Effect on the remaining potential: subtracting about 0.09 GWp more lowers 2.14-2.39 GWp by about 4%. The headline barely moves.

Imagery: Google-sourced Jaipur tiles, sent to OpenAI through Codex at Sirjan's request. Nothing from `img*/`, `review/`,
`sheets/` goes into git (licence unresolved).

## v3 (the labels to use): quarters at 4x + Codex self-check pass
Changes from v2 (`codex_v2/`, `scores_v2.json`, `sheets_v2/`), made because v2's whole-crop boxes were loose:
- Each crop is split into 4 quarters of 256 px, each enlarged 4x to 1024 px (0.067 m/px). A home system is then about 25 x 50 px.
- `v3/prompt_q.txt` asks for tight outlines of the panel surface only, one polygon per row block, scanning a 3 x 3 grid.
  It also lists more look-alikes to skip (solar water heaters, skylights).
- Pass 2 (`v3/prompt_fix.txt`) shows Codex its own polygons drawn on the quarter and asks it to delete, tighten and add.
- All 120 quarters finished both passes. (Crop #5 q2 was re-run once by a stray test; final numbers include that re-run.)
- `v3/merge.py` stitches them into `codex_v3/` (copied to `codex/` for `score.py`).
  Total cost: about 240 Codex calls, about 35 min.

| Group | Crops | Codex area | Model area | Pixel precision | Pixel recall | Pixel IoU | Codex arrays found | Model blobs confirmed | Area factor |
|---|---|---|---|---|---|---|---|---|---|
| detected | 20 | 7,721 m2 | 4,832 m2 | 0.79 | 0.50 | 0.44 | 112 / 175 | 89 / 96 | 1.60 |
| random | 10 | 665 m2 | 236 m2 | 0.86 | 0.31 | 0.29 | 7 / 21 | 5 / 5 | 2.82 |
| **all** | 30 | 8,330 m2 | 5,068 m2 | **0.79** | **0.48** | **0.43** | 119 / 196 | 94 / 101 | **1.64** |

Visual check of sheet 1 (by Claude):
- The outlines now follow row blocks.
- #3 now also marks the left building's rows, which v2 missed.
- Still doubtful:
  - #3: the whole white translucent roof is marked (only its top part looks like PV), and two small boxes sit by the pool.
  - #5: a small box on the yellow roof.

Existing PV scaled by the all-crop factor 1.64:

| | Model | x1.64 |
|---|---|---|
| Area | 0.467 km2 | 0.77 km2 |
| Capacity | 93 MWp | 154 MWp |
| Energy | 0.145 TWh/yr | 0.24 TWh/yr |

The random-crop factor (2.8) rests on 665 m2 of panels in 10 crops, too few to use on its own.
