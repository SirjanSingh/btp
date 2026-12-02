# 2026-11-25-hand-review-subsets: hand-label quality subsets (re-scoring only, no training)

| | |
|---|---|
| **Date** | 2026-11-25 |
| **Code** | `scripts/rescore_hand_subsets.py` (reads saved `*_probs.npz`, hand masks, review JSON) |
| **Input** | `handreview_sirjan_2026-11-24.json` (handreview/1: keep / maybe / remove per crop, 187 crops, all 152 scored crops covered) |
| **Output** | `subsets_output.txt` (full table); JSON on the DGX `diagnostics/hand_labels/subsets.json` |

Subsets: ALL152; BEST = keep only (136: 70 calib / 66 test); USABLE = keep + maybe (146: 73 / 73).
The 6 "remove" crops are dropped from both. Protocol unchanged: threshold from calib half, pooled IoU on test
half, crop bootstrap 95% CI. Dropped crops on their own score IoU 0.44 (remove) and 0.62-0.67 (maybe).

| Model | ALL152 | BEST | USABLE |
|---|---|---|---|
| CE self-trained + TTA8 | 0.717 | 0.733 | 0.724 |
| CE self-trained, plain | 0.711 | 0.727 | 0.718 |
| ResNet student on CE soft maps + TTA8 (seed0) | 0.708 | 0.721 | 0.713 |
| r34_c0_shift (OB labels) + TTA8 | 0.706 | 0.719 | 0.713 |

Cleaning lifts every model by +0.012 to +0.016 (BEST) or +0.007 to +0.009 (USABLE). The model ranking and the
gaps between models do not change; all CIs are about +-0.027 wide. Predicted/hand area ratio (calib half) falls
from about 1.22 to 1.15 (BEST), 1.17 (USABLE); test half stays 1.03-1.07. That changes the energy calibration.

Caveats: the ALL152 numbers stay the headline. Picking crops by label quality could be biased if the review was
done while looking at model output (unknown). Test half shrinks to 66 / 73 crops. Single run per model.

## Update: all 187 reviewed crops (152 old + 35 new)
`scripts/rescore_hand_187.py`, output `subsets_187_output.txt`. The 35 extra crops had masks (from the folder that
holds Khushi's crops) but were never in `index.csv`; 8 of them have empty masks. Predictions for them were run fresh
(inference only): CrossEarth self-trained + TTA8 and r34_c0_shift (Open Buildings) plain / + TTA8. Review totals:
166 keep, 14 maybe, 7 remove. Each new crop takes the calib/test half of its tile (all 16 tiles were already split).

| Model | ALL 187 (incl. remove) | BEST, keep (166) | USABLE, keep+maybe (180) |
|---|---|---|---|
| CE self-trained + TTA8 | 0.715 | **0.726** | 0.720 |
| r34_c0_shift (OB) + TTA8 | 0.704 | 0.714 | 0.710 |
| r34_c0_shift (OB) plain | 0.695 | 0.704 | 0.700 |

Test halves are 95 / 81 / 92 crops; 95% CIs about +-0.025. CE minus r34+TTA is 0.011 / 0.012 / 0.010: the same small
gap everywhere, inside the CI. On the 34 non-removed new crops alone CE gets 0.702 vs 0.678 (r34+TTA) and 0.668 (plain).
Calib-half area ratio (predicted / hand): 1.25 (ALL) -> 1.17 (BEST) / 1.19 (USABLE); test half 1.07-1.09.
The 2 empty-mask "remove" crops cause almost all the false positives on empty crops (344 m2 per empty crop in ALL vs
0-4 m2 after cleaning): the models predict nothing on genuinely empty ground.

## Energy with the self-trained CrossEarth roof map (city pass, 9,072 crops)
Roof maps: `scripts/crossearth_teacher_maps.py`, merged_r1 checkpoint, TTA8, thr 0.50: 52.91 km2 raw (r34 shift: 53.31).
Panels: `scripts/panel_masks_jaipur.py` (ResNet34 solar model with negatives) intersected with those roofs:
0.468 km2 (scale 2.6, ~94 MWp) and 0.294 km2 (scale 3.4, ~59 MWp); lower bound, no Jaipur panel labels.
`recompute_energy_ce.py`: roof / bias (calib..test), capacity = usable roof / 10 or 12 m2 per kWp, panels subtracted,
PVOUT 1630 x 0.95. Central case (k 0.60, 10 m2/kWp): 2.6-2.9 GWp, 4.0-4.5 TWh/yr with the cleaned bias (2.5-2.9 / 3.9-4.5
with the old 152-crop bias). Range over k 0.30-0.60 and 10-12 m2/kWp: about 1.0-2.9 GWp, 1.5-4.5 TWh/yr.
