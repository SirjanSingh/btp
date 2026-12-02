# Figure notes

Regenerate: `python docs/report/figs/make_figs.py` (matplotlib 3.10.8, Segoe UI). 12x6 in (qualitative 9x12), 200 dpi, cream background.

## progression.png
Source: `docs/report/sota_standouts.md` sections 1, 2a, 2b.
- AIRS source model 0.154 and best annotation-free arm (R) 0.317: all 152 crops, fixed 0.5 (2b table; from `diagnostics/hand_labels/models_r12b2_152.md`). Hatched.
- Test half (76 crops), calib-chosen threshold: Open Buildings 0.499 (2a); CrossEarth zero-shot 0.677, CI 0.650-0.704 (2a); ResNet34 on shifted OB labels 0.706 (section 1; this is the TTA figure, single pass is 0.697/0.693/0.693 across seeds); self-trained CrossEarth 0.717, CI 0.689-0.745, +8-way TTA, single run (section 1).
- Differences from the brief: none. No CI is given in the repo for 0.706 or 0.499, so no error bars there.
- Not independently re-opened: the underlying experiment READMEs for these rows (I used the data sheet, which cites them). Note the data sheet's section 1 also lists OB at 0.504 (different subset, 136 crops); 0.499 is the test-half value.

## energy_sensitivity.png
Source: `experiments/2026-11-19-hand-label-model-scoring/README.md` (energy rerun section) and `docs/report/experiments_digest.md` (g).
- 0.60: 5.29-5.98 GWp, 8.2-9.3 TWh/yr. 0.50: 4.41-4.98 GWp, 6.8-7.7 TWh. 0.33: 2.91-3.29 GWp, 4.5-5.1 TWh. All match the brief.
- **0.30 differs from the brief.** The repo has no 0.30 row. The brief's "about 2.9 to 3.3" is the 0.33 row; `sota_standouts.md` section 11 loosely says "0.30 ... 2.9-3.3 GWp". Capacity and energy are linear in k_usable (P = A x k x 0.20), so I scaled the 0.60 row by 0.30/0.60: **2.65-2.99 GWp, 4.1-4.7 TWh/yr**. This is computed, not read from the repo. If you prefer the repo sentence, say 2.9-3.3 is really the 0.33 case.
- Bar ends: left = calib-half area bias, right = test-half. Bhopal 0.30 is "verified" per experiments_digest (g).

## edge_band.png
Source: `experiments/2026-11-20-toward-higher-iou/README.md`: 0.706 / 0.736 / 0.759 / 0.776 for 0/1/2/3 px; "93%" of wrong pixels on edges and partly covered roofs. Matches the brief. The repo wording is "edges and partly covered roofs", the slide annotation uses the brief's shorter "roof boundaries". The band is around hand-drawn roof edges. "About 80 cm" for 3 px follows from 26.6 cm/px (sota_standouts section 5 also says 80 cm).

## qualitative.png (prediction column added 2026-11-24; original note below is superseded)
- Columns built: image | hand label | Open Buildings footprint, with per-crop IoU of OB against the hand label (computed here from the local masks, hand-label vs `openbuildings_reference` PNGs).
- **Missing: our prediction column.** No prediction masks, .npy, or checkpoints exist in the local checkout (searched for png/npy/npz/pth/pt/ckpt); `diagnostics/hand_labels/*.json` hold only aggregate scores, no per-crop model IoUs. Predictions live on the DGX box. Nothing was fabricated. To finish: export the self-trained CrossEarth masks for these four crops, drop them in as a fourth column in `qualitative()` and add the model IoU.
- Crops (all `labelling/r12_batch2/`): Dense `khushi/map67_3-2_002560_000000.png` (OB IoU 0.34); Large flat roofs `priyal/map67_3-3_001024_009728.png` (0.47; the hand label there is one big merged polygon, so it reads as a large block more than a single flat roof); Clutter and vegetation `khushi/map67_2-3_012288_003584.png` (0.25); Easy `priyal/map67_1-1_008192_002560.png` (0.76).
- The brief suggested a water-tank crop. I did not verify any crop is dominated by water tanks, so the clutter row is labelled "Clutter and vegetation" (trees, open ground).
- Whether these crops are in the calib or test half was not checked.
- IoU shown is for Open Buildings, not for our model.


## Update 2026-11-24: prediction column added to qualitative.png
- Fourth column = self-trained CrossEarth, + 8-way TTA, threshold 0.50, from the DGX file
  `~/btp/diagnostics/hand_labels/crossearth_selftrain_r1_probs.npz` (key `ce_selftrain_r1+tta`, row order = `data/hand_r12b2/index.csv`).
- Row order verified by recomputing pooled IoU against `data/hand_r12b2/masks`: test 0.7174, calib 0.680 (plain: test 0.7121), matching the repo's 0.717 / 0.680 / 0.711.
- The four thresholded masks are saved in `docs/report/figs/pred/`; `make_figs.py` reads them (the 38 MB npz is not in the repo).
- Per-crop IoU, Open Buildings vs ours: Dense 0.34 vs 0.48 (calib half); Large flat roofs 0.47 vs 0.70 (test); Clutter and vegetation 0.25 vs 0.32 (calib); Easy 0.76 vs 0.84 (test). Crops were picked for variety before the predictions were drawn, not for score.
- Slide 16 in Canva (`DAHb1dJgXQY`) now uses this figure.

## qualitative_v2.png (2026-11-25, replaces qualitative.png on the slide)
- Why: two v1 crops were marked "remove" in Sirjan's label review: Dense `map67_3-2_002560_000000` (IoU 0.48) and
  Clutter `map67_2-3_012288_003584` (0.32). Old figure kept as `../versions/qualitative_BEFORE_2026-11-25.png`.
- Rule, not by score: for each density bin in `data/hand_r12b2/index.csv`, the test-half crop marked "keep" whose
  self-trained CrossEarth (+TTA, thr 0.50) IoU is closest to the median over that bin's keep crops.
- Columns: Image | Hand label | CrossEarth zero-shot (A2S, +TTA, 0.50) | Ours (self-trained, +TTA, 0.50). Open Buildings column dropped.
- IoU zero-shot / ours: Very dense 0.74 / 0.79; Dense 0.70 / 0.74; Moderate 0.64 / 0.74; Sparse 0.65 / 0.66.
- Masks exported from the DGX npz files; row order verified (pooled test IoU 0.7174 ours, 0.677 zero-shot).
- Bins come from index.csv (footprint density at sampling time); the "Sparse" crop still has a dense block in its lower half.
- Regenerate: `python docs/report/figs/make_figs.py --qual-v2`.

## Student-story figures (2026-11-25, final model = ResNet-34 student)
`python docs/report/figs/make_figs.py --student` writes:
- `results_student.png` (slide 18): 81 test crops of the 166 reviewed set; teacher 0.655 (0.689 TTA), footprint route 0.704 (0.714 TTA), student 0.706 +- 0.005 (0.708 TTA). Sources: `diagnostics/hand_labels/review_v2/{ce_a2s_best,students_tta_best}.json`.
- `energy_student.png` (slide 20): mean of 3 seeds, `experiments/2026-11-25-student-energy/results.json`; 0.50 central, 0.30 Bhopal.
- `teacher_student.png` (slide 12) and `qualitative_student.png` (slide 19): crops in `qual_st/` (made on the DGX by `qual_st/qual_student_dgx.py`). Rule: per density bin, test-half crops marked keep (only the old 152 have student probs, 66 crops), the one whose student IoU (seed 0, TTA8, thr 0.55) is closest to the bin median. Student vs zero-shot: 0.784/0.743, 0.715/0.719, 0.724/0.664, 0.666/0.335.
`python docs/report/figs/v2/make_figs_v2.py --charts` redraws `sota_bars.png` and `failed_bars.png` with OURS = 0.706.

## Fix-list round (2026-11-25, presentation day)
- `motivation_jaipur.png` (slide 3): replaces the watermarked stock smart-grid picture; very dense test crop + student roofs.
- `v2/teacher_hist_soft.png` (slide 13): A2S teacher (8-way TTA) on the 152 hand crops, no cut-off bands; counts in `v2/teacher_a2s_hist.json` (computed on the DGX from `data/cache_ce/crossearth_whu_a2s_c0_probs.npz`).
- `v2/sota_bars.png`: rural India 0.61 now verified (Rangdal et al., ISPRS Annals X-5-W2-2025, mIoU 61.15%), dagger removed.
- Teacher maps for the student (`data/jaipur_teacher_a2s`) used 8-way TTA: recomputing 4 tiles with `--tta 8` reproduces them exactly (max diff 0); `--tta 4` differs by ~1-1.5 grey levels.
