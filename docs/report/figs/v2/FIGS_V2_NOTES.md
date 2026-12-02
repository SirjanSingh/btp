# Figures v2: notes

Regenerate: `python docs/report/figs/v2/make_figs_v2.py` (inputs are read-only copies of DGX files under the scratchpad; paths in the script docstring,
override with env `BTP_SP`). Numbers computed are in `results_v2.json`. Nothing was written to the DGX.

Inputs: `crossearth_selftrain_r1_probs.npz` (key `ce_selftrain_r1+tta`), hand masks and `index.csv` (all from `~/btp/diagnostics/hand_labels`, `~/btp/data/hand_r12b2`),
teacher probabilities `~/crossearth_work/out/crossearth_whu_{a2s,s2a}_c0_probs.npz` (key `...+tta`), local crops in `labelling/r12_batch2/`.

## Teacher choice (figures 1 and 2)
Teacher = mean of A2S and S2A, 8-way TTA, class-0 ("Building") files. Checks: A2S c0+TTA at 0.50 gives pooled test IoU 0.677 (matches the repo);
the file without `c0` gives 0.09 (wrong class), so it was not used. The brief said the brief's S2A file `crossearth_whu_s2a_probs.npz` exists; it does not on the DGX,
only `crossearth_whu_s2a_c0_probs.npz`. The self-trained prediction recomputes to pooled test IoU 0.7174 (calib 0.680), matching 0.717 / 0.680.

## 1. chain_tile.png
Crop `map67_1-1_008192_002560.png` (test half), self-trained IoU 0.835 on this crop. Teacher shares on this crop: roof 22.9%, ignored 4.5%.
The pseudo-label panel applies the 0.50 / 0.30 cut-offs to the teacher output on this hand crop. In the real run they were applied to the unlabelled training tiles, so it is an illustration of the rule.

## 2. teacher_hist.png
Teacher range on the 152 crops: min 0.2689, max 0.7324 (matches 0.27 to 0.73). Pixel shares, all 152 crops: background 63.9%, ignored 14.9%, roof 21.2%.
Test half only: 62.5% / 15.6% / 21.9%. The repo reports 23% roof and 16% ignored on the training tiles: close (roof 2 points lower here, ignored 1 point lower), different data.

## 3. shift_overlay.png
Direction: `scripts/estimate_offset.py` uses `np.roll(o, dy, axis 0)` with dy = +7 (south) and dx = -3 (west) on the Open Buildings mask. The figure uses the same, with zero fill.
Crop `map67_3-4_005632_010240.png` (calib half): IoU 0.557 as published, 0.636 shifted 7 S / 3 W, 0.474 for the opposite sign (7 N / 3 E). South-west raises IoU; north-east lowers it.
Pooled over all 152 crops: 0.5036 unshifted, 0.5297 shifted, 0.4504 opposite. The crop is the largest gain among crops with at least 22% footprint and 15% hand-label coverage, so it is a favourable example; the pooled gain is +0.026.

## 4. ground_scale.png
Correction to the brief: 26.6 / 7.5 = 3.55 times fewer pixels per side, and 12.58 times fewer per area. Both crops cover the same 136.2 m (512 px at 26.6 cm = 1816 px at 7.5 cm).
AIRS crop: `christchurch_77.tif`, window x 908, y 454, 1816 px, an industrial area with large roofs, streamed from the DGX without saving there (the densest window by label share, 20.8%).
Jaipur crop: `map67_3-2_002560_000000.png` (dense). The AIRS window is not a typical residential area, so it exaggerates the roof-size contrast a little.

## 5. sota_bars.png
Values from `docs/report/sota_standouts.md`: Inria 0.831 (UANet) and 0.837 (UAGLNet), WHU about 0.92, Grounded-SAM about 0.71, rural India 0.61 mIoU with a dagger (unverified in the repo), ours 0.717. All cross-dataset rows hatched; note on the figure.

## 6. failed_bars.png
152 table values: AIRS source 0.154, arms A to M range 0.039 to 0.130 (rounded 0.04 to 0.13), our run of DUDA 0.274, best arm R 0.317. Dashed line at 0.717 (test half, different protocol).

## 7. edge_zoom.png
Crop `map67_1-3_002560_010240.png` (test half), 160 x 160 px window at the top-left corner. IoU on the full crop 0.881; ignoring the 3 px band around hand edges: 0.957. In this crop 71% of wrong pixels lie in the band
(the repo's 93% is for the pooled test half, ResNet-34 model). The crop was chosen for high IoU and edge-dominated error, so it is a favourable example. The repo's pooled numbers are 0.706 and 0.776 (3 px band, ResNet-34 shifted-OB model).

## Skipped
Nothing skipped.
