# Numbers review: BTP Round 2 deck (2026-11-25)

Scope: every numeric claim on the slides (PDF `docs/report/versions/BTP_Round2_deck_BEFORE_review_2026-11-25_0105.pdf`,
pages 1-26 main, 27-39 backup, charts included) and in the Canva speaker notes (design `DAHb1dJgXQY`, read 2026-11-25).
Page numbers in the PDF and in Canva line up one to one. The Canva text already carries the new energy headline
(2.2-2.4 GWp, 3.4-3.7 TWh/yr), so the PDF and Canva agree on the energy slide; the IoU slides are still on the old 152-crop set.

Read-only review. Nothing in Canva or the repo was changed except this file.

## Crop sets and protocols (used in the "set" column)

| Tag | What it is | calib / test | Source |
|---|---|---|---|
| **152** | original eval set, threshold from calib, IoU on test half | 76 / 76 | `experiments/2026-11-22-crossearth-hand-scoring/README.md` |
| **152-all@0.5** | all 152 crops, fixed 0.5 threshold (old baselines) | n/a | `diagnostics/hand_labels/review_v2/models_old152.md` |
| **166** | "best" crops after Sirjan's review (keep), thr from calib | 85 / 81 | `diagnostics/hand_labels/review_v2/{ce_a2s_best,ce_r1_best,students_tta_best}.json`, `experiments/2026-11-25-hand-review-subsets/subsets_187_output.txt` |
| **187** | all reviewed crops incl. remove | 92 / 95 | `subsets_187_output.txt` |

Same model on the two main sets (test IoU, threshold from calib):

| Model | 152 (76 test) | 166 (81 test) | 187 (95 test) |
|---|---|---|---|
| CrossEarth A2S zero-shot, plain / + TTA | 0.647 / 0.677 | 0.655 / 0.689 | n/a |
| Student (CrossEarth A2S maps), 3 seeds, plain | 0.696 ± 0.005 | **0.706 ± 0.005** (0.708 / 0.710 / 0.701) | n/a |
| Same student + TTA | **0.706 ± 0.005** | 0.708 ± 0.005 (0.714 / 0.704 / 0.706) | n/a |
| ResNet-34 on shifted OB, plain / + TTA | 0.697 / 0.706 | 0.704 / 0.714 | 0.695 / 0.704 |
| Self-trained CrossEarth, plain / + TTA | 0.711 / 0.717 | 0.719 / 0.726 | n/a / 0.715 |
| Open Buildings masks | 0.499 (test half), 0.504 (all@0.5) | 0.514 (all@0.5) | n/a |
| AIRS source / arm R / DUDA (all@0.5) | 0.154 / 0.317 / 0.274 | 0.155 / 0.328 / 0.278 | n/a |
| 95% CI half-width | about ±0.028 | about ±0.025 | about ±0.025 |

Note the trap: "0.706 ± 0.005" is the student **with TTA on 152** and the student **plain on 166**. Same digits, different protocol.

## Energy arithmetic check (all pass)

- Roof 52.908 km² raw (self-trained CE + TTA, thr 0.50) / area bias 1.17 (calib, 166) to 1.07 (test, 166) = 45.22 to 49.45 km².
- k 0.50, 10 m²/kWp, panels subtracted: **2.17-2.38 GWp, 3.36-3.68 TWh/yr** (`experiments/2026-11-25-hand-review-subsets/energy_ce_recomputed.json`, bias_set "BEST (keep, 166)").
- k 0.60: 2.62-2.87 GWp, 4.06-4.45 TWh (rounds to 4.1-4.4). k 0.33: 1.40-1.54 GWp, 2.17-2.38 TWh. k 0.30: 1.26-1.39 GWp, 1.96-2.15 TWh.
- TWh / GWp = 3.356 / 2.167 = 3.684 / 2.379 = **1,548.5 kWh/kWp = 1,630 x 0.95**. Every row of `energy_range_2026-11-25.png` and of slide 20 matches.
- Worked example: 1,000 px x 0.266² = 70.76 m² roof; x 0.50 = 35.4 m² usable; / 10 = 3.54 kWp; x 1,548.5 = 5,478 kWh = **5.5 MWh/yr**. Correct.
- Density: 2.17-2.38 GWp / 168.3 km² = 12.9-14.1 MW/km² (handoff "about 13-14" is right); k 0.60 gives 15.6-17.1.
- Existing PV: 0.468 km² (scale 2.6) and 0.294 km² (scale 3.4) panel-on-roof x 200 Wp/m² = 93.5 and 58.7 MWp, so 59-94 MWp (`existing_pv_ce_s2.6.json`, `existing_pv_ce_s3.4.json`).

## Claim-by-claim table

Status: OK / stale / inconsistent / unsupported. "S" = on slide, "N" = speaker notes.

| Page | Claim | Status | Correct value + source | Fix |
|---|---|---|---|---|
| 3 S | PM Surya Ghar, 2024 † | unsupported (in repo) | Not in the repo; came from Priyal's draft (`ppt_round2_spec.md`, Unverified A1). Not web-checked here. | Verify name and year online before the talk, or drop the bracket. |
| 4 S | Roof model IoU 0.8664 (full AIRS test) | OK | `README.md` l.245, `rooftop/README.md` l.240 (13,096 crops, thr 0.30) | none |
| 4 S / N | Panel IoU 0.8484 on slide, "0.848" in notes | inconsistent (rounding only) | 0.8484 at thr 0.45-0.55, 2,095 BDAPPV crops (`solar_panel/README.md` l.276-278); README table rounds to 0.848 | Use 0.848 in both, or 0.8484 in both. Add "no negative crops in that test" if asked. The Jaipur existing-PV model is a different, retrained one (val IoU 0.823 with negatives, `experiments/2026-11-20-solar-with-negatives/README.md`). |
| 5 S | 7.5 vs 26.6 cm/px (3.55x); 21,084 vs 913 px (23x); 7.7% vs 28.2%; 78% touching | OK | `experiments/2026-09-09-d2-d3-source-stats`, `2026-09-09-d1-target-prior`, `2026-09-10-d4-adjacency` (78.0%), `HANDOFF.md` | none |
| 5 S / N | AIRS model on Jaipur 0.154 IoU; predicts 5.7% roof vs 28% | OK (152-all@0.5) | `models_old152.md`; 0.155 on 166-all@0.5 | Keep, but add "(all 152 crops, fixed 0.5)" if the rest of the deck moves to 166. |
| 6 S / N | "Test honestly on 152 hand-labelled Jaipur crops" | inconsistent with p8 ("187 reviewed") and with the 166 numbers in p22 notes | 152 old set; 187 reviewed; 166 best | Decide the headline set (see decisions). If 166: "Test on 166 reviewed hand-labelled crops (187 drawn)". |
| 7 S | Inria 0.83 / 0.831 / 0.837, WHU about 0.92, Grounded-SAM about 0.71 | OK (WHU weakly sourced) | `docs/report/sota_standouts.md` s.3, 13; WHU 0.92 has no source link (spec Unverified C10) | Find the DeepSwinLite paper or soften to "about 0.9". |
| 7 S | "Ours: Jaipur test half 0.717" bar | stale if headline moves to 166 | 0.717 (152) / 0.726 (166) | Match whatever set slide 17 uses. |
| 7 S | Rural India 0.61 † mIoU; Align-and-Segment 0.54 to 0.62 † | unsupported | Daggered in spec (Unverified A2, A3). The rural-India study is not in the references slide. | Keep the dagger; add the paper to references or drop the bar. |
| 8 S | 857 train + 94 val images | OK | `rooftop/README.md` l.114-116 (857 / 94 / 96) | none |
| 8 S | 16 tiles, about 175 km², 26.6 cm/px; 523,283 footprints | OK | `HANDOFF.md`, `experiments/2026-09-09-d1-target-prior` | none |
| 8 S | "187 hand-labelled crops, reviewed" next to "Split by tile: 76 calib / 76 test" | **inconsistent** | 187 split 92 / 95; 166 split 85 / 81; 76 / 76 is the 152 set (`subsets_187_output.txt`) | Either "187 drawn, 166 kept after review; split by tile 85 calib / 81 test" or revert to "152, 76 / 76". |
| 8 N | "We hand-drew roofs on 152 crops" | inconsistent with slide (187) | same as above | Rewrite to match the chosen set. |
| 9 S | AIRS 0.154* | OK (152-all@0.5) | see p5 | none |
| 9 S | CrossEarth teacher 0.677 zero-shot (TTA) | OK on 152; stale if 166 | 0.689 on 166 (`ce_a2s_best.json`, ce_a2s_best+tta) | Update with the set decision. |
| 9 S / N | 8,920 unlabelled tiles (slide) vs "about 8,900" (notes) | inconsistent (minor) | 8,920 = 9,072 city crops minus 152 hand crops (`2026-11-22-crossearth-hand-scoring/README.md`) | Say 8,920 in notes too. Note: the 35 new crops were NOT excluded from that pool (`review_v2/README.md`, leakage caveat). |
| 9 S | Self-trained CrossEarth IoU 0.717 | OK on 152; stale if 166 | 0.726 on 166 (`ce_r1_best.json`), 0.715 on 187 | Update with the set decision. |
| 9 S | "Student, 3 seeds, IoU 0.706 ± 0.005" | OK number, wrong label | Decided label "Student (CrossEarth A2S maps), 3 seeds". On 152 it is the TTA number; on 166 it is the plain number | Relabel; state which protocol (see decisions). |
| 9 S | ResNet-34 U-Net (shifted OB) IoU 0.706 | OK on 152; stale if 166 | 0.714 (+TTA) on 166 | Update with the set decision. |
| 9 S | "label-free route" dashed arrow from the student to the city run | inconsistent with the decided fact | City run uses self-trained CrossEarth + TTA (handoff row "City-run arrow") | Solid arrow from self-trained CrossEarth. |
| 9 S / N | City run 168 km², 2.2-2.4 GWp, 3.4-3.7 TWh/yr | OK | `energy_ce_recomputed.json` (BEST 166 bias); 168.3 km² from `experiments/2026-09-11-d16-capacity/README.md` | none |
| 9 S | Footnote "Other scores: 76 test crops" | stale if 166 | 81 test crops on 166 | Update with the set decision. |
| 11 S / N | Example crop IoU 0.84; "test-half score is 0.717" | OK (crop 0.835, test half; `docs/report/figs/v2/results_v2.json` chain_tile) / 152 | 0.726 if 166 | Update the notes number with the set decision. |
| 11-12 S | Cut-offs 0.50 / 0.30, 82% / 98.6% precise, 6,000 iterations, about 65 min on one V100 | OK | crossearth README, "Self-training CrossEarth itself" | none |
| 12 S | CrossEarth outputs 0.27 to 0.73 | OK | crossearth README; measured 0.2689-0.7324 (`FIGS_V2_NOTES.md` s.2) | none |
| 12 S (chart) | background 64%, ignored 15%, roof 21% | OK but different data from README | Chart is pixel shares on the 152 hand crops; README's 23% roof / 16% ignored is on the training tiles (`FIGS_V2_NOTES.md` s.2) | Add "(shares on the 152 hand crops)" under the chart, or quote 23 / 16 if asked about training. |
| 12 N | "a standard cut-off like 0.25 or 0.75 marks almost everything as uncertain" | partly unsupported | Repo test was 0.25 / 0.55, which ignored 81% of pixels; 0.75 is above the max output 0.73 | Say "our first try, 0.25 and 0.55, ignored 81% of pixels". |
| 13 S | P = A x k_usable / 10 m² per kWp; k_usable 0.50, range 0.30-0.60 | OK | `recompute_energy_ce.py`; decided central case | none |
| 13 S | "MNRE: 10 to 12 m² of shadow-free roof per kWp" | **unsupported attribution** | Repo: MNRE consumer FAQ / Phase II guideline = about 10 m²/kWp; the 10-12 range is a 2022 PIB note; both read from search snippets, not the PDFs (`experiments/2026-11-24-energy-density-fix/README.md`) | "MNRE: about 10 m² per kWp (PIB: 10 to 12)". Add MNRE and PIB to the references slide (none there now). |
| 13 S / N | PVOUT 1,627-1,641 kWh/kWp/yr (slide) vs "about 1,630" (notes) | OK, but say which is used | GSA Solargis v2.2.68 at 5 points (`2026-11-19-hand-label-model-scoring/README.md` l.124-126); 1,630 used in every calculation | Slide: "1,627 to 1,641 (we use 1,630)". |
| 13 S / N | Not PVOUT x PR: 22.5% too low (slide) vs "about 22%" (notes) | OK (rounding) | 22.5% (`experiments/2026-09-11-d15-pvout-lookup/README.md` l.31) | Say 22.5% in notes for consistency. |
| 13 S | Energy x PVOUT x 0.95; 1,548 kWh/kWp | OK | 1,630 x 0.95 = 1,548.5 | none |
| 13 N | "assuming panels cover every m² would overstate capacity about twice" | OK | 5 vs 10 m²/kWp (energy-density-fix README) | none |
| 14 S / N | 152 hand-drawn crops from all 16 tiles | inconsistent with p8 / p22 | see p8 | Match the set decision. |
| 14 S | 3 annotators | OK | 152: Khushi 95, Priyal 50, Sirjan 7; 187: Khushi 130, Priyal 50, Sirjan 7 (`review_v2/README.md`) | none |
| 14 S / N | Split by tile 76 / 76 | OK on 152; stale if 166 | 85 / 81 on 166 | Match the set decision. |
| 14 S / N | 95% CI about ±0.03 | stale if 166 | ±0.028 on 152 (0.717: 0.689-0.745); ±0.025 on 166 (0.726: 0.699-0.750) | "about ±0.025" with 166, keep "±0.03" only with 152. |
| 14 S | Test-tile grid; notes test tiles 1-1, 2-2, 4-3, 1-3, 2-4, 3-1, 3-3, 4-1 | OK | `review_v2/README.md`; the schematic matches if tiles are named row-col | Confirm row-col naming against the tile map (notes already say so). |
| 15 S | 0.154, arms 0.04 to 0.13, DUDA 0.274, arm R 0.317; "below 0.32" | OK (152-all@0.5) | `models_old152.md`; spec traceability slide 13 (0.039-0.130) | none |
| 15 S | AIRS predicts 5.7% roof vs 28% (notes say "about 6%") | OK | `2026-09-08-d6-seed-probe` 5.69% | none |
| 15 S (chart) | dashed "ours, test half: 0.717 (different protocol)" | stale if 166 | 0.726 | Match the set decision. |
| 15 S | "Footprint training (0.706)" | OK on 152; stale if 166 | 0.714 (+TTA) on 166 | Match the set decision. |
| 16 S | "TTA (8 flips and rotations) lifts every model"; "Helped: TTA +0.010" | OK on 152 (+0.010 on the OB ResNet, `2026-11-20-toward-higher-iou/README.md` l.35); **false on 166** | On 166, student seed 1 drops 0.710 to 0.704 with TTA; gains are +0.007 (CE self-trained), +0.010 (OB ResNet), +0.034 (teacher) (`review_v2/README.md`) | "TTA helps most models: +0.007 to +0.010 (teacher +0.03)". |
| 16 S | Route B 0.706 ± 0.005; Route C 0.717 (one run) | label / set (see p9) | see p9 | Same fix as p9. |
| 16 S (figure) | Shift example 0.56 to 0.64, calib crop; notes "shift adds about 0.04 on every seed" | OK | crop 0.557 / 0.636 (`results_v2.json`); +0.038 / 0.035 / 0.034 (hand README). Favourable crop: pooled OB gain is +0.026 (`FIGS_V2_NOTES.md` s.3) | none |
| 16 S | Worse: DINOv3; SAM-refined teacher 12 of 12 | OK | DINOv3 -0.011 (inside noise, spec slide 14); SAM 0.599-0.687 vs 0.701 (crossearth README) | Optional: "DINOv3: no gain (-0.01)". |
| 17 S (chart) | Mixed crop sets on one chart: hatched 152-all@0.5 bars + 76-test bars; OB masks 0.499 | **inconsistent / being removed** | Decided: drop 0.499; move bars to 166: CE zero-shot 0.689 (TTA) / student 0.706 ± 0.005 / OB ResNet + TTA 0.714 / self-trained CE + TTA 0.726 | Rebuild chart on 166; if hatched baselines stay, use the 166-all@0.5 values (0.155, 0.328) or label them "152 crops". Resolve the TTA mix (decision 2). |
| 17 S | "+0.040 over CrossEarth zero-shot (0.677 to 0.717)" | stale if 166 | 166: 0.689 to 0.726 = +0.037 (TTA vs TTA); plain +0.064 on both sets | "+0.037 (0.689 to 0.726)". |
| 17 S | "Student (0.706 ± 0.005) beats its own teacher (0.677)" | stale if 166 | 166: 0.706 (plain) or 0.708 (TTA) vs teacher 0.689 (TTA) | Update teacher value; claim still holds. |
| 17 S | "About equal to the 0.706 models: one run, CI about ±0.03" | stale if 166 | 166: 0.726 vs 0.714 vs 0.706, CI ±0.025; gap ~0.01, same on every subset (`subsets_187_output.txt`) | "About 0.01 above the next model, inside the ±0.025 CI; one run". |
| 17 S | "about 86% of Inria supervised (0.831)" | OK on 152; stale if 166 | 0.717 / 0.831 = 86%; 0.726 / 0.831 = 87% | Match the set decision. |
| 17 N | "we are 0.22 above Google's own Open Buildings masks" | **stale** | 0.717 - 0.499 on 152; the bar is being removed. On 166, OB is 0.514 only at all@0.5 (not the same protocol) | Delete the sentence. |
| 17 N | "inside the confidence interval of about 0.03" | stale if 166 | ±0.025 | Match the set decision. |
| 18 S / N | Crop IoUs OB vs ours 0.34/0.48, 0.47/0.70, 0.25/0.32, 0.76/0.84; 2 calib, 2 test | OK | `docs/report/figs/FIGS_NOTES.md` (update 2026-11-24) | none |
| 19 S | "93% of wrong pixels are on roof edges" | slightly overstated | Repo: 93% "on edges and partly covered roofs", OB ResNet + TTA, 152 test half (`2026-11-20-toward-higher-iou/README.md` l.51) | "93% of wrong pixels are at roof edges or partly covered roofs". |
| 19 S (chart) | 0.706 to 0.736 / 0.759 / 0.776, y-axis "IoU of the 0.706 model" | OK on 152; ambiguous | OB ResNet + TTA on 76 test crops; not re-measured on 166. "0.706" now also names the student | Axis: "IoU, ResNet-34 on shifted OB, 76 test crops". |
| 19 S (figure) | Example crop 0.88 / 0.96 with band ignored | OK | 0.881 / 0.957 (`FIGS_V2_NOTES.md` s.7); favourable crop, 71% edge share on it | none |
| 19 S | "Annotators differ: area ratio 1.02 vs 1.24 to 1.37" | OK number, unclear wording | It is hand area / Open Buildings area per annotator batch, not inter-annotator overlap (`2026-11-19-hand-label-model-scoring/README.md` l.198-199) | "Annotators differ: hand / OB area ratio 1.02 vs 1.24 to 1.37". |
| 19 S | Footprints sit 1.6 to 2 m off the roofs | OK | 6-8 px north (hand README l.192) | none |
| 20 S | 2.2 to 2.4 GWp, 3.4 to 3.7 TWh/yr, 50% usable roof | OK | `energy_ce_recomputed.json`, BEST 166 bias | none |
| 20 S (chart) | k 0.60: 2.62-2.87 / 4.1-4.4; 0.50: 2.17-2.38 / 3.4-3.7; 0.33: 1.40-1.54 / 2.2-2.4; 0.30: 1.26-1.39 / 2.0-2.2 | OK | same JSON; matches `energy_range_2026-11-25.png` exactly | Optional: the 0.33 TWh label "2.2 to 2.4" reads like the GWp headline; consider dropping the 0.33 row. |
| 20 S | 168 km², 10 m² per kWp, existing PV 59 to 94 MWp lower bound | OK | see energy check above | none |
| 20 S | "segmentation is about 2%" | **stale** | 2.0% is the September seed-variance budget (`2026-09-11-d16-capacity/README.md`); the spec dropped it as understated. Today the calib vs test area bias alone spans 1.17 vs 1.07 (about 9%) | "segmentation area bias about ±5% (calib vs test)", or drop the number. |
| 20 S | At 0.30: 1.3-1.4; 0.50: 2.2-2.4; 0.60: 2.6-2.9 GWp | OK | same JSON | none |
| 20 S | "left edge = calib-half area bias, right edge = test-half" | OK, set unnamed | Biases 1.17 / 1.07 are from the 166 set | Add "(166 reviewed crops)". |
| 20 N | All numbers (2.2-2.4, 3.4-3.7, 1.3-2.9, 59-94 MWp, about 10 m²/kWp) | OK | as above | "India's MNRE guidance of about 10 m²" is the right attribution. |
| 21 S | 0.677 to 0.717; 0.706 ± 0.005 (3 seeds) | OK on 152; stale if 166 | 0.689 to 0.726; student label as decided | Match the set decision. |
| 21 N | "first city-scale check of Open Buildings in India, at 0.50 IoU" | **stale / contradicts the removed bar** | 0.504 (152-all@0.5) / 0.499 (152 test) / 0.514 (166-all@0.5); 152 or 166 crops is not "city-scale" | Drop it, or reword: "we also scored Open Buildings against our hand labels (about 0.5 IoU)" and keep it in backup only (decision 4). |
| 21 N | self-trained to 0.717; "both reach about 0.71" | OK on 152 | 0.726 on 166 | Match the set decision. |
| 22 S | 0.154*, 0.32*, 0.717, 0.706 route; "2.2 to 2.4 GWp at 50% usable roof" | OK on 152 / energy OK | 0.726 / 0.714 on 166 | Match the set decision. |
| 22 N | "on the 166 crops our label review rated best, the same model scores 0.726" | OK, but mixes sets with the slide's 0.717 | `ce_r1_best.json` | Fine as a side note if the deck stays on 152; redundant if it moves to 166. |
| 22 S | Footnote "*All 152 crops, fixed 0.5. Others: 76 test crops" | stale if 166 | 81 test crops | Match the set decision. |
| 23 S / N | "Second seed for 0.717" | stale if 166 | 0.726 | Match the set decision. |
| 24 S | Clark et al. "arXiv id to verify"; Align and Segment "numbers unverified"; GSA v2.2.68 | unsupported (known) | spec Unverified A5, A3; GSA version from `diagnostics/gsa_jaipur_lta.json` | Fix or remove Clark before the talk. Add MNRE / PIB and the rural-India paper. |
| 28 S (image) | "Solar Potential 850 kWh/m²/yr" inside the illustration | unsupported | No such figure in the repo; looks like a generated illustration | Replace the image or crop the number out. |
| 29 S | DeepSolar 366,467 images, ~1.47M installations, MRE 1.9% / 2.1% | not in repo | external, not web-checked here | Verify against Yu et al. 2018 if kept. |
| 30 S | Bradbury: 601 TIFs, 5000x5000, 0.3 m/px, 19,000+ panels | not in repo | external | Verify if kept. |
| 30 S | AIRS 1,047 images, 7.5 cm/px, 220,000+ buildings, 857 / 94 / 96 | split OK; 220,000+ not in repo | `rooftop/README.md` l.114-116 | Verify 220,000+ against Chen et al. 2019. |
| 30 S | Our U-Net 0.9016 > PSPNet 0.899 | OK but subset | 0.9016 is a 210-crop subset; full test 0.8664 < 0.899 (`rooftop/README.md` l.259) | Add "(210-crop subset; full test 0.8664)". |
| 32 S | "Generated ~128k training samples" | **inconsistent** | 124,085 train crops (`rooftop/README.md` l.130); the model was trained on 2,000 of them (`README.md` l.244) | "~124k crops (trained on 2,000)". |
| 37 S | threshold τ ≈ 0.45 | OK | `rooftop/README.md` l.251 (0.45 on 210 crops; 0.30 on full test) | none |
| 36 S | GSD 0.075 (AIRS) in formula, 0.1 m/px in the example; 72.1 m², 12.97 kW, η 150-180 W/m² | inconsistent (known) | 72.1 x 0.180 = 12.98 kW. Spec says the panel example needs the BDAPPV GSD, which is not in the repo | Fix the GSD or mark the slide "Round 1, illustrative". |
| 38 S | 0.899, 0.9016 / 0.9483 / 0.9527 / 0.9438, 0.8664 / 0.9284 / 0.939 / 0.9181, 13,096, best val 0.8784 @ ep 90 | OK | `rooftop/README.md` l.223, 239-242 | 13,096 are 512 px crops, not tiles. |
| 38 S | "Ours, 2,000 test tiles: 0.8723 / 0.9318 / 0.9438 / 0.9424" | **unsupported** | No such rooftop row in the repo. 0.8723 is the BDAPPV Google-val IoU of a solar model (`experiments/2026-09-10-solar-google-to-ign/README.md` l.61) | Delete the row unless the run can be found. |
| 39 S | BDAPPV test 2,095; 0.8484 / 0.9180 / 0.9153 / 0.9207; best val 0.8540 @ ep 78; gap < 0.6 points | OK | `solar_panel/README.md` l.237, 257, 260-278 | none |
| 39 S | "Kasmi et al. reported range 0.80-0.86" | unsupported in repo | not found | Verify against Kasmi et al. 2023 or drop. |
| media | `docs/report/media/method_flow.mp4`, `pixels_to_energy.mp4` | **stale if embedded** | `MEDIA_NOTES.md`: 5.3-6.0 GWp, 8.2-9.3 TWh; worked example 42.5 m² usable x 0.60, 8.5 kWp, 13.1 MWh (5 m²/kWp bug) | If either video is on slides 9 or 13, re-render with k 0.50: 35.4 m² usable, 3.5 kWp, 5.5 MWh/yr, and 2.2-2.4 GWp. |

## Stale-number hunt: results

| Searched for | Found in the deck? |
|---|---|
| 5.3-6.0 GWp, 8.2-9.3 TWh, 4.4-5.0, 4.59, 5.2-5.9 | Not on any slide or note. Still in `MEDIA_NOTES.md` / the mp4s, `ppt_slides_v2.md`, `ppt_round2_spec.md`, `sota_standouts.md` s.11. |
| 13.1 MWh, 8.5 kWp, 42.5 m² | Not in the deck text; only in `pixels_to_energy.mp4` (per `MEDIA_NOTES.md`). No worked example appears on any slide. |
| k 0.60 as central | No. Slides 13 and 20 and notes say 0.50. |
| 0.22 above Open Buildings | Yes, p17 notes. Delete. |
| "0.50 IoU" Open Buildings as a contribution | Yes, p21 notes. Contradicts removing the bar. |
| Mixed crop sets on one chart | Yes, p17 chart (152-all@0.5 hatched + 76-test). Also p9 diagram (152-all@0.5 + 76-test), labelled. |
| 152 vs 187 on slide 8 | Yes: "187 reviewed" with a 76 / 76 split; notes say 152. |
| CI ±0.03 vs ±0.025 | ±0.03 on p14 and p17; correct for 152, should be ±0.025 on 166. |
| 3 annotators | Correct for both sets. |
| 8,920 vs 8,900 | Slide 8,920, notes "about 8,900". Use 8,920. |
| PVOUT 1,627-1,641 vs 1,630 | Both correct; state that 1,630 is used. |
| 93% edge error, 0.706 to 0.776 | Correct numbers; wording drops "partly covered roofs"; measured on the OB ResNet on 152 test. |
| 86% of Inria | 86% with 0.717; 87% with 0.726. |
| AIRS 0.8664, 0.9016, 857/94/96, 13,096 | All correct. The 2,000-tile 0.8723 row and "~128k samples" are not. |
| Panel 0.848 vs 0.8484 | Same number, rounding differs between slide 4 and notes. |
| MNRE citation | Attribution of "10 to 12" to MNRE is wrong (that is PIB); no reference entry. |
| Density sanity | 12.9-14.1 MW/km² at k 0.50, matches the handoff's 13-14. Not on any slide. |

## Decisions needed from Sirjan

1. **Headline crop set for every IoU slide.** Either keep 152 (0.717 / 0.706 / 0.677, 76 / 76, ±0.03) and treat 166 as a footnote, or move everything to 166 (0.726 / 0.714 / 0.706 / 0.689, 85 / 81, ±0.025). The energy figure already uses the 166 bias, and slide 8 already says 187. Mixing is the main inconsistency in the deck (pages 6, 7, 8, 9, 14, 15, 16, 17, 21, 22, 23). The subsets README says "picking crops by label quality can flatter the models" and recommends showing the all-crops row too; 187-all gives 0.715 / 0.704.
2. **TTA or not, for the student bar.** The decided student value 0.706 ± 0.005 on 166 is the **plain** score; the other 166 bars (0.689, 0.714, 0.726) are **+TTA**. With TTA the student is 0.708 ± 0.005; all-plain would be 0.655 / 0.706 / 0.704 / 0.719. Pick one protocol per chart.
3. **How to describe 0.706 ± 0.005** so it is not confused with the 152 number (152: TTA; 166: plain). Suggest the label "Student (CrossEarth A2S maps), 3 seeds, 166 crops, no TTA".
4. **The Open Buildings comparison.** The bar is going, but slide 21's notes claim it as a contribution ("first city-scale check... 0.50 IoU"). Drop the claim, or keep a one-line mention with the right number for the chosen set (0.504 on 152, 0.514 on 166, fixed 0.5).
5. **Leakage caveat for 166 / 187.** The teacher-map and student training pool skipped the old 152 crops by name but not Khushi's 35 new crops (`review_v2/README.md`). The "136 clean" column avoids it (self-trained CE + TTA 0.733, students 0.721-0.726). Decide whether 166 is defensible as the headline or whether 136-clean should be shown for the student.
6. **"Segmentation is about 2%" on slide 20.** No current number supports it. Replace with the calib vs test bias spread, or drop.
7. **MNRE / PIB density citation.** The 10 m²/kWp figure was read from search snippets, not the MNRE and PIB PDFs. Someone should open the originals and add both to the references slide.
8. **k_usable vs 10 m²/kWp double counting.** Still open in the handoff: if D14's k_usable already includes row spacing, 10 m²/kWp counts spacing twice and the estimate is too low. The repo cannot settle this.
9. **Embedded videos.** Check in Canva whether `method_flow.mp4` or `pixels_to_energy.mp4` are on slides 9 / 13; both carry the old 5.3-6.0 GWp and 13.1 MWh numbers.
10. **Backup slide fixes** that need outside sources: AIRS 220,000+ buildings, DeepSolar and Bradbury counts, Kasmi 0.80-0.86, Clark et al. id, PM Surya Ghar year, the BDAPPV GSD for the panel example, and whether the 2,000-tile 0.8723 rooftop row exists anywhere outside the repo.
