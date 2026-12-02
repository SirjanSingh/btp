# Session notes, 2026-11-24 to 25: Round 2 deck in Canva, method decisions, solar energy and panels

Written at the end of a long Claude Code desktop session so a new session can continue without re-deriving anything.
Everything here was checked against the repo or a Canva read at the time; "unverified" marks what was not.

## 1. Where things stand (read this first)

| Item | State |
|---|---|
| Round 2 Canva deck `DAHb1dJgXQY` ("BTP Round 2: Adapting to Indian cities") | Built, 39 pages now, edited by this session and by another session since. Saved in Canva (no git involved). |
| Method overview slide (page 9) | Rebuilt this session: CrossEarth teacher -> soft maps (distillation targets) -> ResNet-34 student (IoU 0.706 +- 0.005, 3 seeds) -> city run -> energy. AIRS best checkpoint -> student with an orange "initial weights" arrow. AIRS also shown as "0.154 IoU on Jaipur alone". Weak-supervision (Open Buildings) row and the self-trained CrossEarth branch removed. |
| References slide (page 24) | Left = Part 2 papers, right = Part 1 papers, headings added. |
| Student IoU number | UNDECIDED, see section 4. User wants the final IoU shown without mentioning "better labels". Waiting on a choice between 0.724 (136 clean crops, TTA), 0.708 (166 best, TTA), 0.706 +- 0.005 (current). |
| Energy slide (page 20) | Still shows 2.2 to 2.4 GWp / 3.4 to 3.7 TWh/yr, which came from SELF-TRAINED CROSSEARTH roofs. User decided the final model is the ResNet-34 student, so the energy must be recomputed with the student and the slide rewritten. |
| Student energy recompute | A background agent was running on the DGX (outputs in `experiments/2026-11-25-student-energy/`, scripts `student_energy_city.py`, `compute_energy.py` already present). Its last message (interim) said the three city passes (one per seed) were running, about 9 minutes in total, and that it would then finish the energy table and README; the final result had NOT been read when these notes were written. Check that folder (`results.json`, `README.md`) first. |
| Git | Committed and pushed to `master` on 2026-12-02 (see section 9). Imagery is withheld from the public repo. |

## 2. Canva facts and gotchas

- Designs: original Round 1 `DAHHOdjL_GQ` (never edited by this session; do not edit), working copy `DAHb1fEAbnE` (unused source), Round 2 `DAHb1dJgXQY`.
- Share links change on every read-design; get a fresh one with `read-design` (design_metadata). Links given earlier go stale.
- The Canva connector exists only in the desktop session, NOT in the CLI `claude` (checked with `claude mcp list`). The PowerShell `claude` is the SAME account as the desktop one (not a second account).
- Saved thumbnails from `read-design` are stale. To see a slide: `export-design` (png, pages, 1280x720), download the URL with curl into a new folder, view with Read.
- `merge-designs`: one operation per call; for `create_new_design` a single `insert_pages` whose `page_numbers` list may repeat pages (this is how the 37-page skeleton was made).
- `edit-design`: open a transaction via `read-design` with `open_transaction: true`, edit with `finalize: keep_open`, then `finalize: commit`. After `update_fill` on an image, call `crop_media` with the frame size or the image is cropped.
- MP4 upload is rejected by Canva's upload tool (also a GIF fallback). The three clips in `docs/report/media/` (`method_flow.mp4`, `cutoff_sweep.mp4`, `pixels_to_energy.mp4`) must be dragged in by hand in Canva. The video pages added earlier seem to have been removed by the other session (deck went 42 -> 39 pages). `method_flow.mp4` and `pixels_to_energy.mp4` still show OLD numbers (5.3 to 6.0 GWp, 13.1 MWh) and the removed branches: re-render or drop.
- Page order (verify by title, numbers shifted during the session): 1 title, 2 outline, 3 motivation, 4 recap of Round 1, 5 problem, 6 objectives, 7 state of the art, 8 datasets, 9 method overview, 10 what is CrossEarth, 11 teacher/pseudo-label/student, 12 pseudo-labels, 13-14 pixels to energy / test protocol, 15 what failed, 16 what worked, 17 results vs baselines, 18 qualitative, 19 why below SOTA, 20 energy, 21 contributions, 22 conclusion, 23 future plan, 24 references, 25 thank you, 26 backup divider, 27-39 Round 1 backup.
- Other session's review: `docs/report/review_2026-11-25/FIX_LIST.md` (language, flow, numbers), `docs/report/slide_update_handoff_2026-11-25.md` (new numbers table). Decisions A1-A6 in the fix list are still open (headline crop set 152 vs 166, TTA rule, Open Buildings claim, "segmentation 2%", 10 m2/kWp vs k_usable double count, videos).

## 3. Decisions the user made this session

1. Final model = ResNet-34 student (soft maps from the CrossEarth A2S teacher), initialised from the best AIRS checkpoint `rooftop/checkpoints/unet_resnet34_best.pth` (verified in `scripts/soft_selftrain_student.py`, `--init` default; 6 epochs, soft BCE + soft Dice, no Jaipur label).
2. Method slide shows ONE method: remove the weak-supervision (shifted Open Buildings) branch and remove the self-trained CrossEarth branch. AIRS is a separate "earlier test" box.
3. References: Part 2 on the left (CrossEarth, Hinton distillation, DUDA first), Part 1 on the right.
4. Energy must be recomputed with the student, then the energy slide rewritten.
5. Self-trained CrossEarth (0.717 on 152, 0.726 on the 166 best, TTA) is NOT the final model; it still appears on other slides (results vs baselines, contributions, conclusion, what worked) and the user has not yet said whether to remove it there. Open question.
6. Satan: the user said "Satan" gave wrong instructions earlier and apologised; ignore that, no action needed. (Likely the earlier conflicting instruction about which model produced the energy figure.)

## 4. Numbers (with the traps)

IoU on hand-labelled Jaipur roofs, threshold from calib half, pooled IoU on test half, 95% CI about +-0.025 to 0.03:

| Model | 152 crops (old protocol) | 166 best crops | 136 clean crops (old 152 rated best) |
|---|---|---|---|
| ResNet-34 student, 3 seeds, plain | 0.702 (seed 0) | 0.706 +- 0.005 (0.708 / 0.710 / 0.701) | 0.714 / 0.717 / 0.718 |
| ResNet-34 student, TTA8 | 0.706 +- 0.005 (0.708 / 0.710 / 0.700) | 0.708 (0.714 / 0.704 / 0.706) | 0.721 / 0.724 / 0.726 (mean 0.724) |
| Self-trained CrossEarth, TTA8 | 0.717 | 0.726 (all 187: 0.715) | 0.733 |
| CrossEarth teacher zero-shot, TTA8 | 0.677 | 0.689 | 0.712 |
| Open Buildings ResNet-34 (shifted), TTA8 | 0.706 | 0.714 | 0.719 |
| AIRS model alone (all 152, fixed 0.5) | 0.154 | n/a | n/a |

- No ResNet-student result of 0.725-0.73 exists on the 166 crops. The 0.72-0.73 numbers on 166 belong to self-trained CrossEarth (0.726) or to ensembles that include the Open Buildings ResNet (0.718 calib-chosen, 0.7236 oracle). The "136 clean, TTA" student mean (0.724) is the only student figure near 72.5, and the repo README says those columns are the leak-free ones to quote. Using it without naming the subset would be a filtered set shown unlabelled; the other session's handoff warns that picking crops by label quality can flatter models. Ask the user which of 0.724 / 0.708 / 0.706 to show and keep the evaluation set stated on the test-protocol slide or in the notes.
- Student vs self-trained CrossEarth: gap about 0.01-0.02, inside the CI; CrossEarth is one seed. Student is about 8x cheaper than teacher+TTA.
- 0.154 / 0.274 / 0.317 are on all 152 crops at a fixed 0.5 threshold (a different protocol from the 76-crop test-half numbers). Mark protocols whenever they share a slide.
- Teacher probability range is [0.27, 0.73] (softmax over scores already in [0,1], background at 1/(1+e) = 0.269). Pseudo-label cut-offs 0.50 (roof, 82% precise) / 0.30 (background, 98.6% precise), set on the calib half; ignored band 16% of training pixels.
- 8,920 unlabelled tiles + 152 hand crops = 9,072 city crops (168.3 km2 covered; the 16 tiles span about 175 km2).

## 5. SOLAR ENERGY AND SOLAR PANELS (Priyal is upset about this: be exact)

### 5.1 How the energy figure is built (roof potential)
- Roof area = predicted roof pixels x 0.266^2 m2 (GSD 26.6 cm/px) over all 9,072 crops, then divided by the model's hand-measured area bias (predicted / hand roof area; calib half and test half give the two ends of the range).
- Capacity (GWp) = roof area / bias x k_usable / (m2 per kWp), minus existing panels (as capacity). Energy (TWh/yr) = GWp x PVOUT x 0.95, PVOUT = 1,630 kWh/kWp/yr (Global Solar Atlas, Solargis v2.2.68, 1,627-1,641 at five points). Not PVOUT x PR (that double counts losses, 22.5% too low).
- CHANGE ON 25 NOV (other session, `experiments/2026-11-24-energy-density-fix/`, `experiments/2026-11-25-hand-review-subsets/`): capacity density corrected from 5 m2/kWp (modules on 100% of usable roof) to 10 m2/kWp (MNRE ~10, PIB 10-12), and the central usable-roof share moved from k_usable 0.60 to 0.50. Headline moved from 5.3-6.0 GWp / 8.2-9.3 TWh/yr to 2.2-2.4 GWp / 3.4-3.7 TWh/yr (k 0.50, 10 m2/kWp, self-trained CrossEarth roofs, 52.9 km2 raw, bias 1.17 calib / 1.07 test on the 166 best). Range over k 0.30-0.60 at 10 m2/kWp: 1.3-2.9 GWp, 2.0-4.4 TWh/yr; about 1.0 GWp at 12 m2/kWp. Older figures in the repo and in `ppt_slides_v2.md`, `ppt_round2_spec.md`, `ppt_visual_plan.md`, `sota_standouts.md` section 11 are OUTDATED.
- Open check from the handoff: if k_usable (D14 definition) already includes row spacing, 10 m2/kWp double counts it. Not resolved. k_usable is the dominant uncertainty (about 68% of the September error budget; the one verified Indian source, Bhopal, uses 0.30). Not measured on real Jaipur roofs.
- Sanity checks only (not validation): density about 13-14 MW/km2 vs Greenpeace 2018 Hyderabad 2.7 / Chennai 3.15 MW/km2, CSTEP Raipur 1,420 MW. No installed-capacity ground truth for Jaipur.

### 5.2 Energy with the ResNet-34 student: RESULT IN (agent finished after the rest of these notes were written)
Folder `experiments/2026-11-25-student-energy/` (`results.json`, `README.md`, `student_energy_city.py`, `compute_energy.py`, per-seed JSONs in `dgx/`). Seeds 0/1/2 on GPUs 0/3/7, 8-way TTA, thresholds from the calib half of the 166 best crops (reproduces students_tta_best.json: test TTA 0.7138 / 0.7039 / 0.7066), all 9,072 crops:
- Raw roof 51.02 / 48.50 / 49.09 km2 (mean 49.54; CrossEarth self-trained 52.91). Area bias calib/test: 1.137/1.030, 1.088/0.978, 1.096/0.989 (CrossEarth 1.17/1.07).
- Central case (k_usable 0.50, 10 m2/kWp, PVOUT 1630 x 0.95, existing panels subtracted): per seed 2.13-2.15 to 2.38-2.39 GWp; **seed mean 2.14 to 2.39 GWp and 3.32 to 3.69 TWh/yr**. CrossEarth gave 2.17-2.38 GWp, 3.36-3.68 TWh/yr: the two models agree within 1.5% because dividing by each model's own bias cancels the raw-area difference.
- Sensitivity (seed mean, GWp / TWh): k 0.60: 2.59-2.88 / 4.01-4.46; k 0.33: 1.38-1.54 / 2.14-2.39; k 0.30: 1.25-1.39 / 1.93-2.16; k 0.50 at 12 m2/kWp: 1.77-1.97 / 2.74-3.05; k 0.30 at 12 m2/kWp: 1.03-1.15 / 1.59-1.77.
- Existing PV on the STUDENT's roofs (parallel session, Step 7 of `experiments/2026-11-25-student-energy/README.md`, block `existing_pv` in `results.json`, checked here): scale 2.6 (main) 0.467 km2 on roofs = 93.3 MWp = 0.145 TWh/yr (144.5 GWh); scale 3.4 (cross-check) 0.293 km2 = 58.6 MWp = 0.091 TWh/yr (90.8 GWh). Panel masks were the saved ones, intersected with the student roofs in memory (not re-run). Off-roof panels 0.0075 km2 (not counted).
- Gross potential (remaining + existing, k 0.50, 10 m2/kWp): 2.24 to 2.48 GWp and 3.46 to 3.84 TWh/yr (low end is 3.4646 unrounded, write 3.46). Existing PV is 3.8-4.2% of gross. Slide wording: remaining potential 2.14-2.39 GWp / 3.32-3.69 TWh/yr, existing 59-93 MWp (about 0.09-0.14 TWh/yr, lower bound).
- Worked example for the pixels-to-energy slide: 1,000 roof px -> 70.76 m2 -> 35.38 m2 usable (k 0.50) -> 3.54 kWp (10 m2/kWp) -> 5.5 MWh/yr. Arithmetic checked two ways.
- Limits: seed 1 is threshold-sensitive (TTA area 48.5 vs 51.6 plain), absorbed by the bias correction; bias comes from the 166 best crops only; k_usable and m2/kWp are assumptions.
- STILL TO DO: rewrite the Canva energy slide with these numbers (both parts: remaining potential and existing PV), plus method-slide result box, conclusion, worked example, notes. (Page order changed late in the session: the "why below supervised SOTA" slide was moved to page 8, right after State of the art, and retitled "Why we sit below supervised SOTA"; every page from 8 to 18 shifted by one, so the energy slide is now about page 20 -> 20 after the move; verify by title.)

### 5.2b (old TODO text, now done: the agent ran as described)
- The 2.2-2.4 GWp came from self-trained CrossEarth, so it is NOT the student's number. The repo had no city run with the student. A background agent was launched to run the student (3 seeds, TTA8, thresholds from calib on the 166 best) over the 9,072 crops on the DGX and compute raw roof km2, area bias and energy at the same central case. Look in `experiments/2026-11-25-student-energy/` for `results.json` / `README.md`. If it did not finish, re-run `student_energy_city.py` and `compute_energy.py` there (read them first; no big writes on the DGX, quota almost full).
- Then rewrite the Canva energy slide (page 20): the two big numbers, the chart (`docs/report/figs/energy_range_2026-11-25.png` from the other session, or regenerate), the text "self-trained CrossEarth roofs", sensitivity text, the method slide result box (page 9), the conclusion line, the pixels-to-energy worked example (old example: 42.5 m2 usable x0.60 -> 8.5 kWp -> 13.1 MWh is from the 5 m2/kWp bug; the handoff gives k 0.50: 35.4 m2 usable -> 3.5 kWp -> 5.5 MWh/yr at 1,548 kWh/kWp/yr), speaker notes, and the clips.

### 5.3 Existing solar panels (second part of the estimate)
- Model: ResNet-34 U-Net trained on French BDAPPV crops WITH negative (no-panel) crops (`experiments/2026-11-20-solar-with-negatives/`, val IoU 0.823; the Round 1 panel model scored 0.8484 on 2,095 BDAPPV test crops, panel-containing crops only). These are French data. THERE IS NO JAIPUR PANEL IoU (no Jaipur panel labels). Only false-positive and visual checks.
- Run over all 9,072 crops with `scripts/panel_masks_jaipur.py` (scale 2.6 main, 3.4 cross-check), panels intersected with the CrossEarth self-trained roof maps (`data/jaipur_ce_selftrain_maps`): **0.468 km2 of panels on roofs (main) and 0.294 km2 (cross-check)**, 0.53-0.88% of predicted roof area. Capacity at 20% efficiency: **93.5 MWp (main) and 58.7 MWp (cross-check)**, i.e. 59-94 MWp. Results: `experiments/2026-11-25-hand-review-subsets/existing_pv_ce_s{2.6,3.4}.json`. Earlier model (Nov 20): 0.444 km2 / about 89 MWp, 0.282 km2 / 56 MWp.
- It is a LOWER BOUND (model misses parts of arrays; small or shaded arrays; no Jaipur labels). Off-roof panels are not counted (0.031 km2 with the 20 Nov panel model on CrossEarth roofs; 0.008 km2 in the 25 Nov student-roof run).
- The estimate currently uses existing PV ONLY as a subtraction from capacity. The repo has no separate energy figure for existing panels. Derived here (not yet in the repo): at 1,548 kWh/kWp/yr, 58.7-93.5 MWp is about 0.09-0.14 TWh/yr (about 3-4% of the potential). Pixel-area basis: panel area x 0.20 kW/m2, whereas potential uses roof area at 10 m2/kWp (0.1 kW per m2 of roof).
- The panels were intersected with CrossEarth roofs, NOT the student's. If the final model is the student, re-run `panel_masks_jaipur.py` with the student roof maps, or reuse the numbers and say so (effect under 4% of the total).
- Open ask from the user: show BOTH parts on the energy slide: remaining roof potential AND existing PV (area, MWp, about 0.09-0.14 TWh/yr, lower bound). Not done yet.
- Outside context (handoff, not verified by us): Rajasthan about 771 MW under PM Surya Ghar (May 2026 report), about 2.4 GW all rooftop schemes; no Jaipur figure found. Published PV segmentation IoUs (0.82-0.89) are in-domain; Kasmi et al. 2025 say rooftop-PV models are unreliable under distribution shift.
- Likely cross-questions and safe answers (handoff): panel IoU on Jaipur? none, FP + visual checks, existing PV is a lower bound. How was energy validated? No installed-capacity ground truth; cross-checked against density figures; k_usable dominates the error.

## 6. Repo files created this session (all untracked)

- `docs/report/ppt_round2_spec.md`: 24-slide spec (text, notes, sources, unverified list). Numbers outdated for energy/IoU after the 25 Nov changes.
- `docs/report/ppt_slides_v2.md`, `docs/report/ppt_visual_plan.md`: earlier drafts and the visual plan for Priyal.
- `docs/report/figs/` (progression, energy_sensitivity, edge_band, qualitative with prediction column, `pred/` masks, `make_figs.py`, notes) and `docs/report/figs/v2/` (chain_tile, teacher_hist, shift_overlay, ground_scale, edge_zoom, sota_bars, failed_bars, `make_figs_v2.py`, `FIGS_V2_NOTES.md`). `energy_sensitivity.png` has OLD (5 m2/kWp) numbers; the other session added `energy_range_2026-11-25.png`.
- `docs/report/media/`: three MP4 clips, sources, `MEDIA_NOTES.md` (old numbers; see section 2).
- Other session's untracked work: `docs/report/review_2026-11-25/`, `slide_update_handoff_2026-11-25.md`, `versions/` (deck PDFs before/after), `diagnostics/hand_labels/review_v2/`, `experiments/2026-11-24-energy-density-fix/`, `experiments/2026-11-25-hand-review-subsets/`, modified `scripts/d16_capacity_estimate.py`, new scripts `panel_masks_jaipur.py`, `r34_probs_for_dir.py`, `rescore_hand_subsets.py`, `rescore_hand_187.py`.
- Priyal pushed slide-content commits to `origin/feat/annotation-free-self-training` (`docs/report/ppt_slides.md` there; latest 2854fc8). Not merged into `master`.
- Imagery licence: tiles look Google-sourced; Google's terms forbid ML training. Unresolved; the repo is public. The review page and any image figures must not be pushed. The `qualitative.png` and `jaipur_pair.png` figures embed that imagery: check before committing `docs/report/figs/`.

## 7. Environment gotchas

- DGX `lnmdgx1` (`ssh 172.22.2.151`): quota almost full (about 150 MB free); host python has no cv2/scipy, use `./run_docker.sh <gpu> "python ..."`; read-only scp is fine; never write probs/map caches. Hand masks at `~/btp/data/hand_r12b2/masks/` (187), review sets in `data/hand_r12b2/review_v2/`.
- Local C: has only about 4.8 GB free; put caches on D: (HyperFrames render used `npm_config_cache=D:\tmp\npmcache`).
- Teacher/probability files used: `~/crossearth_work/out/crossearth_whu_a2s_probs.npz`, `..._s2a_c0_probs.npz`, `~/btp/diagnostics/hand_labels/crossearth_selftrain_r1_probs.npz` (row order = `index.csv`; verified pooled test IoU 0.7174).
- Web search was used to verify citations: Hinton et al. arXiv:1503.02531; CrossEarth arXiv:2410.22629; Rein (Wei et al.) CVPR 2024 arXiv:2312.04265; DUDA (Kang et al.) WACV 2026 arXiv:2504.09814. Clark et al. still has no id.

## 8. Next steps, in order

1. Read `experiments/2026-11-25-student-energy/` results; verify the arithmetic (second independent calculation); decide the central case with the user.
2. Ask the user which student IoU to show (0.724 on 136 clean / 0.708 on 166 best / 0.706 +- 0.005) and whether to keep or remove self-trained CrossEarth (0.717/0.726) on the other slides.
3. Update Canva: energy slide (both parts: remaining potential from the student AND existing PV with the lower-bound caveat), method slide result box, conclusion, contributions, what worked, notes, pixels-to-energy example. Export and view every changed page.
4. Re-render or drop `method_flow.mp4` and `pixels_to_energy.mp4`; drag clips into Canva by hand.
5. Resolve fix-list decisions A1-A6; add the references the other session wants (MNRE, PIB, original sources).
6. Commit and push only when the user asks (team workflow on this repo: confirm; Priyal also works on the DGX and pushes to a branch). No AI attribution trailers.

## 9. Wrap, 2026-12-02

Committed to `master` (7 commits, text, code and chart-only figures):
- energy density fix (10 m2/kWp) and `scripts/d16_capacity_estimate.py`
- student city run + existing-PV estimate (`experiments/2026-11-25-student-energy/`, `scripts/panel_masks_jaipur.py`, `r34_probs_for_dir.py`)
- hand-label rescoring (`rescore_hand_*.py`, `hand-review-subsets/`, `diagnostics/hand_labels/review_v2/` metadata)
- codex panel-check logs, prompts, scores
- Round 2 deck spec, visual plan, speech, review fix list (`docs/report/ppt_*.md`, `review_2026-11-25/`)
- chart figures and figure scripts; this note

**Withheld on purpose (still untracked, local only):** everything that embeds Jaipur tile imagery, because the repo is public and the imagery licence (section 6) is unresolved: `docs/report/figs` qualitative*/teacher_student/motivation_jaipur/qual_st+qual_v2 `img/`, `figs/v2` chain_tile, edge_zoom, ground_scale, jaipur_pair, shift_overlay; `docs/report/media` MP4s and tile/crop assets; `docs/report/versions` PNGs; `experiments/2026-11-25-codex-panel-check` PNG/JPG; `diagnostics/hand_labels/review_v2/masks` (masks only, held with the rest).

**The deck itself** lives in Canva (`DAHb1dJgXQY`), not in git. Deck PDFs in `docs/report/versions/` are gitignored (`*.pdf`) and contain tile imagery, so they were not pushed. Back up an exported copy off-repo (Drive) instead.

Still open: sections 8.1-8.5 (IoU choice, remaining slides, clips, A1-A6), decision on whether imagery-bearing figures may go public.
