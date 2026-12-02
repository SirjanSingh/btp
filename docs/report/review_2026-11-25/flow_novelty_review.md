# BTP Round 2 deck: storyline, novelty and panel-readiness review

Deck reviewed: Canva design DAHb1dJgXQY (text and speaker notes) and the PDF export
`docs/report/versions/BTP_Round2_deck_BEFORE_review_2026-11-25_0105.pdf` (all main pages 1 to 26 viewed).
Facts checked against `docs/report/slide_update_handoff_2026-11-25.md`, `docs/report/sota_standouts.md`,
`experiments/2026-11-25-hand-review-subsets/README.md`. Read-only review: nothing in Canva was changed.

Page numbering below follows the PDF and Canva (1 = title, 23 = future plan, 24 = references,
25 = thank you, 26 = backup divider, 27 to 39 = Round 1 backup).

Time assumption: 12 to 15 minutes of talk. The current deck has 21 talking slides (3 to 23), about 35 to 43
seconds each. That is too dense for a faculty panel; the proposal in section 4 brings it to 16 to 17.

---

## 1. Narrative arc as it stands

| # | Slide | What it says |
|---|---|---|
| 1 | Title | Energy generation estimation from satellite images, Part 2: Adapting to Indian cities. No takeaway line; date is still `[DATE]`. |
| 2 | Outline | Seven agenda items. |
| 3 | Motivation | Planning is blind, surveys do not scale, Western models fail on Indian roofs. |
| 4 | Recap of Round 1 | Roof IoU 0.8664 (AIRS), panel IoU 0.8484 (BDAPPV), trained on NZ and France data. |
| 5 | Problem statement | No Jaipur labels; roofs 23x smaller, 78% touching; AIRS model scores 0.154 on Jaipur. |
| 6 | Objectives | Five objectives, including "Distil into a small U-Net for a city-wide run". |
| 7 | State of the art | Bar chart of supervised, zero-shot, weak-label and rural-India numbers next to ours; gap: no hand-labelled urban Indian benchmark. |
| 8 | Datasets | AIRS vs Jaipur; "187 hand-labelled crops, reviewed" and "Split by tile: 76 calib / 76 test" on the same slide. |
| 9 | Method overview | AIRS fails, CrossEarth teacher, (a) self-train 0.717, (b) student 0.706, footprint route 0.706, city run, 2.2 to 2.4 GWp. |
| 10 | What is CrossEarth? | DINOv2-L frozen, Reins adapters and Mask2Former head trained. |
| 11 | Teacher, pseudo-label, student | One tile: teacher map, pseudo-label with cut-offs, self-trained prediction (IoU 0.84 on that crop). |
| 12 | Calibrated pseudo-labels and self-training | Narrow 0.27 to 0.73 band, cut-offs 0.30 / 0.50 set on calib half, histogram plus a schematic bar. |
| 13 | From pixels to energy | Area, k_usable 0.50, 10 m2 per kWp, PVOUT x 0.95. |
| 14 | Experiments: test protocol | 152 crops, split by tile, calib sets thresholds, test only scores, CI about 0.03. |
| 15 | Experiments: what failed | Every route from the AIRS model stays below 0.32; DUDA 0.274. |
| 16 | Experiments: what worked | TTA, Route B (student), Route C (self-trained CrossEarth), ablations, footprint shift image. |
| 17 | Results vs baselines | Chart: 0.154, 0.317, OB masks 0.499, CrossEarth zero-shot 0.677, OB ResNet 0.706, ours 0.717. |
| 18 | Qualitative examples | Four crops: image, hand label, Open Buildings, ours. |
| 19 | Why below supervised SOTA | 93% of wrong pixels on edges; 3 px band lifts 0.706 to 0.776. |
| 20 | Jaipur energy estimate | 2.2 to 2.4 GWp, 3.4 to 3.7 TWh/yr, sensitivity chart over k_usable. |
| 21 | Our contributions | Seven plain bullets. |
| 22 | Conclusion | Problem 0.154, what we did "2 routes", result 0.717. |
| 23 | Future plan | Second seed and city, licensed imagery, panel labels, double annotation, usable share, release. |
| 24 | References | |
| 25 | Thank you | |
| 26 | Backup divider | Followed only by Round 1 material. |

### Where the arc breaks

1. **The "what is new" claim arrives at slide 21 of 23.** For 20 slides the panel has no frame for judging
   what is the students' contribution versus an off-the-shelf model. The SOTA slide (7) ends on a gap ("no
   hand-labelled urban Indian roof benchmark"), which is the right moment to say what this work adds, but
   the deck moves straight to datasets. The contributions slide is also visually the weakest slide in the
   deck (plain bullets, no numbers highlighted), so the strongest argument gets the weakest presentation.

2. **The credibility slide (14, test protocol) comes after the method.** The test protocol is the reason any
   number in the deck can be believed. It should sit next to the dataset slide (8), before the first IoU is
   discussed in detail. Today the panel first sees 0.717 on slide 7 and 0.706/0.717 on slide 9 with no
   explanation of how they were measured. The 152-crop test set is also described three times (slides 6, 8, 14).

3. **Slides 11 and 12 overlap almost completely.** Both state the cut-offs (0.30 / 0.50), the fact that only
   adapters and head are trained, 6,000 iterations and about 65 minutes on one V100. Slide 12 additionally
   repeats its own message twice (the histogram already shows "all teacher outputs fall inside 0.27 to 0.73",
   and the schematic bar below repeats "CrossEarth outputs span 0.27 to 0.73"). Merge into one slide: the
   one-tile strip from slide 11 on top, the histogram from slide 12 below, three short captions. The
   schematic 0-to-1 bar can go.

4. **Slide 10 (What is CrossEarth?) is useful but could be folded in.** The frozen/trained split is a likely
   question, so the diagram must exist, but it can be a small inset on the merged pseudo-label slide or a
   backup slide if time is short.

5. **"Pixels to energy" (13) is six slides away from the energy result (20).** The panel has to remember the
   formula across all the segmentation results. Move it to immediately before the energy result, which also
   gives the talk a clean two-act structure: act 1 roofs, act 2 energy.

6. **Slide 16 ("what worked") mixes three different things:** the two winning routes, a list of ablations,
   and a picture of the footprint shift. The routes are already on slide 9 and the numbers are on slide 17,
   so slide 16 mostly repeats. Its ablation list and footprint image belong in backup. It also names
   "Route B" and "Route C" while no slide ever names a Route A, and the conclusion (22) says "2 routes" while
   listing self-trained CrossEarth and its student (both from one teacher), whereas slide 9 and the notes use
   "two routes" to mean foundation model versus footprints. Pick one naming and use it everywhere. Suggested:
   "label-free route (CrossEarth self-training, student)" and "footprint route (shifted Open Buildings)".

7. **Slide 15 ("what failed") refers to the footprint route (0.706) before it has been explained.** The
   bottom box says "Footprint training (0.706) worked in Jaipur but is not portable"; that sentence belongs
   on the results slide.

8. **Story inconsistencies the panel can spot** (details in section 5): the method overview (9) still draws a
   solid arrow from the footprint ResNet into the city run and a dashed "label-free route" from the student,
   while the notes and the handoff say the city run uses self-trained CrossEarth; objective 4 (6) promises a
   distilled U-Net for the city-wide run, which is no longer what was done; slide 8 says 187 crops and 76/76
   in adjacent bullets.

9. **Missing slides.**
   - A **"What is new"** slide right after the SOTA gap (section 2 gives wording).
   - A **"Why the numbers can be trusted"** element: the split-by-tile protocol, the CI, stability across
     label-quality subsets (0.715 on all 187 crops, 0.726 on the 166 best, gap to the footprint route about
     0.01 on every subset), and outside sanity checks for energy. Today only the protocol part exists, and the
     outside energy checks (density versus Greenpeace and CSTEP city studies) are nowhere in the deck.
   - **Round 2 backup slides.** The backup section contains only Round 1 material. Every likely hard question
     about Round 2 (ablations, label subsets, panel model limits, licence, energy sensitivity grid, compute)
     has no slide to jump to.

10. **Recap (4) and problem (5) could be one beat.** The recap's only job is to set up "0.87 abroad, 0.154 in
    Jaipur". Consider ending slide 4 with the 0.154 banner so the collapse lands immediately after the Round 1
    success, then slide 5 explains why.

11. **The outline (2) costs time and says nothing.** Keep it only if the department template requires it.

---

## 2. The "why we are good and novel" argument

### Assessment

| What the panel must leave knowing | Is it made? | Where | Verdict |
|---|---|---|---|
| (a) The problem is hard and real | Yes | 3, 5, 15 | Strong. 0.154 banner, the source/target table and the side-by-side images are effective. The motivation slide's stock image carries visible watermarks and says nothing specific; replace it with a Jaipur tile or the energy map. |
| (b) What is new | Late and weak | 21 only | Not made early. The SOTA gap line (7) is the only early hint. The contributions slide lacks the Open Buildings check and the "classical UDA failed" contrast, and mixes a method detail ("hand labels used only to set thresholds") in as a contribution. |
| (c) Why the numbers are credible | Partly | 14, 17, 20 | Protocol and CI are stated. Missing: stability across label subsets, the hand fine-tune check (adding 76 labelled crops gave no reliable gain), and outside energy sanity checks. |

### Honesty risks to fix before the panel sees them

1. **"Label-free adaptation that works where UDA failed" needs a qualifier.** Self-training CrossEarth on
   unlabelled Jaipur tiles is itself unsupervised domain adaptation from a labelled source (WHU), as
   `sota_standouts.md` section 6 already warns. The defensible statement is narrower: *classical UDA from our
   small Western source model failed (0.04 to 0.32); a strong remote-sensing foundation-model source plus
   self-training reached 0.717.* Say "where adaptation from the Western model failed", not "where UDA failed".
2. **0.154 to 0.717 crosses protocols.** 0.154 is all 152 crops at a fixed 0.5 threshold; 0.717 is the test
   half with a calibrated threshold. The asterisk exists, but the conclusion slide presents them as one
   before/after pair. Add "AIRS at its best threshold: 0.174" to the footnote so nobody can say the gap is a
   threshold artefact.
3. **0.717 versus 0.706 is a tie.** The deck already says "about equal" (17, 22), which is correct. Make sure
   no slide or spoken line uses "best" or "beats" for 0.717 versus the 0.706 routes. "Our best score" in the
   slide 22 notes is acceptable only together with "within the confidence interval". Legitimate gains to
   emphasise: +0.040 over CrossEarth's own released weights on the same test (the cleanest head-to-head), and
   about +0.21 over Google's Open Buildings masks.
4. **Unverified numbers on the SOTA chart.** The rural-India 0.61 (mIoU, not IoU, flagged unverified) and the
   Align-and-Segment range are both marked as unverified. A faculty panel will ask about the one bar that is
   flagged. Remove the rural-India bar from the chart (keep it in speech or backup as "loosely comparable"),
   or verify it against the PDF first.
5. **"First".** Every "first" claim must carry "to our knowledge". The contributions slide does this; the
   notes for slide 21 also claim "likely the first city-scale check of Open Buildings in India"; keep the
   hedge if it goes on a slide.
6. **Panel model numbers.** 0.848 is French BDAPPV data. There is no Jaipur panel IoU. The existing-PV figure
   (59 to 94 MWp) must always be called a lower bound, as slide 20 does.

### Proposed contribution slide (place right after State of the art)

**Title: What this work adds**

1. **A hand-labelled roof test set for an Indian city.** 187 reviewed crops of Jaipur at 26.6 cm/px, split by
   tile into calibration and test halves and never used for training. To our knowledge, the first
   hand-labelled urban roof test set for an Indian city; it also gives a hand-labelled check of Google Open
   Buildings in Jaipur (0.50 IoU).
2. **Label-free adaptation where the Western model could not be adapted.** Every route from the AIRS model
   stayed below 0.32 IoU. Self-training a remote-sensing foundation model (CrossEarth) on unlabelled Jaipur
   tiles reaches 0.717 (95% CI about 0.69 to 0.75), up from 0.677 for its released weights.
3. **Calibrated pseudo-labels for CrossEarth.** Its outputs lie between 0.27 and 0.73, so standard cut-offs
   fail. We set roof at or above 0.50 and background at or below 0.30 on the calibration half (82% and 98.6%
   precise).
4. **A finding: the source model mattered more than the adaptation method.** Self-trained CrossEarth (0.717),
   its small ResNet-34 student (0.706 ± 0.005) and a model trained on shifted Open Buildings footprints
   (0.706) are within the confidence interval of each other; the label-free routes need no footprint database.
5. **Pixels to energy, with honest uncertainty.** 2.2 to 2.4 GWp and 3.4 to 3.7 TWh/yr of technical potential
   over 168 km2 at 50% usable roof. Segmentation contributes about 2% error; the unmeasured usable-roof share
   (1.3 to 2.9 GWp over 0.30 to 0.60) dominates.

Footer, small: *An application and evaluation contribution. CrossEarth, self-training and distillation are
existing methods; the setting, the test set and the measurements are ours.*

### Proposed one-sentence takeaways

- **Title slide subtitle (under "Part 2: Adapting to Indian cities"):**
  "A Western-trained roof model scores 0.154 IoU on Jaipur; self-training a foundation model on unlabelled
  Jaipur imagery reaches 0.717 on hand-labelled roofs and supports a 2.2 to 2.4 GWp rooftop solar estimate."
- **Conclusion slide, top line:**
  "Without any Jaipur training labels, rooftop segmentation went from 0.154 to 0.717 IoU on a hand-labelled
  Indian test set, and the main uncertainty in Jaipur's 2.2 to 2.4 GWp rooftop potential is now the
  usable-roof share, not the model."
- **Spoken closing line (optional):**
  "The algorithm pieces are known; what we contribute is a fair Indian test set, an adaptation recipe that
  works where the Western model could not be adapted, and an energy number whose error we can explain."

### Proposed "Why the numbers can be trusted" content

Either a short slide after the data slide, or a strip on the results slide:
- Split by tile: no tile appears in both halves; thresholds and cut-offs chosen on the calibration half only.
- Test crops never used for training. Adding 76 hand-labelled crops for fine-tuning gave no reliable gain, so
  the hand labels are not a hidden advantage.
- 95% bootstrap CI over crops: about ±0.03. The 0.717 is one run; the student has three seeds (± 0.005).
- Stable across label quality: 0.715 on all 187 reviewed crops, 0.726 on the 166 best; the gap to the
  footprint route is about 0.01 on every subset, so the ranking does not depend on which crops are kept.
- Energy: segmentation area bias is measured on hand labels (calib and test halves give the range ends); the
  capacity density (about 13 to 14 MW per km2 in a dense core) is higher than city-wide figures from
  Greenpeace 2018 (Hyderabad, Chennai) and CSTEP (Raipur), which is plausible for a dense core but not
  proven. These outside figures are taken from the handoff file; confirm the citations before they go on a
  slide.

---

## 3. Likely panel questions by section

"Answered" means the deck (slides or notes) already contains the answer the presenter can point to.

### Motivation and problem (3 to 6)

| Question | Answered? | Where / what to add |
|---|---|---|
| Why Jaipur, and why only part of it (168 to 175 km2)? | No | Add a sentence to notes: tile availability, area covered relative to the municipal area. |
| Where does the imagery come from, and is its use permitted? | Partly | Future plan says licence unresolved. Prepare a backup slide; expect this from any faculty panel. |
| Why not simply label some Jaipur roofs and train supervised? | Partly | Notes for 19 and `sota_standouts.md` (76-crop fine-tune gave no reliable gain). Put it on a slide or backup. |
| Is 0.154 a fair baseline or just a bad threshold? | No | Best-threshold AIRS score is 0.174; add to the footnote. |
| Why is "Distil into a small U-Net" an objective if the city run uses CrossEarth? | No | Reword objective 4 (section 5). |

### State of the art and data (7, 8, 14)

| Question | Answered? | Where / what to add |
|---|---|---|
| Is there really no Indian roof dataset? | Partly | Gap line on 7. Add "to our knowledge" and name what was found (rural India study, DSM-based city studies) in notes. |
| Why compare your Jaipur IoU with WHU and Inria numbers? | Yes | "Scale only, not a ranking" caption. |
| Who labelled the crops, how, and how consistent are they? | Partly | 14 says 3 annotators; 19 shows area-ratio disagreement. No inter-annotator IoU yet (future plan). |
| 187 or 152 crops? Which numbers use which? | No | Slide 8 shows both. State one headline protocol and put the subset table in backup. |
| Is 76 test crops enough? | Partly | CI about ±0.03 answers it; say so explicitly. |
| Were crops chosen to make the model look good? | Partly | Qualitative slide says "chosen for variety". Explain how the 152/187 crops were sampled (random within tiles or hand-picked) in notes. |

### Method (9 to 12)

| Question | Answered? | Where / what to add |
|---|---|---|
| What exactly did you build versus download? | Partly | 10 shows frozen vs trained. The contribution slide footer should state it plainly. |
| Is self-training CrossEarth not just UDA? Why did it work when your UDA did not? | Partly | Notes on 21 hint at it. Prepare: the source model is the difference (foundation model trained on WHU vs a small AIRS U-Net predicting 5.7% roof against 28%). |
| Did you tune the cut-offs on the test set? | Yes | 11, 12, 14: calib half only. |
| Why 0.30 and 0.50? Sensitivity? | Partly | Precision figures given; no sensitivity to other cut-offs. Have one number ready or say it was not swept. |
| Why does the student beat its teacher? | No | Have an answer ready (soft targets, TTA, smoothing of teacher noise), or drop the claim from the slide. |
| Compute cost? | Yes | 65 min on one V100. City-run time is not stated. |
| 8,920 tiles on slide 9 versus 9,072 crops in the city pass? | No | Different sets (training vs inference); say so in notes. |

### Results (15 to 19)

| Question | Answered? | Where / what to add |
|---|---|---|
| Is 0.717 actually better than 0.706? | Yes | "About equal", CI and one run are stated. Keep it that way. |
| Only one seed for the headline model? | Yes | Stated; second seed in future plan. |
| How does DUDA compare on its own benchmark? Did you implement it correctly? | Partly | "Our implementations, not the authors' numbers." Be ready to say what was and was not reproduced. |
| Why is TTA allowed? | Partly | Listed as helping (+0.010). Say it is applied identically to all compared models. |
| What does 0.71 IoU mean in practice for area? | Partly | Area bias 1.07 to 1.17 is used in energy but not shown in results. Add one line. |
| Why are dense and cluttered crops at 0.48 and 0.32? | Yes | 18 and 19. |
| Is the remaining error a model problem or a label problem? | Yes | 19: edge band and annotator difference. |

### Energy (13, 20)

| Question | Answered? | Where / what to add |
|---|---|---|
| How did you validate the GWp figure? | No | No ground truth exists; add the outside density comparison and say it plainly. |
| Where does k_usable 0.50 come from? | Partly | "Assumed". The chart labels a 0.33 row as "only verified Indian source (Bhopal)" while the text uses 0.30; align and cite. |
| Is 10 m2 per kWp double-counting row spacing if k_usable already includes it? | No | Open item in the handoff. Prepare an answer before the talk. |
| Why PVOUT x 0.95 and not PVOUT x PR? | Yes | 13. |
| How much rooftop PV is already installed, and how good is the panel detector on Jaipur? | Partly | 59 to 94 MWp lower bound; no Jaipur panel labels. Make sure nobody quotes 0.848 as Jaipur accuracy. |
| Technical potential versus what can actually be installed? | Yes | Notes on 20. |
| What is a worked example for one roof? | No | Handoff has one (35.4 m2 usable, 3.5 kWp, 5.5 MWh/yr). Put it on the pixels-to-energy slide or backup. |

### Contributions and future (21 to 23)

| Question | Answered? | Where / what to add |
|---|---|---|
| What is the novel contribution, in one sentence? | Late | Section 2 wording, early in the talk. |
| Is this publishable? Where? | No | Venues are listed in `sota_standouts.md`; keep in notes only, and mention the licence blocker. |
| Will you release the test set? | Yes | Future plan, conditional on licence. |
| Does it generalise to another Indian city? | Yes | Future plan, honestly stated as untested. |

---

## 4. Proposed final slide order

Target: 16 talking slides plus title, references and thank you; about 50 to 55 seconds each for 14 minutes.

### Main talk

| New # | Title | Single message | Source |
|---|---|---|---|
| 1 | Energy generation estimation from satellite images, Part 2: Adapting to Indian cities | One-sentence takeaway as subtitle (section 2); the panel knows the result before slide 2. | 1 + new subtitle |
| 2 | Outline (optional) | Keep only if required by the template; otherwise cut. | 2 |
| 3 | Motivation | India needs city-wide rooftop solar maps and surveys cannot produce them. | 3, replace watermarked stock image |
| 4 | From Round 1 to Jaipur | Our Round 1 roof model scored 0.87 abroad and 0.154 on Jaipur. | 4 + 0.154 banner from 5 |
| 5 | Why Jaipur is hard | Jaipur roofs are 23x smaller, crowded, off-nadir and unlabelled. | 5 (without the duplicated banner) |
| 6 | Objectives | Segment Jaipur roofs with no Jaipur training labels, test them fairly, and turn them into energy with an error budget. | 6, objective 4 reworded |
| 7 | State of the art and the gap | Strong results need target labels, and no hand-labelled urban Indian roof benchmark exists to our knowledge. | 7, rural-India bar removed |
| 8 | What this work adds | The five contributions, stated before any method detail. | New (section 2) |
| 9 | Data and fair testing | AIRS source, Jaipur target, and a hand-labelled Jaipur test split by tile that no model trains on. | 8 + 14 merged |
| 10 | Method overview | Two label-free models from one foundation-model teacher, a footprint comparison route, and a city run. | 9, arrows corrected |
| 11 | Self-training CrossEarth with calibrated pseudo-labels | CrossEarth's outputs need calibrated cut-offs; only adapters and head are trained, in about an hour. | 10 (as inset) + 11 + 12 merged |
| 12 | What failed: adapting the Western model | Every adaptation from the AIRS model stayed below 0.32 because it was badly calibrated for Jaipur. | 15, footprint sentence removed |
| 13 | Results on hand-labelled Jaipur roofs | Label-free self-training reaches 0.717, equal within the CI to the 0.706 routes, and 0.21 above Open Buildings. | 17 + route lines from 16 + robustness line |
| 14 | Qualitative examples | The model follows visible roofs better than Open Buildings; dense and cluttered areas remain hard. | 18 |
| 15 | Where the remaining error is | 93% of errors are at roof edges; ignoring a 3 px band gives 0.776, so labels and resolution limit the score. | 19 |
| 16 | From roof pixels to energy | Area, usable share, 10 m2 per kWp and PVOUT turn pixels into kWh, with a one-roof worked example. | 13, moved |
| 17 | Jaipur rooftop solar potential | 2.2 to 2.4 GWp, 3.4 to 3.7 TWh/yr at 50% usable roof; the usable share, not the model, dominates the error. | 20 + one sanity-check line |
| 18 | Conclusion | The takeaway sentence, then problem, what we did, result in three columns with consistent route names. | 22 |
| 19 | Future plan | What would make the result trustworthy: second seed and city, licensed imagery, panel labels, measured usable share. | 23 |
| 20 | References | Verify the two flagged entries (Clark et al. arXiv id, Align and Segment numbers) or remove them. | 24 |
| 21 | Thank you | | 25 |

The old contributions slide (21) is replaced by new slide 8; the conclusion recalls it in one line.
If time is still tight, move slide 11's CrossEarth inset to backup and drop the outline.

### Backup (Round 2 first, then Round 1)

| # | Title | Single message |
|---|---|---|
| B1 | Ablations | TTA helped (+0.010); ensembles, MiT-B2, edge loss and 76-crop fine-tuning gave no gain; DINOv3 and SAM refinement were worse. (from 16) |
| B2 | The footprint route | Open Buildings sits about 7 px south and 3 px west of the roofs; shifting it adds about 0.04 IoU, but it needs a footprint database. (image from 16) |
| B3 | Label-quality subsets | All 187: 0.715; best 166: 0.726; keep+maybe 180: 0.720; the gap to the footprint route stays about 0.01 everywhere. |
| B4 | Does adding hand labels help? | Fine-tuning on 76 hand crops gave no reliable gain, which is why hand labels are used only for evaluation and calibration. |
| B5 | Teacher probability histogram | Full histogram with the 64% / 15% / 21% split, if the merged slide 11 keeps only a small version. |
| B6 | Energy sensitivity grid | k_usable 0.30 to 0.60 by 10 to 12 m2 per kWp; low end about 1.0 GWp at 12 m2 per kWp; the k_usable source. |
| B7 | Energy sanity checks | Our density versus published city studies, with citations verified. |
| B8 | Existing rooftop PV | 59 to 94 MWp lower bound; no Jaipur panel labels; 0.848 is French data. |
| B9 | Imagery licence and data release | Current tiles' licence is unresolved; plan to rerun on licensed imagery before release or publication. |
| B10 | Compute and run details | Training tiles (8,920), city pass (9,072 crops, 52.9 km2 raw roof), hardware and time. |
| B11 onward | Round 1 material | Existing slides 27 to 39 unchanged. |

---

## 5. Consistency and polish issues found while reviewing

These are not storyline issues but a panel will notice them.

1. **Slide 9 arrows contradict the notes.** The bottom-row arrow runs from the footprint ResNet (0.706) into
   "City run: CrossEarth", and a dashed "label-free route" connects the student to the city run. The handoff
   says the city run uses self-trained CrossEarth and the arrow should come from it, solid.
2. **Slide 6 objective 4** ("Distil into a small U-Net for a city-wide run") no longer matches what was done.
   Suggested: "Distil into a small student for cheaper city-scale runs, and compare it with the full model."
3. **Slide 6 objective 2** says 152 crops; slide 8 says 187 reviewed crops and a 76/76 split. Choose one
   headline protocol (recommended: keep 152-crop / 76-test as the headline, because every chart uses it) and
   present 187 / 166 as a robustness check.
4. **Crop-set mixing.** The handoff proposes slide-20 bars on the 166 best crops (CrossEarth zero-shot 0.655,
   0.689 with TTA; footprint ResNet + TTA 0.714; student 0.706; ours 0.726), while the deck charts use the
   152-crop protocol (0.677, 0.706, 0.717). Do not mix the two sets on one chart, and use the same
   CrossEarth zero-shot number everywhere the protocol is the same.
5. **Slide 20 chart** labels a k_usable 0.33 row as "only verified Indian source (Bhopal)", while the text box
   and notes use 0.30 as the low end. Align the chart and the text.
6. **Slide 15** chart says "Eight self-training arms (A to M)"; the notes say nine. Align.
7. **Slide 16** names Route B and Route C with no Route A; slide 22 says "2 routes" with a different meaning.
8. **Slide 1** has `Date: [DATE]`.
9. **Slide 3** stock image shows stock-site watermarks; **slide 4** has a "Made with Napkin" badge. Both look
   unfinished to a panel.
10. **Slide 7** chart places "Ours: Jaipur test half 0.717" between other datasets' bars; the caption says
    "for scale only", but consider a visually separate marker (a vertical line, as slide 15 does) so it does
    not read as a ranking.
11. **References** still contain "arXiv id to verify" (Clark et al.) and "numbers unverified" (Align and
    Segment). Verify or drop before the talk.
12. **Typography.** Slide titles switch between serif (Outline, Datasets, Contributions, Future plan) and sans
    (Problem statement, Conclusion), and some titles are underlined. A single title style would make the deck
    look finished.
