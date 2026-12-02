# Round 2 presentation: slide-by-slide spec

Written 2026-11-24 from `docs/report/ppt_slides_v2.md` and the repo files listed below. Every number on a
slide is traced to a repo file in "Traceability by slide", after the backup table. A dagger (†) marks anything not
found in the repo or flagged as unverified there; every dagger is listed in "Unverified" at the end.

**Main sources used:** `docs/report/sota_standouts.md` (SOTA), `docs/report/experiments_digest.md` (digest),
`docs/report/lit_review.md` (lit), `HANDOFF.md`, `experiments/2026-11-22-crossearth-hand-scoring/README.md`
(crossearth README), `experiments/2026-11-20-toward-higher-iou/README.md` (toward README),
`experiments/2026-11-19-hand-label-model-scoring/README.md` (hand README),
`experiments/2026-09-11-d16-capacity/README.md` (d16 README), `diagnostics/hand_labels/models_r12b2_152.md`
(152 table), `experiments/2026-11-20-solar-with-negatives/README.md` (solar-neg README),
`docs/research_2023_2026.md`, `README.md`, `solar_panel/README.md`, `scripts/d16_capacity_estimate.py`.

**Wording rules (kept from v2, apply to every slide and every spoken line)**
- Say "no Jaipur labels used for training". Never say "zero labels", and never use "label-free" on its own.
- Put "to our knowledge" before any "first".
- Never say "we beat SOTA" across datasets. Cross-dataset rows are "scale only".
- Say "our run of DUDA" and "the AIRS source model", never "DUDA scores X".
- Use one energy figure everywhere: 5.3 to 6.0 GWp and 8.2 to 9.3 TWh/yr, always stated with its 60% usable-roof assumption.
- 0.717 is a single run. The CI on the 76 test crops is about ±0.03, so 0.717 vs 0.706 is "about equal".
- 0.154, 0.274 and 0.317 come from a different protocol (all 152 crops, fixed 0.5 threshold) than 0.499, 0.664,
  0.677, 0.706 and 0.717 (76-crop test half, threshold chosen on calib). Whenever they share a slide, mark the protocol.

**Three corrections to the v2 draft (applied below; reasons in "Decisions for the presenter")**
1. **The energy figure does not come from the CrossEarth route.** It comes from the ResNet-34 trained on shifted
   Open Buildings labels, divided by its hand-measured area bias. The repo has no city run of the CrossEarth student
   or of self-trained CrossEarth.
2. **v2 merges two different students.** "0.706 ± 0.005" is the student trained on CrossEarth soft maps, with TTA
   (0.696 ± 0.005 single pass). "Matches the teacher in one pass, 8x cheaper" belongs to `st_soft_fuse08`, which came
   out of the Open Buildings route.
3. **The k_usable sensitivity row is mislabelled.** 2.91 to 3.29 GWp is the k_usable 0.33 row. It is not Bhopal's 0.30.

---

### Slide 1: Energy Generation Estimation from Satellite Images
Action: EDIT
Template: existing 1 (same title slide; only the date line and the subtitle change)
On-slide text:
- Energy Generation Estimation from Satellite Images
- Part 2: Adapting to Indian cities
- [Names, roll numbers, guide: as on existing slide 1]
- B.Tech CSE, LNMIIT · [DATE]
Figure: none (keep existing background and logo)
Speaker notes: Good morning. In the first round we showed two models, one for rooftops and one for solar panels, both trained on foreign data. Today we show what happened when we moved them to Jaipur, and how we adapted them without using any Jaipur labels for training. At the end we turn the roof maps into an energy estimate for the city.

---

### Slide 2: Outline
Action: KEEP
Template: existing 2 (unchanged)
On-slide text: [unchanged from existing slide 2. If it lists Round-1 sections, use this list instead (see Decisions 13):]
- Motivation and recap
- Problem and objectives
- State of the art and datasets
- Method: from foundation model to Jaipur roofs
- Experiments and results
- Energy estimate for Jaipur
- Contributions, conclusion, future plan
Figure: none
Speaker notes: This is the flow for today. We start with a short recap of Round 1 and the problem we hit when we moved to Jaipur. Then we explain the method and show the results on hand-labelled Jaipur roofs. We finish with the energy estimate for the city and our plan for next steps.

---

### Slide 3: Why Estimate Rooftop Solar from Satellite Images?
Action: EDIT
Template: existing 3 (same motivation slide; two bullets added)
On-slide text:
- India is pushing rooftop solar (PM Surya Ghar, 2024)†
- Planners lack a city-wide map of rooftop potential
- Manual surveys do not scale to millions of roofs
- Imagery exists, but no open tool turns it into kWp and kWh/yr
- Models trained on Western data break on Indian roofs
- Indian roofs: small, flat, dense, cluttered with water tanks
Figure: none (keep existing image if there is one)
Speaker notes: India has a national push for rooftop solar, but a planner still cannot see which parts of a city have the most usable roof. Surveying roof by roof does not scale. Satellite and aerial imagery already covers our cities, so a model can do the measuring. The catch, which is the subject of this round, is that models trained on Western cities do not work on Indian roofs.

---

### Slide 4: Recap of Round 1
Action: EDIT
Template: existing 8 "Pipeline Overview" (keep its pipeline diagram and add one results strip under it)
On-slide text:
- Roof model: IoU 0.8664 (full AIRS test)
- Panel model: IoU 0.8484 (BDAPPV test)
- Trained on New Zealand and France data
Figure: existing slide 8 diagram, unchanged; the three lines above go in a strip of three boxes under it
Speaker notes: In Round 1 we built a two-stage pipeline: a U-Net with a ResNet-34 encoder finds roofs, and a second model finds solar panels on them. The roof model scored 0.8664 IoU on the full AIRS test set from Christchurch, New Zealand. The panel model scored 0.848 on the French BDAPPV test set. Both numbers are on foreign data, and that is where this round starts.

---

### Slide 5: Problem Statement
Action: REPLACE (existing 4)
Template: existing 4 (same slot and title style; body becomes a statement plus a table)
On-slide text:
> Estimate rooftop solar potential for an Indian city when no labelled training data exists for that city.

| Factor | AIRS (source) | Jaipur (target) |
|---|---|---|
| Resolution | 7.5 cm/px | 26.6 cm/px (3.55x coarser) |
| Median building | 21,084 px | 913 px (23x smaller) |
| Roof share of image | 7.7% | 28.2% |
| Touching a neighbour | n/a | 78% |
| Imagery | Orthorectified aerial | Off-nadir tiles |
| Training labels | Full masks | None |

- AIRS model on Jaipur hand-drawn roofs: **0.154 IoU**
Figure: none
Speaker notes: The problem is simple to state: estimate rooftop solar for an Indian city when no one has labelled that city. The table shows why our Round-1 model fails there. Jaipur pixels are about 3.5 times coarser, buildings are 23 times smaller in pixels, and 78% of buildings touch a neighbour. When we ran the AIRS model on Jaipur it predicted about 5.7% roof where the true share is about 28%, and it scored only 0.154 IoU against hand-drawn roofs.

---

### Slide 6: Objectives
Action: REPLACE (existing 5)
Template: existing 5 (numbered-list layout)
On-slide text:
1. Segment Jaipur roofs with no Jaipur labels used for training
2. Test honestly on 152 hand-labelled Jaipur crops
3. Compare source-only, image translation, UDA, weak labels, foundation models
4. Distil into a small U-Net for a city-wide run
5. Turn roof pixels into kWp and kWh/yr, with an error budget
Figure: none
Speaker notes: Our objective changed from "segment roofs" to "segment Indian roofs without Indian training labels". To know whether anything works, we needed a fair test, so we hand-labelled 152 crops of Jaipur and kept our headline models from ever training on them. We then compared every family of methods on the same roofs. Finally, the roof map has to become an energy number, together with an honest error bar.

---

### Slide 7: State of the Art
Action: REPLACE (existing 6 and 7, merged into one slide)
Template: existing 6 (the first literature slide; existing 7 goes to backup)
On-slide text:

| Setting | Best known IoU | Target-region labels |
|---|---|---|
| Supervised, Inria (UANet / UAGLNet) | 0.831 / 0.837 | Thousands |
| Supervised, WHU | about 0.92 | Thousands |
| Zero-shot Grounded-SAM, WHU | about 0.71 | None |
| Rural India, supervised (Rangdal 2025) | 0.61 mIoU† | Hand labels |
| **Ours, urban Jaipur** | **0.717** | **None used for training** |

- Also relevant: CrossEarth (foundation model), OMAF (CVPR 2026), DUDA (WACV 2026)
- *Different datasets: for scale only*
Figure: none
Speaker notes: The best numbers in building segmentation, around 0.83 on Inria and 0.92 on WHU, come from models trained on thousands of labels from the same region. Without target labels, a zero-shot foundation-model pipeline reaches about 0.71 on WHU. In 2026, OMAF at CVPR showed that correcting shifted footprint labels helps a lot, and DUDA is a recent domain-adaptation method that we also ran ourselves. We found very little work on Indian rooftops and no public hand-labelled benchmark for an Indian city, and the last row is for scale, not a ranking.

---

### Slide 8: Datasets: Source vs Target
Action: EDIT
Template: existing 11 (dataset slide; split it into two columns)
On-slide text:

| AIRS (source) | Jaipur (target) |
|---|---|
| Christchurch, New Zealand | Jaipur, India |
| 7.5 cm/px aerial | 26.6 cm/px, 16 tiles, about 175 km² |
| 857 train + 94 val images, full masks | No training labels |
| | 152 hand-labelled crops (512 x 512) |
| | Split by tile: 76 calib / 76 test |
| | 523,283 Open Buildings footprints (weak) |

Figure: one AIRS crop and one Jaipur crop side by side at the same ground size (from existing slide 11 or a new export)
Speaker notes: On the left is our source data, AIRS, with full roof masks. On the right is Jaipur: 16 large tiles covering about 175 square kilometres at 26.6 cm per pixel, with no labels. We hand-drew roofs on 152 crops of 512 by 512 pixels and split them by tile into a calibration half and a test half, so no tile appears in both. Google's Open Buildings gives about half a million footprints for the area, but they are footprints, not roofs, and they are shifted, so we use them only as weak labels in one branch.

---

### Slide 9: Methodology Overview
Action: NEW
Template: existing 8 (Pipeline Overview), because it already has a box-and-arrow style
On-slide text: [box labels only, as in the figure below]
Figure: a box-and-arrow diagram drawn on the slide. It has **two branches from the teacher, not one chain**:
```
[AIRS model] --X--> fails on Jaipur (0.154*)

[CrossEarth, trained on WHU, frozen DINOv2 + adapters]
        | zero-shot on 8,920 unlabelled Jaipur tiles
        v
[Teacher probability maps]  (0.677 with TTA)
   |                                   |
   | (a) calibrated hard               | (b) soft maps
   |     pseudo-labels + ignore band   |
   v                                   v
[Self-train adapters + head]     [ResNet-34 U-Net student]
   0.717                            0.706 ± 0.005

[Open Buildings footprints, shifted 7 px S / 3 px W] --> [ResNet-34 U-Net] 0.706
        --> [City run, 168 km²] --> [Roof area / hand area bias] --> [GWp, TWh/yr]

[Student (b)] - - dashed - - > [City run]   label: "next step"

Footnote: *all 152 crops, fixed 0.5 threshold. Other scores: 76 test crops, threshold from calib.
```
Speaker notes: This is the whole method on one slide. The AIRS model fails, so we start from CrossEarth, a remote-sensing foundation model already trained on the WHU building dataset. We run it on about 8,900 unlabelled Jaipur tiles and use its outputs in two ways: as hard pseudo-labels to self-train its own adapters, which gives 0.717, and as soft targets for a small ResNet-34 student, which gives 0.706. In parallel, a ResNet-34 trained on shifted Open Buildings footprints also reaches 0.706, and that model produced today's city-wide energy number. Running the city with the CrossEarth student is the next step.

---

### Slide 10: Methodology: Calibrated Pseudo-labels and Self-training
Action: NEW
Template: existing 12 (image plus bullets layout; its content goes to backup)
On-slide text:
- CrossEarth outputs sit in a narrow band, about 0.27 to 0.73
- So default cut-offs fail; we set them on the 76 calib crops
- Roof if teacher ≥ 0.50 (82% precise); background if ≤ 0.30 (98.6% precise)
- In between: ignored (16% of pixels)
- Train only adapters and head; DINOv2 backbone frozen
- 6,000 iterations, one V100, about 65 minutes
Figure: a simple diagram: a teacher probability axis from 0 to 1, shaded green at ≥ 0.50 (roof), grey from 0.30 to 0.50 (ignored), blue at ≤ 0.30 (background), with the 0.27 to 0.73 band bracketed. Drawn from these numbers; no file needed.
Speaker notes: CrossEarth does not output clean 0-to-1 probabilities. Because of how its head works, background sits near 0.27 and the most confident roof near 0.73, so a standard cut-off like 0.25 or 0.75 marks almost everything as uncertain. We set the two cut-offs on the calibration crops instead: above 0.5 we call it roof, which is right 82% of the time, and below 0.3 we call it background, which is right 98.6% of the time. Pixels in between are ignored during training. We then fine-tune only the small adapter layers and the head, with the large backbone frozen, which takes about an hour on one V100.

---

### Slide 11: Methodology: From Pixels to Energy
Action: EDIT
Template: existing 10 (the Round-1 energy slide; replace its formulas and constants)
On-slide text:
- Roof area: A = pixel count x GSD², GSD = 0.266 m
- Capacity: P = A x k_usable x η x 1 kW/m²
- k_usable = 0.60 (usable roof share, assumed); η = 0.20
- Energy: E = P x PVOUT x 0.95 (rooftop derate)
- PVOUT for Jaipur: 1,627 to 1,641 kWh/kWp/yr (Global Solar Atlas)
- Not PVOUT x PR: that counts losses twice (22.5% too low)
Figure: a simple chain: [roof pixels] -> [m²] -> [usable m²] -> [kWp] -> [kWh/yr], with each constant written on its arrow
Speaker notes: Each roof pixel covers 0.266 by 0.266 metres, so counting pixels gives area. We assume 60% of a roof can carry panels and that panels convert 20% of sunlight, which at the standard 1 kW per square metre gives capacity in kWp. Yearly energy is capacity times Jaipur's PVOUT from the Global Solar Atlas, about 1,630 kWh per kWp, times 0.95 for rooftop losses. We do not also multiply by a performance ratio, because PVOUT already includes those losses and doing it twice would underestimate by about 22%.

---

### Slide 12: Experiments: Test Protocol
Action: NEW
Template: existing 11 (dataset/table layout)
On-slide text:
- 152 hand-drawn crops from all 16 tiles, 3 annotators
- Split by tile: 76 calib / 76 test
- Calib half sets thresholds and cut-offs; test half only scores
- Headline models never trained on these crops
- 95% CI by crop bootstrap: about ±0.03
- Older baselines: all 152 crops, fixed 0.5 threshold (marked separately)
Figure: a simple diagram: a 4 x 4 grid of the 16 tiles, 8 coloured "calib" and 8 coloured "test", with tiles 1-1, 2-2 and 4-3 marked "held out from weak-label training"
Speaker notes: Before this round, every Jaipur score compared the model with Open Buildings, which was also the training label, so it measured agreement, not accuracy. We fixed that by hand-labelling 152 crops spread over all 16 tiles, split by tile so no tile is in both halves. The calibration half is used only to pick thresholds and cut-offs, and the test half only to report IoU, with a bootstrap confidence interval of about plus or minus 0.03. A few early baselines were scored on all 152 crops at a fixed 0.5 threshold, and we always label those separately.

---

### Slide 13: Experiments: What Failed
Action: NEW
Template: existing 18 (the Round-1 results slide with a metric table)
On-slide text:

| Hand IoU, all 152 crops, fixed 0.5 threshold | IoU |
|---|---|
| AIRS source model, no adaptation | 0.154 |
| Eight self-training arms (A to M) | 0.04 to 0.13 |
| Best self-training arm (R) | 0.317 |
| Our run of DUDA (WACV 2026) | 0.274 |

- Image-style fixes (FDA, histogram matching): worse than no adaptation*
- AdaBN: small gain, far below weak labels*
- *Scored against Open Buildings, not hand roofs (Sept)
Figure: none
Speaker notes: First, what did not work. Every method that adapts from the AIRS model stays below about 0.32 on hand-drawn roofs: nine self-training arms and our own run of DUDA, a 2026 domain-adaptation method. Changing image colours with FDA or histogram matching made things worse than doing nothing. A large part of the problem is calibration: the AIRS model predicts about 6% roof where the city has 28%. These are our implementations starting from a small Western source model, so they are not the authors' numbers.

---

### Slide 14: Experiments: What Worked
Action: NEW
Template: existing 18 (results table layout)
On-slide text:

| Route (76 test crops, calib threshold) | Test IoU |
|---|---|
| ResNet-34 on Open Buildings, shifted 7 px S / 3 px W, + TTA | 0.706 |
| ResNet-34 student on CrossEarth soft maps, + TTA, 3 seeds | 0.706 ± 0.005 |
| Self-trained CrossEarth, + TTA (1 run) | 0.717 |

- Helped: label shift +0.038 (3 seeds); TTA +0.010
- No gain: seed ensembles, MiT-B2, edge-weighted loss, 76-crop fine-tune
- Worse: DINOv3 encoder; SAM-refined teacher (12 of 12 settings)
Figure: none
Speaker notes: Two routes worked, and they end up in the same place. The first trains a ResNet-34 on Open Buildings footprints after shifting them 7 pixels south and 3 west to sit on the visible roofs; the shift alone adds about 0.04 IoU on every seed. The second uses only the CrossEarth foundation model and unlabelled Jaipur tiles, and reaches 0.706 with a small student and 0.717 when CrossEarth itself is self-trained. Bigger encoders, ensembles of seeds, an edge-weighted loss and fine-tuning on 76 hand crops did not move the score beyond noise. Refining the teacher with SAM made it worse in all 12 settings we tried.

---

### Slide 15: Results vs Baselines
Action: NEW
Template: existing 18 (results slide: table on the left, figure on the right)
On-slide text:

**A. Same 76 test crops, threshold from calib**

| Method | Test IoU |
|---|---|
| Google Open Buildings masks | 0.499 |
| CrossEarth zero-shot, + TTA | 0.677 |
| ResNet-34, shifted Open Buildings | 0.706 |
| ResNet-34 student, CrossEarth maps | 0.706 ± 0.005 |
| **Self-trained CrossEarth** | **0.717** |

- 0.717 is one run; CI about ±0.03, so about equal to 0.706
- **B. Older protocol (all 152 crops, 0.5):** AIRS source 0.154 · our run of DUDA 0.274
- **C. Scale only (different data):** 86% of Inria supervised (0.831)
Figure: `progression.png` (from `docs/report/figs/`)
Speaker notes: On the same 76 test crops, self-training lifts CrossEarth from 0.677 to 0.717, and we are 0.22 above Google's own Open Buildings masks. The 0.717 and the two 0.706 models are about equal: the gap is inside the confidence interval of about 0.03, and 0.717 is one run. Line B is from an older protocol, so read it as context only. Against supervised Western results we are at about 86% of the Inria best, but that is a different dataset with thousands of labels, so it shows scale, not a head-to-head.

---

### Slide 16: Results: Qualitative Examples
Action: NEW
Template: existing 17 (figure-heavy panel slide; fix the clipping issue, do not copy it)
On-slide text:
- [Row and column captions taken from `qualitative.png` once it exists]†
- Suggested if the figure fits: rows "dense old city, planned colony, mixed area"; columns "image · hand label · Open Buildings · ours"
Figure: `qualitative.png` (from `docs/report/figs/`)
Speaker notes: Here are a few test crops. Open Buildings footprints sit a few pixels off the visible roofs and miss some buildings. Our model follows the roofs in the image much more closely. Most of the remaining mistakes are at roof edges and where neighbouring roofs touch, which the next slide measures.

---

### Slide 17: Results: Why Below Supervised SOTA
Action: NEW
Template: existing 18 (results layout: bullets on the left, figure on the right)
On-slide text:
- 93% of wrong pixels lie on roof edges (0.706 U-Net)
- Ignoring a 3 px (80 cm) edge band: 0.706 rises to 0.776
- Roofs are 23x smaller than in AIRS; 78% touch a neighbour
- Off-nadir imagery: footprints sit 1.6 to 2 m off the roofs
- Annotators differ (area ratio 1.02 vs 1.24 to 1.37)
- 76 hand labels for fine-tuning: no reliable gain
Figure: `edge_band.png` (from `docs/report/figs/`)
Speaker notes: Why are we near 0.71 and not 0.83 or 0.92? Almost all of the error is on the boundaries of roofs the model did find, not on missed or invented buildings. If we forgive a 3-pixel band, about 80 centimetres, around every roof edge, IoU rises from 0.706 to 0.776. Jaipur roofs are tiny and crowded, the imagery is taken at an angle so roofs and footprints do not line up, and even our three annotators draw edges differently. Adding 76 hand-labelled crops for fine-tuning did not reliably help, so a few labels do not close this gap.

---

### Slide 18: Results: Jaipur Energy Estimate
Action: NEW
Template: existing 10 (energy slide, after it is reused for slide 11; duplicate the layout)
On-slide text:
- Technical potential, 60% usable roof assumed (168 km² processed):
- **5.3 to 6.0 GWp · 8.2 to 9.3 TWh/yr**
- Minus existing rooftop PV: 5.20 to 5.89 GWp

| Usable roof share | Capacity (GWp) | Energy (TWh/yr) |
|---|---|---|
| 0.60 (used) | 5.29 to 5.98 | 8.2 to 9.3 |
| 0.50 | 4.41 to 4.98 | 6.8 to 7.7 |
| 0.33 | 2.91 to 3.29 | 4.5 to 5.1 |

- Usable roof share: about 68% of the error budget (September budget)
Figure: `energy_sensitivity.png` (from `docs/report/figs/`)
Speaker notes: Over the 168 square kilometres we processed, the technical potential is about 5.3 to 6 GWp, or 8.2 to 9.3 terawatt-hours a year, if 60% of roof area can take panels. This number comes from the Open Buildings ResNet-34 run over the whole city, corrected by how much it over-predicts area on our hand-labelled crops; the two halves of the test set give the two ends of the range. The biggest unknown is not the model but the usable-roof share: at 33% the capacity roughly halves, and in our error budget that one assumption was about two-thirds of the variance. Existing rooftop panels, which our panel model finds, take off less than 0.1 GWp. This is technical potential, not a forecast of what will be installed.

---

### Slide 19: Our Contributions
Action: NEW
Template: existing 5 (list layout)
On-slide text:
- Hand-labelled roof test set for an Indian city (to our knowledge, the first)
- Open Buildings checked against real roofs: 0.50 IoU
- Self-trained CrossEarth with calibrated pseudo-labels: 0.677 to 0.717
- Small student: 0.706 ± 0.005 (3 seeds), no footprints needed
- Both: no Jaipur labels used for training
- Finding: source choice mattered more than adaptation method
- Pixels to energy for Jaipur, with an error budget
Figure: none
Speaker notes: The building blocks are known; what we add is the setting, the test set and the finding. To our knowledge this is the first hand-labelled rooftop test for an Indian city, and it gives what is likely the first city-scale check of Open Buildings in India, at 0.50 IoU. We showed that a remote-sensing foundation model can be self-trained on unlabelled Jaipur tiles to 0.717, that its pseudo-label cut-offs must be calibrated, and that a small student keeps almost all of that accuracy. The main lesson is that adapting from a small Western model failed, while a strong foundation-model source or in-domain weak labels both reach about 0.71. This is an application and evaluation contribution, not a new algorithm.

---

### Slide 20: Conclusion
Action: REPLACE (existing 20)
Template: existing 20 (same slot and layout)
On-slide text:
- Western-trained roof model collapsed on Jaipur: 0.154*
- UDA from that model stayed below 0.32*
- Foundation model plus self-training: 0.717, no Jaipur labels used for training
- Shifted Open Buildings labels: 0.706, about equal
- Remaining error is mostly at roof edges
- Jaipur: 5.3 to 6.0 GWp at 60% usable roof; k_usable dominates
- *All 152 crops, fixed 0.5 threshold; others: 76 test crops
Figure: none
Speaker notes: To sum up: the model that did well on New Zealand roofs collapsed on Jaipur, and classical domain adaptation from it did not rescue it. Starting from a remote-sensing foundation model and self-training it on unlabelled Jaipur tiles gave our best score, about equal to training on shifted Open Buildings footprints. What is left is mostly edge error, which better labels would address more than bigger models. For energy, the city's technical potential is 5.3 to 6 GWp, and the usable-roof assumption matters far more than segmentation accuracy.

---

### Slide 21: Future Plan
Action: REPLACE (existing 21)
Template: existing 21 (same list layout)
On-slide text:
- Second seed for 0.717; repeat on a second city
- Rerun on licensed imagery (current tiles' licence unresolved)
- Panel model on Jaipur to map existing PV properly
- Double-annotate a subset to measure annotator agreement
- Measure usable roof share on real roofs
- Release the test set if the licence allows
Figure: none
Speaker notes: First, 0.717 is one run, so we need a second seed and ideally a second city to show it generalises. Second, the imagery looks Google-sourced, and Google's terms do not allow ML training, so before any paper we must rerun on licensed imagery such as ISRO or NRSC data. Third, our panel model on Jaipur gives only a lower bound for existing PV and needs Jaipur panel labels to be trusted. Finally, measuring the usable-roof share would shrink the energy error bar the most, and a double-annotated subset would tell us how much of the remaining error is label disagreement.

---

### Slide 22: References
Action: EDIT (extend existing 22)
Template: existing 22 (same layout; split into two columns or two slides if it overflows at a readable size)
On-slide text:
- [Round-1 entries 1 to 6, as on existing slide 22, with "SPRS" corrected to "ISPRS" and the Clark et al. entry ending "arXiv id to verify"†]
- Gong et al. CrossEarth. arXiv 2410.22629
- Xu et al. OMAF. CVPR 2026
- Guthula et al. Align and Segment. arXiv 2607.10841
- Kang et al. DUDA. WACV 2026. doi 10.1109/WACV61042.2026.00784
- UANet. arXiv 2307.12309
- UAGLNet. arXiv 2512.12941
- Akbulut et al. Grounded-SAM on WHU. ISPRS Archives XLVIII-M-6-2025
- Google Open Buildings. sites.research.google/open-buildings
- Global Solar Atlas, Solargis data v2.2.68, queried 2026-11-20†
Figure: none
Speaker notes: We will not read this slide out. It lists the Round-1 references and the papers and data sources added for this round. All the numbers we quoted from other papers come from these sources. The full list with links is in our report.

---

### Slide 23: Thank You
Action: KEEP
Template: existing 23 (unchanged)
On-slide text: [unchanged from existing slide 23]
Figure: as existing
Speaker notes: Thank you for listening. We are happy to take questions. The backup slides after this one have the Round-1 details and some extra tables if they are needed.

---

### Slide 24: Backup
Action: NEW
Template: existing 23 (plain divider; change the text only)
On-slide text: Backup
Figure: none
Speaker notes: This divider is only shown when answering a question. The slides after it are the Round-1 material: the old problem statement, the old literature review and the AIRS and BDAPPV result slides. Jump to the one the question needs and come back to the conclusion afterwards.

---

## Round-1 slides moved to backup (after slide 24)

| Existing slide | Fix needed before it goes in backup |
|---|---|
| 4 (old Problem Statement) | None; mark "Round 1" in the corner so it is not confused with slide 5 |
| 5 (old Objectives) | None; mark "Round 1" |
| 6 (old SOTA, part 1) | None; check that any cited score has a reference on slide 22 |
| 7 (old SOTA, part 2) | Same as 6 |
| 9 | None known; check that numbers match `README.md` and `solar_panel/README.md` |
| 12 | Title says BDAPPV but the slide shows AIRS tiling: retitle it "AIRS tiling" or swap the image for BDAPPV |
| 13 | None known; same number check as 9 |
| 14 | None known; same number check as 9 |
| 15 | None known; same number check as 9 |
| 16 | None known; same number check as 9 |
| 17 | Remove the duplicated title, fix the clipped panel image, and replace the AIRS GSD 0.075 m with the BDAPPV GSD for the panel example (BDAPPV GSD not in the repo†) |
| 18 | Headline the full-test **0.8664**; show 0.9016 only as "210-image subset" |
| 19 | None known; same number check as 9 |

---

## Traceability by slide

- **Slide 3.** PM Surya Ghar is not in the repo†; it came from Priyal's draft (v2 notes). The measured versions of the
  Indian-roof description are on slide 5.
- **Slide 4.** 0.8664 full test: `README.md` line 245. 0.9016 is a 210-image subset, and `.planning/MASTER_CONTEXT.md` E1
  says to report 0.8664. 0.8484 is the test IoU at thresholds 0.45 to 0.55 on 2,095 crops in `solar_panel/README.md`
  lines 265 to 278. Note: the BDAPPV crop set had no negative (no-panel) crops (`HANDOFF.md` section 4, item 4), so 0.848
  is measured on panel-containing crops only. Say so if asked.
- **Slide 5.** 7.5 and 26.6 cm/px and 3.55x: `HANDOFF.md` section 2. 21,084 vs 913 px, 23x, 7.69% and 28.19%: digest
  (d2-d3, d1). 78.0%: digest (d4). 5.69% predicted roof: digest (d6). 0.154: 152 table (all 152 crops, threshold 0.5).
- **Slide 6.** v2 slide 3; 152 crops in the hand README.
- **Slide 7.** SOTA sections 3 and 13: UANet 0.831 from UAGLNet's table; UAGLNet 0.837 from `docs/research_2023_2026.md`;
  Grounded-SAM 0.71 (SAM + CLIP 0.49) from ISPRS Archives XLVIII-M-6-2025. WHU 0.92 (DeepSwinLite 2025) is in SOTA
  section 3 but section 13 has no source link for it. Rangdal 0.6115 mIoU†: SOTA says "check the PDF", and lit marks the
  YOLOv11 detail unverified. Notes only, not on the slide: OMAF +9.22 mIoU (poster page, lit 14a); Align and Segment
  0.54 to 0.62† (SOTA section 9 calls it a machine summary).
- **Slide 8.** AIRS 857 + 94 images: `HANDOFF.md` section 4, item 5. 16 tiles, about 175 km², 26.6 cm/px: `HANDOFF.md`
  section 2. 152 crops, 76/76 by tile, 512 x 512: hand README. 523,283: digest (d1) and `HANDOFF.md`.
- **Slide 9.** Crossearth README: 8,920 tiles; teacher A2S + TTA 0.677; student 0.706 ± 0.005; self-trained 0.717.
  The 7 px / 3 px shift and 0.706: toward README. Energy model and 168 km²: hand README and d16 README. Branch (a) uses the
  averaged A2S + S2A teacher with TTA; branch (b) uses the A2S teacher with TTA.
- **Slide 10.** Crossearth README, section "Self-training CrossEarth itself": [0.27, 0.73]; 1/(1+e) = 0.269; cut-offs
  0.50 / 0.30; 82% / 98.6%; 23% roof and 16% ignored; 6,000 iterations, batch 2, AdamW lr 2e-5; about 65 min on one
  V100. The cut-offs were chosen with the calib hand crops. That is calibration, not training, but say it out loud. The
  first try at 0.25 / 0.55 ignored 81% of pixels and was stopped.
- **Slide 11.** `M2_PER_PX = 0.266 ** 2` in `scripts/d16_capacity_estimate.py` line 44. Formula, k_usable 0.60, η 0.20 and
  derate 0.95: digest section 2(g). PVOUT 1,627 to 1,641 at 5 points: hand README (Solargis data v2.2.68, queried
  2026-11-20, `diagnostics/gsa_jaipur_lta.json`). 22.5%: digest (d15).
- **Slide 12.** Hand README: 152 crops; tile split; test tiles 1-1, 2-2, 4-3, 1-3, 2-4, 3-1, 3-3, 4-1; bootstrap of 2,000
  resamples; three annotators; checkpoints selected on OB val tiles. ±0.03 from the 0.717 CI (0.689 to 0.745) in the
  crossearth README. Calib-only uses: thresholds (all rows), pseudo-label cut-offs (slide 10), and the 7 / -3 offset (the
  calib half alone reproduces it, toward README step 1). The 76-crop fine-tune on slide 14 is a separate 2-fold
  experiment, not a headline model.
- **Slide 13.** 152 table: 0.154; A, B, C, C2, D, D2, G, M = 0.039 to 0.130; R 0.317; DUDA 0.274. FDA 0.0891, histogram
  matching 0.0258 and AdaBN 0.2523, against 0.1419 with no adaptation, are OB IoU on 1,701 val crops (digest, 09-09
  method-comparison). DUDA's venue is confirmed by its Crossref DOI (lit #11).
- **Slide 14.** Toward README: shifted + TTA 0.706; TTA +0.010; seed and same-label ensembles 0.705 (nothing added);
  edge -0.001; DINOv3 -0.011; fine-tune folds -0.021 / +0.026, about +0.003 on average. A mixed-label ensemble
  (lab_align_sam + st_soft_pred) reached 0.712 and reproduced on a second seed (toward README round 2; SOTA section 1).
  It is left off the slide because it is about equal to the rows shown; mention it if asked. Hand README: shift +0.038 /
  +0.035 / +0.034 on 3 seeds; MiT-B2 0.700 vs 0.697 is a tie. Crossearth README: student 0.706 ± 0.005 with TTA, 0.696 ±
  0.005 single pass; 0.717; SAM refinement test 0.599 to 0.687 vs 0.701 plain, worse in every setting. Shifted-OB model,
  single pass: 0.697 / 0.693 / 0.693 over seeds 42 / 43 / 44.
- **Slide 15.** Crossearth README: 0.677 with TTA, CI 0.650 to 0.704; 0.717, CI 0.689 to 0.745; +0.040 with TTA, +0.064
  single pass (0.647 to 0.711). SOTA 2a: OB 0.499 on the test half. 152 table: 0.154 and 0.274. 0.717 / 0.831 = 86% (SOTA
  section 3). The CrossEarth WHU-S2A checkpoint gives 0.664 with TTA; mention it if asked whether we picked the better
  checkpoint. Open Buildings gap: 0.717 - 0.499 = 0.22.
- **Slide 16.** The figure is made separately; the captions are † until checked against it. The OB offset of 6 to 8 px
  north and 2 to 4 px east is in the hand README.
- **Slide 17.** Toward README step 2: 93% and 0.736 / 0.759 / 0.776, measured on the ResNet-34 shifted-OB model with TTA
  (0.706); annotator area ratio 1.02 vs 1.24 to 1.37; fine-tune folds. Digest: 23x and 78%. Hand README: 6 to 8 px, 1.6 to
  2 m. Supporting context for questions (SOTA section 5, arXiv 1805.06561): SpaceNet's same winning method scored F1 0.885
  in Las Vegas and 0.544 in Khartoum. It is not proof about India.
- **Slide 18.** Hand README: 53.3 km² raw at threshold 0.4; area bias 1.21 calib / 1.07 test; 5.29 to 5.98 GWp; 8.2 to
  9.3 TWh/yr with PVOUT 1,630 x 0.95; sensitivity rows 0.60 / 0.50 / 0.33. Solar-neg README: 5.20 to 5.89 GWp and 8.0 to
  9.1 TWh/yr after subtracting 0.44 km² (about 56 to 89 MWp, a lower bound). d16 README: 168.3 km² AOI; k_usable 68.0% of
  variance in the September budget. Bhopal (Saha & Mandal 2016) uses 0.30, slightly below the 0.33 row, so do not label
  the 0.33 row "Bhopal".
- **Slide 19.** v2 slide 5, with the student line corrected (see Decisions 5). OB 0.504 on all 152 crops (hand README),
  0.499 on the test half (SOTA 2a). "Plausibly new" is search-bounded: SOTA sections 4 and 8. CrossEarth's source model was
  trained on labelled WHU (crossearth README); say so if asked.
- **Slide 20.** As on slides 13 to 18.
- **Slide 21.** SOTA section 8: second seed, second city, imagery licence, double-annotated subset. `HANDOFF.md`
  section 4, item 6: licence. Solar-neg README: existing PV is a lower bound and there are no Jaipur panel labels. d16
  README: k_usable is the highest-leverage measurement.
- **Slide 22.** SOTA section 13: CrossEarth, Align and Segment, OMAF poster URL, DUDA DOI, UANet, UAGLNet, Grounded-SAM,
  Open Buildings URL. Lit section 1: OMAF CVPR 2026 verified from the poster page; DUDA WACV 2026 confirmed by Crossref;
  Align and Segment's arXiv record verified but not its numbers. GSA data version from `diagnostics/gsa_jaipur_lta.json`
  (no URL in the repo). "Clark" has no hit anywhere in the repo. CrossEarth is cited by arXiv id only; the venue is
  unverified† (the crossearth README says TPAMI 2026, SOTA says unverified). Optional additions, all verified in lit
  section 1 or the module READMEs: Ronneberger et al. U-Net (MICCAI 2015); He et al. ResNet (CVPR 2016); Chen et al. AIRS
  (ISPRS J. Photogramm. Remote Sens. 2019, `rooftop/README.md`); Kasmi et al. BDAPPV (Scientific Data 2023,
  `solar_panel/README.md`); Maggiori et al. Inria benchmark (IGARSS 2017). Some of these may already be among the six
  Round-1 entries; do not duplicate them.
- **Backup 18.** `README.md` lines 244 to 245; `.planning/MASTER_CONTEXT.md` E1.

---

## Verification report (items the brief asked about)

| Item | Found? | Where |
|---|---|---|
| 8,920 unlabelled tiles | **Found** | crossearth README lines 71 and 118 (= 9,072 city crops minus 152 hand crops) |
| About 65 min on one V100 | **Found** | crossearth README line 122 |
| Roof cut-off 82% precise, background 98.6% | **Found** | crossearth README lines 119 to 121 (cut-offs 0.50 / 0.30, set on calib) |
| CrossEarth output range [0.27, 0.73] | **Found** | crossearth README lines 137 to 138 (background 1/(1+e) = 0.269) |
| "SAM refinement worse in all 12 settings" | **Found** | crossearth README lines 150 to 152 (calib 0.539 to 0.652, test 0.599 to 0.687, against 0.675 / 0.701 plain) |
| Student "12x smaller" (parameters) | **Not found** | Only the student's size is in the repo: 24.4 M parameters (`experiments/2026-09-09-weak-supervision-jaipur/README.md`, `docs/report/index.html`). CrossEarth's parameter count is not in the repo. Dropped from the slides |
| 175 km² vs 168 km² | **Both found, different things** | 175 km² = extent of the 16 tiles (`HANDOFF.md`, `plan/01`); 168.3 km² = area covered by the 9,072 crops in the energy run (d16 README) |
| AIRS 0.8664 full test | Found | `README.md` line 245 |
| BDAPPV 0.8484 | Found | `solar_panel/README.md` lines 265 to 278 (2,095 test crops) |
| Existing PV subtracted 5.20 to 5.89 GWp | Found | solar-neg README lines 117 to 118 |
| Clark et al. arXiv id | **Not found** | No "Clark" anywhere in the repo |

---

## Unverified

**A. Daggered items (each † in the body is listed here)**
1. † **PM Surya Ghar (2024) and its "1 crore homes" target** (slide 3). Not in the repo; it came from Priyal's draft.
   Check the scheme name, year and target before presenting, or drop the bracket.
2. † **Rangdal et al. 2025, 0.6115 mIoU** (slide 7). In SOTA, but SOTA says "check the PDF" and lit marks the method
   detail unverified. Its mIoU is probably averaged with background, so it is not comparable to our IoU.
3. † **Align and Segment, 0.54 to 0.62 on real Google Earth** (slide 7 notes). SOTA calls it a machine summary. Kept off
   the slides; slide 22 cites only its arXiv id, which lit verified.
4. † **CrossEarth venue** (slide 22). The crossearth README says TPAMI 2026; SOTA says unverified. Cited by arXiv id only.
5. † **Clark et al. arXiv id** (slide 22). No "Clark" in the repo. Written as "arXiv id to verify".
6. † **Global Solar Atlas URL** (slide 22). The repo has the data version (v2.2.68) and the query date, but no URL.
7. † **Captions for `qualitative.png`** (slide 16). The figure is made separately; match the captions to it.
8. † **BDAPPV GSD** for the backup fix to existing slide 17. Not in the repo.

**B. Not found, so dropped from the slides**
9. **"12x smaller" student.** Only the student's 24.4 M parameters is in the repo; CrossEarth's total is not. To make a
   size claim, check CrossEarth's parameter count first. Until then, say "a 24 M-parameter U-Net instead of a
   DINOv2-Large model".

**C. In the repo, but weakly sourced (no dagger)**
10. **WHU about 0.92 (DeepSwinLite 2025)** (slide 7). In SOTA section 3 and `docs/research_2023_2026.md`, but with no
    source link in SOTA section 13. Find the paper before the talk.
11. **The Round-1 deck.** No .pptx, .pdf or Canva export is in the repo. Slide titles and layouts were taken only from the
    brief's descriptions (existing 8 "Pipeline Overview", 10 energy, 11 datasets, 12, 17, 18), and so were the six
    Round-1 references, which could not be read. Check the template choices in Canva.

---

## Decisions for the presenter

1. **Area: 175 vs 168 km².** Use "about 175 km²" only for the imagery extent (slide 8). Use "168 km² processed" next to
   any GWp figure (slides 9 and 18), because that is what the energy run covered. Do not mix them on one slide.
2. **The energy figure's source (the most important change).** The brief's slide 9 chain ends "student -> city run ->
   energy". The repo has no city run with the CrossEarth student or with self-trained CrossEarth. 5.29 to 5.98 GWp
   comes from the shifted-Open-Buildings ResNet-34 at threshold 0.4 (53.3 km² raw), divided by its hand-measured area
   bias (1.21 calib, 1.07 test). The slides say this, and the slide 9 diagram draws the student-to-city-run arrow
   dashed, as "next step". If a CrossEarth city run is done before the talk, update slides 9 and 18.
3. **The energy range uses hand labels for area calibration**, from both halves. That is not training, but it is a use
   of the test half. Say so if asked, and do not describe the energy figure as needing no labels at all.
4. **Slide 9 is two branches, not a chain.** The ResNet-34 student was trained on soft maps from the zero-shot A2S
   teacher. The 0.717 model was self-trained on hard pseudo-labels from the averaged A2S + S2A teacher. Neither comes
   from the other.
5. **The two students are kept apart.** v2 slide 5 said the 0.706 ± 0.005 student "matches the teacher with TTA in one
   pass, 8x cheaper". That claim is about `st_soft_fuse08` (Open Buildings route, toward README). The CrossEarth student
   is 0.696 ± 0.005 in one pass and 0.706 ± 0.005 with TTA, so its single pass already beats the TTA teacher (0.677).
   Slide 19 keeps a corrected student line and drops the "8x cheaper" claim.
6. **Failed-arm count and range.** The brief says "ten self-training arms, 0.04 to 0.33". The 152 table has nine arms
   (A, B, C, C2, D, D2, G, M, R) plus DUDA, so ten runs in all, spanning 0.039 to 0.317 at fixed 0.5. The slides say
   "eight arms 0.04 to 0.13, best arm 0.317, DUDA 0.274", and the conclusion says "below 0.32". The v2 figure "0.33"
   appears in SOTA section 6 but not in the 152 table.
7. **FDA, histogram matching and AdaBN** were scored against Open Buildings on 1,701 crops (September), a third
   protocol. They appear on slide 13 without numbers and with an asterisk.
8. **k_usable sensitivity.** The hand README's rows are 0.60, 0.50 and 0.33. The v2 notes and SOTA section 11 call 2.9 to
   3.3 GWp "Bhopal 0.30", but that range is the 0.33 row. Slide 18 uses the README rows as they are. Bhopal's 0.30 would
   give about 2.6 to 3.0 GWp by linear scaling (my arithmetic, not in the repo, so not on a slide).
9. **Error budget.** "k_usable is about 68% of variance" comes from the September budget (d16), and slide 18 labels it
   that way. No newer budget exists. "Segmentation 2%" is dropped, because the November hand README says it was
   understated.
10. **Open Buildings gap.** 0.717 - 0.499 = 0.22. v2's "+0.21" is the 0.706 model's gap. Slide 15 says 0.22 for 0.717.
11. **Recap headline.** 0.8664 (full AIRS test), not 0.9016 (210-image subset). Panel 0.8484 (4 d.p. as the brief
    asked); the README table rounds it to 0.848.
12. **SOTA merged into one slide**, and existing 6 and 7 both go to backup. Details from v2 slide 4 that do not fit
    (OMAF +9.22 mIoU, SAM + CLIP 0.49, Align and Segment, Singla & Kalase) are in the traceability notes for slide 7.
13. **Outline (slide 2) is KEEP**, as the brief asked. If existing slide 2 lists Round-1 sections, it will not match the
    new order, so a replacement list is given in the slide 2 block.
14. **Slide 15 was compressed from v2 slide 6.** The 0.664 row (CrossEarth WHU-S2A) was dropped from table A and is in
    the traceability notes. Table B was cut to two rows (0.154, 0.274; arm R 0.317 is on slide 13). Table C was cut to
    the Inria line; WHU and Grounded-SAM are on slide 7.
15. **Ensembles on slide 14 say "seed ensembles".** Same-label and seed ensembles added nothing (0.705). A mixed-label
    ensemble reached 0.712 and reproduced. It is left off the slide as about equal, and is in the notes if asked.
16. **Templates for NEW slides** were chosen from the brief's descriptions of existing slides (8 diagram, 10 energy,
    11 dataset, 12 image plus bullets, 17 figure, 18 results table). The deck is not in the repo, so check that each
    layout fits.
17. **Slide length.** Slide 19 has seven short lines, and slides 13, 14, 15 and 18 have a table plus two or three lines.
    A few bullets run to 14 or 15 words where shortening would drop a qualifier the wording rules require, for example
    "no Jaipur labels used for training" or a protocol marker.

---

## Timing plan

Aim for about 18 minutes, which leaves a two-minute buffer inside a 15 to 20 minute slot. Opening (slides 1 to 3) takes
1.5 minutes, about 30 seconds each. The recap (slide 4) takes 1 minute. The problem (slide 5) takes 1.5 minutes, because
the 0.154 collapse is the hook. Objectives, state of the art and datasets (slides 6 to 8) take 2 minutes: 0.5, 0.75 and
0.75. The method (slides 9 to 11) takes 3.5 minutes: 1.5 on the overview diagram, 1 on pseudo-labels and 1 on pixels to
energy. Experiments (slides 12 to 14) take 3 minutes, 1 each. Results (slides 15 to 18) take 3.5 minutes: 1 on the main
table, 0.5 on the qualitative examples, 1 on why we are below SOTA and 1 on energy. Contributions, conclusion and future
plan (slides 19 to 21) take 2 minutes. That totals 18 minutes. References (slide 22) get about 5 seconds, then end on Thank
You. If time runs short, glance past slide 16 and say slide 12 in one sentence. If there is spare time, spend it on
slide 17, the one examiners are most likely to probe.
