# Presentation slide content (v2, claims tightened)

Rewrite of the slide drafts (pasted draft + Priyal's `docs/report/ppt_slides.md` on
`origin/feat/annotation-free-self-training`). Numbers come from `docs/report/sota_standouts.md`
and the experiment READMEs. † = not checked against the source paper or a repo log yet.

**Wording rules used throughout**
- Say "no Jaipur labels used for training", never "zero labels" or just "label-free".
- Say "to our knowledge" before any "first".
- Never write "we beat SOTA" across datasets. Cross-dataset rows are "scale only".
- Say "our run of DUDA / AIRS source", not "DUDA scores 0.27".
- Use one energy figure everywhere: the November one (5.3-6.0 GWp, 8.2-9.3 TWh/yr), with its assumption.

---

## Slide 1: Motivation

**Title:** Why Estimate Rooftop Solar from Satellite Images?

- **India is pushing rooftop solar, but planning is blind**
  - National rooftop programmes (e.g. PM Surya Ghar, 2024, 1 crore homes target†)
  - Planners lack a city-wide map of where rooftop potential is highest
- **Manual surveys don't scale** to millions of roofs
- **The imagery already exists**, but no open tool turns it into roof area, kWp and kWh/yr for an Indian city
- **Models trained on Western data break on Indian roofs**
  - Indian roofs are small, flat, concrete, densely packed, with water tanks and clutter

**Our journey**

| Stage | What | Result |
|---|---|---|
| Sem 1: roof model | U-Net + ResNet-34 on AIRS (Christchurch, 7.5 cm/px) | 0.9016 IoU on 210 tiles; 0.8664 on the full test† |
| Sem 1: panel model | U-Net + ResNet-34 on BDAPPV (France) | 0.848 IoU, F1 0.918† |
| Sem 2: move to Jaipur | Ran the roof model on Jaipur (26.6 cm/px) | Collapsed to **0.154 IoU** on hand-labelled roofs |
| Sem 2: fix the transfer | Weak labels, domain adaptation, foundation models | **0.717 IoU**, no Jaipur labels used for training |
| Sem 2: energy | Roof area to GWp to TWh/yr | 5.3-6.0 GWp, 8.2-9.3 TWh/yr (technical potential) |

**Say:** "Last semester our model did well on Western data. On Jaipur it dropped from 0.90 to 0.15. Fixing that, without hand-labelling a city, is this semester's problem."

---

## Slide 2: Problem Statement

**Title:** Problem Statement

> Estimate rooftop solar potential (roof area, capacity, energy) for an Indian city from aerial imagery, **when no labelled training data exists for that city**.

**Why it is hard: the gap between AIRS (New Zealand) and Jaipur**

| Factor | AIRS (source) | Jaipur (target) |
|---|---|---|
| Resolution | 7.5 cm/px | 26.6 cm/px (3.55x coarser) |
| Median building size | 21,084 px | 913 px (23x smaller) |
| Roof share of image | 7.7% | 28.2% (3.7x denser) |
| Buildings touching a neighbour | n/a | 78% |
| Imagery | Orthorectified aerial | Off-nadir Google tiles (roofs shifted from footprints) |
| Labels | Full pixel masks | None |

**What went wrong (our runs, AIRS source)**
- AIRS model predicts about 5.7% roof on Jaipur (true prior about 28%): **0.154 IoU**
- Image-style fixes (FDA, histogram matching) did worse than doing nothing
- Ten self-training variants and our run of DUDA: **0.04-0.33**
- Free footprints (Google Open Buildings, 523,283 polygons) are shifted and footprint-shaped: **0.50 IoU** against real roofs

**Say:** "The obvious plan was to hand-label Indian roofs and fine-tune. We asked whether we can avoid labelling any training data."

---

## Slide 3: Objectives

**Title:** Objectives

1. **Segment Jaipur rooftops with no Jaipur training labels**, starting from labelled foreign data, weak labels and foundation models
2. **Evaluate honestly on real Indian roofs**: a hand-labelled test set of 152 crops, split by tile into calib/test (76/76)
3. **Find what works**: compare source-only, image translation, classical UDA, weak labels (Open Buildings) and foundation-model self-training on the same roofs
4. **Make it deployable**: distil into a small U-Net that can run over all 175 km² of Jaipur
5. **Go from pixels to energy**: roof area to kWp to kWh/yr with Global Solar Atlas irradiance and an error budget

**Say:** "The objective moved from 'segment roofs' to 'segment Indian roofs without Indian training labels, prove it on hand labels, and turn it into an energy number'."

---

## Slide 4: State of the Art

**Title:** State of the Art: Building and Rooftop Segmentation

- **Supervised, clean labels (upper bound)**
  - Inria (0.3 m, US and Austrian cities): UANet 0.831, UAGLNet 0.837
  - WHU (aerial, 0.3 m): about 0.92 (DeepSwinLite 2025)
  - Both train on thousands of labels from the test region
- **Zero-shot foundation models**
  - Grounded-SAM on WHU: about 0.71; SAM + CLIP: 0.49 (ISPRS 2025)
  - CrossEarth (arXiv 2410.22629): frozen DINOv2 + Reins adapters, domain generalisation, no target adaptation
- **Misaligned or weak footprint labels (2026)**
  - OMAF (CVPR 2026): per-building offset correction on Google Earth imagery, +9.22 mIoU from self-alignment
  - Align-and-Segment (2026): real Google Earth 0.54 to 0.62 IoU†
- **Domain adaptation**
  - DAFormer, HRDA, MIC, DUDA (WACV 2026): strong on street scenes, rarely tested on remote sensing with a large resolution gap
- **Rooftop work in India is thin**
  - Rangdal 2025 (rural, supervised, 0.61 mIoU); Singla & Kalase 2024 (cities, needs elevation data)
  - We found no public hand-labelled urban Indian roof benchmark and no published India accuracy for Open Buildings (one more search still to do)

| Setting | Best known IoU | Target-region labels |
|---|---|---|
| Supervised (Inria / WHU) | 0.83 / 0.92 | Thousands |
| Zero-shot foundation model (WHU) | about 0.71 | None |
| Rural India, supervised | 0.61 mIoU | Hand labels |
| **Ours (urban Jaipur, different data)** | **0.717** | **None used for training** |

*Footnote on slide: different datasets, shown for scale only.*

**Say:** "Top scores come from clean labels in Western regions. Without target labels the field sits around 0.7, and to our knowledge urban India has no public benchmark."

---

## Slide 5: Novelty and Contributions

**Title:** Our Contributions

- **A hand-labelled evaluation of rooftop segmentation in an Indian city (to our knowledge, the first)**
  - 152 hand-drawn crops at 26.6 cm/px, calib/test split by tile
  - Includes what is likely the first city-scale check of Google Open Buildings in India: **0.50 IoU** against real roofs
- **Self-trained a remote-sensing foundation model on an Indian city, using no Jaipur labels**
  - CrossEarth zero-shot 0.677 to **0.717** after self-training on unlabelled Jaipur tiles
  - Only adapters and head are trained; backbone frozen
  - Note: CrossEarth's own source model was trained on labelled WHU
- **Calibrated pseudo-labels with an ignore band**
  - Roof above one cut-off, background below another, uncertain pixels ignored
  - CrossEarth's outputs span only about [0.27, 0.73]†, so default thresholds fail; cut-offs were set from measured precision on the calib half
- **Light student model**
  - ResNet-34 U-Net: 0.706 ± 0.005 over 3 seeds, matches the teacher with TTA in one pass, so a city run is 8x cheaper
- **Finding: source choice mattered more than adaptation method**
  - UDA from a small Western source (AIRS): 0.04-0.33
  - Foundation-model source plus self-training: 0.717
  - In-domain weak labels (shifted Open Buildings) also reach about 0.71, so the two routes tie
- **Pixels to energy for Jaipur:** 5.3-6.0 GWp, 8.2-9.3 TWh/yr

**What kind of paper this is:** empirical / application paper, not a new algorithm. Self-training and calibration are standard; the new parts are the setting, the benchmark and the finding.

**Venues:** CVPR EarthVision, IGARSS, NeurIPS Climate Change AI workshop, IEEE JSTARS.

**Say:** "The components are known. What is new is applying them to an Indian city, measuring against real roofs, and showing that a strong source model plus self-training is what works there."

---

## Slide 6: Where We Stand

**Title:** Results vs Baselines and SOTA

**A. Same protocol: test half (76 crops), threshold chosen on calib**

| Method | Test IoU |
|---|---|
| Google Open Buildings masks | 0.499 |
| CrossEarth zero-shot (WHU-S2A weights) | 0.664 |
| CrossEarth zero-shot (WHU-A2S weights) | 0.677 |
| ResNet-34 U-Net on shifted Open Buildings labels | 0.706 |
| ResNet-34 student on CrossEarth soft maps (3 seeds) | 0.706 ± 0.005 |
| **Ours: self-trained CrossEarth** | **0.717** |

- +0.040 over CrossEarth zero-shot (+0.064 single pass); +0.21 over Open Buildings
- Versus the 0.706 models: **about equal**. The gap is inside the confidence interval (about ±0.03) and 0.717 is a single run
- The 0.706 student needs no footprints; the 0.706 U-Net does

**B. Our own baseline runs (all 152 crops, fixed 0.5 threshold, different protocol)**

| Run (adapting from the AIRS source model) | IoU |
|---|---|
| AIRS source model, no adaptation | 0.154 |
| Our run of DUDA | 0.274 |
| Best of ten annotation-free arms | 0.317 |

*These are our implementations from a small source model, not the authors' numbers. Use as context, not as a head-to-head.*

**C. Against clean-label results (different datasets, scale only)**

| Reference | IoU | Ours as % |
|---|---|---|
| Inria supervised SOTA | 0.831 | 86% |
| WHU supervised SOTA | about 0.92 | 78% |
| Grounded-SAM zero-shot (WHU) | about 0.71 | similar range, harder data |

**Why we are below supervised SOTA**
- **No Jaipur training labels.** Fine-tuning on 76 hand crops added only about +0.003, so a few labels do not close the gap
- **Errors sit on edges.** 93% of wrong pixels are on roof boundaries (measured on the 0.706 U-Net); ignoring a 3 px (80 cm) band gives 0.776
- **Tiny, crowded roofs:** 23x smaller than in the source data, 78% touch a neighbour
- **Off-nadir Google imagery:** roofs are displaced from footprints
- **No public Indian roof benchmark**, so 0.717 is a first reference point, not a ranking

**Say:** "On the same Jaipur roofs we beat Google's Open Buildings by 0.21 and improve on the foundation model we started from by 0.04. Against Western supervised results we are at about 86% of Inria, with no Jaipur training labels. Those are different datasets, so it is scale, not a head-to-head."

---

## Keep in your notes (not on slides)

- 0.717 is one run; its +0.011 lead over the student is inside the CI.
- Threshold and pseudo-label cut-offs were set on the 76 calib crops. The 76-crop test set gives a CI of about ±0.03.
- The student trains on unlabelled tiles of the same city (transductive); hand crops were excluded by name.
- CrossEarth's source model was trained on labelled WHU.
- Imagery licence is unresolved: tiles look Google-sourced and Google's terms forbid ML training. Resolve before any submission.
- Energy figure assumes 60% usable roof (k_usable). That factor is about 68% of the error budget; the one verified Indian source (Bhopal) gives 0.30, which means 2.9-3.3 GWp. It is technical potential, not a forecast. `sota_standouts.md` section 11 still quotes the September 4.59 GWp.
- Not found in a repo grep, check before presenting: 8,920 tiles, about 65 min on one V100, the 82% / 98.6% cut-off precisions, the [0.27, 0.73] range, "SAM refinement worse in all 12 settings", "12x smaller".
- From Priyal's draft and not verified here: PM Surya Ghar target, the AIRS 0.9016 / BDAPPV 0.848 figures, SpaceNet F1 0.885 vs 0.544, and "footprints match roofs at only 0.58 IoU".
