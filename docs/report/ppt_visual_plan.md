# Round 2 deck: visual plan (what to add on which slide)

Canva deck: DAHb1dJgXQY (Round 2). Round-1 look to match (from the April deck): LNMIIT logo top right, green serif title
(sometimes with a green band), cream background, dark-green "cards" with white text (3 across), two-column
image + bullets slides, tables with a green header row, image strips (input | label | prediction | overlay),
one large diagram or chart per slide with 3 to 5 short callouts. Every slide should be about 60 to 70% filled.
Current Round 2 slides are mostly bullets, so most need a figure and cards.

Split of work: **ME** = I can build it from repo data (charts, native diagrams, image chains) or with the Canva
generate-image tool. **PRIYAL** = needs Canva UI (animations, icons from the Canva library, stock photos) or a licence decision.

Image sources, for Priyal: Canva's own element/photo library first (licensed for use in Canva). Otherwise Wikimedia Commons
or Unsplash (note the licence on the slide credits). Do NOT screenshot Google Maps or Google Earth for slides: the repo already flags
that the tiles' licence is unresolved, so do not add more.

Animation, for Priyal (Canva: select element > Animate > pick Fade or Rise > set it to appear in order): build diagrams
box by box in the order the speaker explains them. Slides 9, 9a, 9b, 10, 11, 14 should be animated. Keep one style (Fade) everywhere.

## New slides to add (the method is under-explained)
| New | Title | Content | Who |
|---|---|---|---|
| 9a | What is CrossEarth? | Architecture strip: tile -> DINOv2-L ViT (FROZEN, lock icon) with Reins adapters (TRAINED, highlighted) -> Mask2Former head (TRAINED) -> roof probability map. Legend: frozen vs trained. Text: "released WHU-A2S weights; only adapters + head are updated". No parameter counts (not in repo). | ME (shapes) + PRIYAL (icons, animation) |
| 9b | Teacher to pseudo-labels to student | Real-image chain for one Jaipur tile: tile -> teacher probability heat map -> 3-colour pseudo-label (roof / ignored / background) -> self-trained prediction. Under it: "one round of self-training, 6,000 iterations, one V100, about 65 min". | ME (images from the DGX probabilities) |

## Slide by slide
| # | Slide | Add | Who |
|---|---|---|---|
| 1 | Title | Jaipur tile strip or one aerial crop on the right (our own crop, not a map screenshot) | ME |
| 2 | Outline | 7 numbered green pills with one icon each | PRIYAL (icons) |
| 3 | Motivation | Turn the 6 bullets into 3 dark-green cards (planning is blind / surveys do not scale / Western models fail on Indian roofs); right side: a city-rooftop-solar illustration (generate in Canva or stock photo) | ME (cards, AI illustration) |
| 4 | Recap | Keep the pipeline diagram; make the 3 result lines into 3 cards; add two small thumbnails: AIRS prediction on a NZ tile (Round-1 image, reuse) | ME |
| 5 | Problem | 3 cards in the old Problem-slide style ("roofs are tiny", "no labels", "foreign models fail"); a same-ground-size image pair: AIRS 38 m crop vs Jaipur 136 m crop (shows 23x smaller roofs); keep the table | ME (crop pair from repo images) |
| 6 | Objectives | 5 numbered cards in a row with icons; right: the "solar potential on a laptop" illustration used in Round 1 | PRIYAL (icons) |
| 7 | State of the art | Table plus a horizontal bar chart (Inria 0.83, WHU 0.92, Grounded-SAM 0.71, Rangdal 0.61 mIoU, Ours 0.717; hatched = different dataset) and 4 category icons (supervised, zero-shot, weak labels, UDA) | ME (chart) + PRIYAL (icons) |
| 8 | Datasets | Two columns like Round-1 "Datasets used": AIRS crop + label, Jaipur crop + hand label; small 16-tile grid showing calib/test tiles | ME |
| 9 | Method overview | Add small real thumbnails under the boxes (tile, teacher map, pseudo-label, prediction); animate box by box | ME (thumbnails) + PRIYAL (animation) |
| 10 | Pseudo-labels | Keep the axis; add a histogram of teacher probabilities showing the 0.27 to 0.73 squeeze with the two cut-offs; add the 3-image example (probability map, ignore band, hard label) | ME |
| 11 | Pixels to energy | Keep the chain; add a worked example card: 1,000 roof px -> 70.8 m2 -> 42.5 m2 usable -> 8.5 kWp -> about 13.1 MWh/yr (computed from the slide's own constants) | ME |
| 12 | Test protocol | Keep the tile grid; add 3 number cards (152 crops, 76 / 76 split, CI about +-0.03) and 4 hand-label thumbnails | ME |
| 13 | What failed | Replace text lines with a hatched bar chart (0.154, 0.04 to 0.13, 0.274, 0.317) and, if a prediction exists, one AIRS-model failure image (mostly empty mask) | ME (chart) |
| 14 | What worked | 3 route cards with mini flow diagrams. Route A: footprints -> shift 7 px S / 3 px W (before/after overlay image) -> ResNet-34 -> 0.706. Route B: CrossEarth soft maps -> student -> 0.706. Route C: self-train -> 0.717. Under them, colour chips: helped / no gain / worse | ME |
| 15 | Results vs baselines | Make the chart the hero (about 60% of the slide), 3 callout cards (+0.040 over CrossEarth, +0.22 over Open Buildings, about equal to 0.706), drop the duplicated bullet text | ME |
| 16 | Qualitative | Done (4 columns). Add a colour legend and a one-line takeaway under the figure | ME |
| 17 | Why below SOTA | Edge-band chart plus a zoomed 100 x 100 px edge example (hand label vs prediction with the 3 px band shaded) and 4 reason cards (tiny roofs, touching roofs, off-nadir imagery, annotator style) | ME + PRIYAL (icons) |
| 18 | Energy | Chart plus 3 big number cards (5.3 to 6.0 GWp, 8.2 to 9.3 TWh/yr, "60% usable roof assumed") | ME |
| 19 | Contributions | 4 numbered cards (test set, method, finding, application) with icons | PRIYAL (icons) |
| 20 | Conclusion | 3 columns: problem (0.154) -> what we did -> result (0.717), with a mini score ladder | ME |
| 21 | Future plan | Horizontal roadmap graphic like Round-1's India roadmap, 6 stops with an icon each | PRIYAL (icons) + ME (layout) |
| 22 | References | Fine as is | none |

## Notes
- Anything marked ME I can build with the Canva tools plus matplotlib; the icons, stock photos and animations are the parts Canva's UI does best.
- Figures are generated into `docs/report/figs/`; the DGX probability files already have what the thumbnails and histogram need.
- Keep the dagger marks where the spec has them until the numbers are checked.
