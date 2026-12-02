# Language and formatting review: BTP Round 2 deck

Source: `docs/report/versions/BTP_Round2_deck_BEFORE_review_2026-11-25_0105.pdf` (39 pages) and Canva design DAHb1dJgXQY (slide text + speaker notes, read only).
Scope: spelling, grammar, register, capitalisation, consistency, references, notes, placeholders and layout. Science and numbers are not judged except where the text contradicts itself.
Spelling standard: British/Indian English (labelled, licence, metre, fulfilment, localisation).
Title convention recommended: **sentence case** (already used by most Round 2 titles).

---

## Top 10 must-fix

1. **p1 Title slide:** `Date: [DATE]` placeholder still present; `fulfillmentof` (missing space, American spelling); `Supervisor :-` / `Co-Supervisor :-` and `Submitted by :Priyal Maheshwari:23ucs681` have broken punctuation. Fix the whole footer block (see p1 rows).
2. **p24 References:** placeholder `arXiv id to verify` (links to `2303.XXXX`), tracking URL `?utm_`, bare `Link`, "(numbers unverified)" inside a citation, two different visual styles for refs 1 to 6 and 7 to 15, broken line order in ref 2. Rebuild as one consistent numbered list.
3. **Hidden stray text `resultssolar pnael`** exists in the Canva design (appears at the end of the design text, not visible in the PDF, probably behind an image or off-canvas on p38/p39). Find and delete it; it will show if someone opens or exports the file.
4. **Crop count contradicts itself:** p8 says "187 hand-labelled crops, reviewed", but p6, p9, p14, p15, p17 and p22 say 152 (76 + 76). The p22 note also cites "166 crops". State one count and explain the subset (for example "187 crops labelled; 152 used after review").
5. **Stock and tool watermarks visible:** p3 smart-grid image carries Dreamstime watermarks; p4 diagram shows "Made with Napkin". Replace or crop; both look unprofessional to a panel.
6. **Route labelling conflicts:** p9 calls the routes (a) self-trained CrossEarth and (b) soft-map student; p16 calls them "Route B" (student) and "Route C" (self-trained) with no Route A; the p17 note refers to a "Line B" that does not exist on the slide. Use one naming scheme on p9, p16, p17 and p22.
7. **Citation numbers point to the wrong references:** p38 "PSPNet [1]" (ref 1 is U-Net; AIRS/PSPNet is ref 4) and p39 "Kasmi et al. [2]" (ref 2 is DeepSolar; Kasmi is ref 5). Main-deck slides cite no reference numbers at all, and several sources used on slides (PM Surya Ghar, MNRE, WHU, Inria, DAFormer, HRDA, MIC, DINOv2, Mask2Former, SAM, Bhopal usable-share source) are missing from the list.
8. **Undefined footnote marker on p3:** "(PM Surya Ghar, 2024)†" has no footnote on the slide. Footnote markers are also used inconsistently (`*` = all-152/fixed-0.5 protocol on p9 and p22 but not on p15/p17, which use "older protocol" text instead; `†` = unverified on p7).
9. **Title styling is inconsistent across the deck:** all caps on a bar (p2 "OUTLINE"), black underlined serif (p6, p21, p28), green sans bold (p5, p22), green serif (most), black bold serif (p32 to p36), centred (p8) or indented (p13). Pick one title style and one position. Title case breakers are listed in Section B.
10. **Speaker-note leftovers and casual register:** p14 note contains a to-do ("check the arrangement against the tile map before presenting"); p17 note refers to "Line B"; casual phrases in notes ("The catch", "looks Google-sourced", "collapsed") and on slides ("Test honestly", "Planning is blind", "models trained abroad break", "2 routes", "properly").

---

## A. Deck-wide consistency decisions

| Item | Current variants | Recommended | Where it varies |
|---|---|---|---|
| Round naming | "Round 1", "Round-1" (notes p5, p25) | "Round 1" everywhere, also adjectivally ("the Round 1 model") | notes p5, p25 |
| Multiplication sign | "x" (p5, p10, p13, p19), "×" (backup) | "×" with spaces for products ("512 × 512 px", "A × k_usable"); "3.55×", "23×" for ratios | p5, p10, p13, p19 |
| Ranges | "2.2 to 2.4" (main), "150–180", "0.80 – 0.86" (backup images) | "to" in running text and boxes; en dash without spaces only inside tables if needed | p37, p39 |
| ResNet name | "ResNet-34", "ResNet34" (p17 chart), "U-Net ResNet-34" | "ResNet-34" everywhere | p17 chart |
| IoU placement | "0.154 IoU" (p5, p9), "IoU 0.717" (p9, p16) | "IoU 0.154" (metric first) everywhere | p5, p9, p18 |
| Energy units | "TWh/yr", "TWh per year" (p20 chart), "kWh/kWp/yr" | "TWh/yr" on slides; spell out once in notes | p20 chart |
| Power units | "kWp" (main), "kW" (backup p28, p37) | "kWp" for capacity throughout; backup can say "kW (peak)" | p28, p37 |
| Calibration split | "calib", "calib half", "calib tiles", "calibration half" (notes) | "calibration half" on slides (abbreviation is lab jargon) | p8, p9, p11, p12, p14, p16, p18, p20 |
| Hand labels | "hand-drawn", "hand-labelled", "hand label" | "hand-labelled" for crops, "hand label" for the mask | p5, p14, p15 |
| Cut-off decimals | "0.5" threshold, "0.50" cut-off, "1.0" axis | two decimals for cut-offs (0.30, 0.50, 1.00); "0.5" acceptable for the fixed threshold if used the same way everywhere | p12 bar axis |
| Footnote markers | `*` (p9, p22), `†` (p3, p7), plain text "older protocol" (p15, p17) | `*` = all 152 crops at fixed 0.5 threshold on every slide that shows such a number; `†` = unverified external value, always with a footnote on the same slide | p3, p15, p17 |
| Method name | "Align-and-Segment" (p7), "Align and Segment" (ref 9) | match the paper title in both places | p7, p24 |
| Abbreviations | UDA (p6), TTA (p9), FDA (p15), SOTA (p19), GSD/PVOUT/PR/MNRE (p13), CI (p14), PV (p20), A2S/S2A (p12 chart) | expand at first use, e.g. "unsupervised domain adaptation (UDA)", "test-time augmentation (TTA)" (first use is p9, expansion currently on p16) | as listed |
| Spelling | "square meters" (p4 image), "fulfillment" (p1), "Optimizer" (p38, p39 images) | "square metres", "fulfilment", "Optimiser" | p1, p4, p38, p39 |
| Quotes | curly “ ” (p29), straight " " (p30) | curly quotes throughout | p30 |

---

## B. Title, heading and box-label capitalisation (sentence case)

| Page | Current | Corrected |
|---|---|---|
| 2 | OUTLINE | Outline |
| 3 | Current Challenges | Current challenges |
| 4 (image) | Semantic Segmentation / Area Estimation / Energy Output Estimation | Semantic segmentation / Area estimation / Energy output estimation (re-export the Napkin graphic) |
| 8 | AIRS (source) (Rooftop Segmentation) | AIRS (source): rooftop segmentation |
| 10 | FROZEN / TRAINED (box labels) | Frozen / Trained (or keep caps but use them as a deliberate legend style on every diagram) |
| 25 | THANK YOU! | Thank you |
| 27 | Problem Statement / Energy Generation Estimation from Satellite Imagery | Problem statement / Energy generation estimation from satellite imagery |
| 29, 30 | Literature Review | Literature review (Round 1) |
| 30 | Crowdsourced US Dataset / AIRS Dataset | Crowdsourced US dataset / AIRS dataset |
| 32, 33, 36 | Experimentation and Results | Experiments and results (Round 1) |
| 32 | Dataset Preprocessing (AIRS tiling) | Dataset preprocessing (AIRS tiling) |
| 33 | Dataset Preprocessing (BDAPPV) | Dataset preprocessing (BDAPPV) |
| 37 | Estimated Energy per Solar Panel; Method Overview; Formula Used; Key Interpretation | Estimated capacity per solar panel; Method overview; Formula used; Key interpretation |
| 38 | Results – Rooftop Segmentation; Quantitative Results; Qualitative Results (Examples); Training Details | Results: rooftop segmentation; Quantitative results; Qualitative results (examples); Training details |
| 39 | Results – Solar Panel Segmentation (Stage 2); Threshold Sweep (Key Insight); Key Takeaways; Stage 2 Headline Performance | Results: solar panel segmentation (stage 2); Threshold sweep (key insight); Key takeaways; Stage 2 headline performance |

Also: replace the en dash in p38/p39 titles with a colon to match the main deck ("Results: ...").

---

## C. Page-by-page findings

### Page 1: Title slide

| Page | Element | Current text | Corrected text | Reason |
|---|---|---|---|---|
| 1 | Date | Date: [DATE] | Date: 26 November 2026 (actual presentation date) | Leftover placeholder |
| 1 | Degree line | Presentation submitted for the partial fulfillmentof the requirements for the degree of | Presentation submitted in partial fulfilment of the requirements for the degree of | Missing space (in Canva text), American spelling, standard formula is "in partial fulfilment" |
| 1 | Discipline | Computer Science Engineering | Computer Science and Engineering (verify official LNMIIT programme names; roll number 23ucc560 suggests a different branch, so consider "Computer Science and Engineering / Communication and Computer Engineering") | Department name and branch accuracy (unverified recall; check the institute's own wording) |
| 1 | Submitted by | Submitted by :Priyal Maheshwari:23ucs681 / Sirjan Singh 23ucs715 / Khushi Singhal 23ucc560 | Submitted by: / Priyal Maheshwari (23UCS681) / Sirjan Singh (23UCS715) / Khushi Singhal (23UCC560) | Stray colons and spaces, inconsistent separators; roll numbers usually uppercase |
| 1 | Supervisor | Supervisor :-Dr. Preety Singh / Co-Supervisor :- Dr. Aloke Datta | Supervisor: Dr Preety Singh / Co-supervisor: Dr Aloke Datta | ":-" is not formal punctuation; inconsistent spacing; British style drops the full stop after "Dr" (either style is fine if consistent) |
| 1 | Header | BTP Round 2 | B.Tech Project: Round 2 evaluation | Clearer for a formal cover (optional) |
| 1 | Note | Good morning. ... both trained on foreign data. | (no language error) Consider "Good morning/afternoon" neutral opener such as "Respected panel members," | Time-of-day greeting may be wrong on the day |

### Page 2: Outline

| Page | Element | Current text | Corrected text | Reason |
|---|---|---|---|---|
| 2 | Title | OUTLINE | Outline | Sentence case; only all-caps title in the main deck |
| 2 | Bullet 7 | Contributions, conclusion, future plan | Contributions, conclusion and future work | List needs a conjunction; "future work" is the standard academic heading |
| 2 | Style | Serif black bullets on cream, no slide number | (match body font of later slides) | Body font differs from most content slides |

### Page 3: Motivation

| Page | Element | Current text | Corrected text | Reason |
|---|---|---|---|---|
| 3 | Box heading | Current Challenges | Current challenges | Sentence case |
| 3 | Box 1 heading | Planning is blind | No city-wide planning data | Metaphor is informal |
| 3 | Box 1 body | India is pushing rooftop solar (PM Surya Ghar, 2024)†, but planners lack a city-wide map of rooftop potential | India is promoting rooftop solar (PM Surya Ghar, 2024), but planners lack a city-wide map of rooftop potential. | "pushing" informal; `†` has no footnote on this slide (add a source line or a reference number instead) |
| 3 | Box 3 body | Indian roofs are small, flat, dense and cluttered with water tanks, and models trained abroad break | Indian roofs are small, flat, densely packed and cluttered with water tanks, so models trained abroad do not transfer. | "break" is casual |
| 3 | Image | Smart-grid illustration with Dreamstime watermarks | Replace with a licensed or own image, or remove | Visible stock watermark |
| 3 | Underline | Underscore line under "Current Challenges" is off-centre | Centre it or remove | Alignment |
| 3 | Note | "The catch, which is the subject of this round, is that ..." | "The difficulty, which is the subject of this round, is that ..." | Informal register |

### Page 4: Recap of Round 1

| Page | Element | Current text | Corrected text | Reason |
|---|---|---|---|---|
| 4 | Diagram text | Convert pixels to square meters | Convert pixels to square metres | British spelling |
| 4 | Diagram text | Calculate energy based on factors | Estimate energy from area, capacity and irradiance | Vague phrasing |
| 4 | Diagram | Made with Napkin | (remove watermark) | Tool badge visible |
| 4 | Note | The panel model scored 0.848 on the French BDAPPV test set. | The panel model scored 0.8484 IoU on the French BDAPPV test set. | Match slide value |

### Page 5: Problem statement

| Page | Element | Current text | Corrected text | Reason |
|---|---|---|---|---|
| 5 | Box | No labels / No training labels for Jaipur | No labels / No annotated training data exists for Jaipur | Heading and body repeat the same words |
| 5 | Box | Foreign models fail / The AIRS-trained model does not transfer | Source models fail / The AIRS-trained model does not transfer to Jaipur | "Foreign" vs "Western" (p3) inconsistent |
| 5 | Table | 26.6 cm/px (3.55x); 913 px (23x smaller) | 26.6 cm/px (3.55× coarser); 913 px (23× smaller) | Use ×; say what the ratio means |
| 5 | Image caption | AIRS, New Zealand: 7.5 cm per pixel / 1816 px across the same 136 m | 7.5 cm/px; 1,816 px across the same 136 m | Unit and thousands-separator consistency with the table |
| 5 | Caption | Same ground area, one example. The AIRS crop is from an industrial area. | One example of the same ground area in each dataset; the AIRS crop is from an industrial area. | Sentence fragment |
| 5 | Banner | AIRS model on Jaipur hand-drawn roofs: 0.154 IoU | AIRS model on hand-labelled Jaipur roofs: IoU 0.154* (with * footnote) | Terminology, metric order, protocol marker |
| 5 | Note | "The table shows why our Round-1 model fails there." | "The table shows why our Round 1 model fails there." | Round naming |

### Page 6: Objectives

| Page | Element | Current text | Corrected text | Reason |
|---|---|---|---|---|
| 6 | Title | Objectives (black, underlined serif) | Objectives (house title style) | Title style inconsistent |
| 6 | Item 2 | Test honestly on 152 hand-labelled Jaipur crops | Evaluate on 152 hand-labelled Jaipur crops held out from training | "honestly" is informal and implies others are not |
| 6 | Item 3 | Compare source-only, image translation, UDA, weak labels, foundation models | Compare source-only training, image translation, unsupervised domain adaptation (UDA), weak labels and foundation models | Unexpanded abbreviation; list needs "and" |
| 6 | Item 4 | Distil into a small U-Net for a city-wide run | Distil the teacher into a small U-Net for city-wide inference | Missing object |
| 6 | Item 5 | Turn roof pixels into kWp and kWh/yr, with an error budget | Convert roof pixels into capacity (kWp) and annual energy (kWh/yr) with an error budget | "Turn into" informal |

### Page 7: State of the art

| Page | Element | Current text | Corrected text | Reason |
|---|---|---|---|---|
| 7 | Box 2 | Grounded-SAM about 0.71 on WHU; CrossEarth | Grounded-SAM: about 0.71 on WHU (zero-shot); CrossEarth: remote-sensing foundation model | Dangling item with no description |
| 7 | Box 3 | OMAF (CVPR 2026); Align-and-Segment 0.54 to 0.62† | OMAF (CVPR 2026); Align and Segment: 0.54 to 0.62† | Name must match ref 9; wrap leaves "0.62†" alone on a line |
| 7 | Caption + chart note | "Different datasets, scale only. The rural India figure is unverified †." and chart: "Different datasets and protocols: for scale only, not a ranking. † value not yet checked against the paper." | Keep one: "Different datasets and protocols; shown for scale only, not as a ranking. † Value not yet verified against the source paper." | Duplicate caption; marker placed after a space and before the full stop |
| 7 | Chart labels | about 0.92, about 0.71 | ≈0.92, ≈0.71 (or keep "about" but be consistent with p37 "≈") | Consistency |
| 7 | Banner | Gap: no public hand-labelled urban Indian roof benchmark | Gap: no public hand-labelled benchmark for urban Indian rooftops | Word order reads better |
| 7 | Citations | No reference numbers on any claim | Add [n] after each method/dataset | Formal citation practice |

### Page 8: Datasets

| Page | Element | Current text | Corrected text | Reason |
|---|---|---|---|---|
| 8 | Title | Datasets: source vs target (black, centred) | Datasets: source vs target (house style, left-aligned) | Title position and colour differ |
| 8 | Left heading | AIRS (source) (Rooftop Segmentation) | AIRS (source): rooftop segmentation | Double parentheses, title case |
| 8 | Bullet | 857 train + 94 val images | 857 training and 94 validation images | Abbreviations and "+" as prose |
| 8 | Bullet | 187 hand-labelled crops, reviewed | 152 hand-labelled crops after review (187 drawn) | Contradicts 152 everywhere else; state the relationship |
| 8 | Bullet | Split by tile: 76 calib / 76 test | Split by tile: 76 calibration / 76 test | Abbreviation |
| 8 | Bullet | 26.6 cm/px, 16 tiles, about 175 km² | (fine) but note the city run uses 168 km² (p9, p20); add "(168 km² processed)" | Reader will see two areas without explanation |
| 8 | Captions | (a) Origin / (b) Label; (a) Origin / (b) Hand label | (a) Image / (b) Label; (a) Image / (b) Hand label | "Origin" is a mistranslation of "original" |
| 8 | Note | "We hand-drew roofs on 152 crops" | Matches 152; fix slide (187) instead | Note and slide disagree |

### Page 9: Method overview

| Page | Element | Current text | Corrected text | Reason |
|---|---|---|---|---|
| 9 | Box | AIRS model on Jaipur 0.154 IoU* | AIRS model on Jaipur: IoU 0.154* | Metric order |
| 9 | Box | CrossEarth teacher 0.677 zero-shot (TTA) | CrossEarth teacher: IoU 0.677 zero-shot with test-time augmentation (TTA) | First use of TTA; expansion currently on p16 |
| 9 | Box | (a) Calibrated hard labels self-train adapters + head | (a) Calibrated hard labels: self-train adapters and head | "+" as prose; missing colon |
| 9 | Box | Open Buildings footprints shifted 7 px S, 3 px W | Open Buildings footprints shifted 7 px south, 3 px west | Match p16 wording |
| 9 | Box | City run: CrossEarth, 168 km² roof area / hand-area bias | City run: self-trained CrossEarth over 168 km², area corrected for bias against hand labels | "roof area / hand-area bias" is unreadable |
| 9 | Box | 2.2 to 2.4 GWp 3.4 to 3.7 TWh/yr | 2.2 to 2.4 GWp; 3.4 to 3.7 TWh/yr | Separator |
| 9 | Footnote | *All 152 crops, fixed 0.5 threshold. Other scores: 76 test crops, threshold from calib. | *All 152 crops, fixed 0.5 threshold. All other scores: 76 test crops, threshold set on the calibration half. | Abbreviation; match the p22 footnote wording |
| 9 | Route naming | (a) / (b) | Use the same labels as p16 and p22 | See top-10 item 6 |

### Page 10: What is CrossEarth?

| Page | Element | Current text | Corrected text | Reason |
|---|---|---|---|---|
| 10 | Box | 512 x 512 px, 26.6 cm/px | 512 × 512 px at 26.6 cm/px | ×; the box breaks "26.6 / cm/px" across lines, widen the box or add a non-breaking space |
| 10 | Box | DINOv2-L backbone FROZEN weights never change | DINOv2-L backbone (frozen) | "weights never change" repeated in the legend |
| 10 | Legend | Frozen: weights never change / Trained: updated on Jaipur pseudo-labels | Frozen: weights not updated / Trained: updated on Jaipur pseudo-labels | Parallel and formal |
| 10 | Banner | Released WHU-A2S weights; only the adapters and the head are updated | We start from the released WHU-A2S weights and update only the adapters and the head. | Fragment; "A2S" unexplained |

### Page 11: Teacher, pseudo-label, student

| Page | Element | Current text | Corrected text | Reason |
|---|---|---|---|---|
| 11 | Caption | One example tile; the cut-offs were set on the 76 calib crops | One example tile; cut-offs were set on the 76 calibration crops. | Abbreviation |
| 11 | Box 3 | Self-training: adapters + head only, 6,000 iterations, one V100, about 65 min | Self-training: adapters and head only; 6,000 iterations; about 65 min on one V100 | "+" as prose; "65 / min" splits across lines |
| 11 | Figure legend | roof (>= 0.50), background (<= 0.30) | roof (≥ 0.50), background (≤ 0.30) | ASCII operators in a figure |
| 11 | Title | Teacher, pseudo-label, student | Teacher, pseudo-labels and student | Reads as a list fragment |

### Page 12: Calibrated pseudo-labels and self-training

| Page | Element | Current text | Corrected text | Reason |
|---|---|---|---|---|
| 12 | Bullet 2 | Default cut-offs fail, so we set them on the 76 calib crops | Default cut-offs fail, so they were set on the 76 calibration crops | Abbreviation, passive is more formal |
| 12 | Bullet 3 | Roof at or above 0.50 (82% precise); background at or below 0.30 (98.6% precise) | Roof at or above 0.50 (82% precision); background at or below 0.30 (98.6% precision) | Noun form |
| 12 | Layout | Bullet 1, chart header and orange heading all repeat "outputs span 0.27 to 0.73" | Keep it once (chart header) | Triple repetition |
| 12 | Bar axis | 0 / 0.30 / 0.50 / 1.0 | 0.00 / 0.30 / 0.50 / 1.00 | Decimal consistency |
| 12 | Chart label | Teacher roof probability (A2S + S2A, 8-way TTA, mean) | define A2S and S2A in the notes or caption | Unexplained abbreviations |
| 12 | Note | "a standard cut-off like 0.25 or 0.75" | "a standard pair of cut-offs such as 0.25 and 0.75" | Precision |

### Page 13: From pixels to energy

| Page | Element | Current text | Corrected text | Reason |
|---|---|---|---|---|
| 13 | Title block | Title indented at a different x position from other slides | Align with house title position | Layout |
| 13 | Bullet 1 | Roof area: A = pixel count x GSD², GSD = 0.266 m | Roof area: A = N_px × GSD², where GSD (ground sampling distance) = 0.266 m | ×; expand GSD |
| 13 | Bullet 2 | Capacity: P = A x k_usable / 10 m² per kWp (MNRE: 10 to 12 m² of shadow-free roof per kWp) | Capacity: P = A × k_usable ÷ (10 m²/kWp), following MNRE guidance of 10 to 12 m² of shadow-free roof per kWp | ×; mixed "/" and "per"; expand MNRE once |
| 13 | Bullet 3 | k_usable = 0.50 (usable share, assumed; range 0.30 to 0.60); existing panels subtracted | k_usable = 0.50 (assumed usable share; range 0.30 to 0.60); existing panels are subtracted | Grammar; typeset k_usable as italic k with subscript "usable" |
| 13 | Bullet 4 | Energy: E = P x PVOUT x 0.95 (rooftop derate) | Energy: E = P × PVOUT × 0.95 (rooftop derating factor) | ×; "derate" is jargon |
| 13 | Bullet 6 | Not PVOUT x PR: that counts losses twice (22.5% too low) | PVOUT is not multiplied by a performance ratio (PR), because PVOUT already includes system losses; doing so would underestimate energy by 22.5%. | Casual fragment |
| 13 | Flow labels | x 0.266² m² per px / x k_usable 0.50 / x PVOUT x 0.95 | × 0.266² m² per px / × k_usable (0.50) / × PVOUT × 0.95 | × |
| 13 | Note | "would underestimate by about 22%" | "would underestimate by about 22.5%" | Match slide |

### Page 14: Experiments: test protocol

| Page | Element | Current text | Corrected text | Reason |
|---|---|---|---|---|
| 14 | Bullet 1 | 152 hand-drawn crops from all 16 tiles, 3 annotators | 152 hand-labelled crops from all 16 tiles, drawn by three annotators | Terminology; numbers below ten in words in prose |
| 14 | Bullet 3 | Calib half sets thresholds and cut-offs; test half only scores | The calibration half sets thresholds and cut-offs; the test half is used only for scoring | Ambiguous ("only scores") and abbreviated |
| 14 | Bullet 4 | Headline models never trained on these crops | Headline models were never trained on these crops | Missing verb |
| 14 | Bullet 5 | 95% CI by crop bootstrap: about ±0.03 | 95% confidence interval (crop-level bootstrap): about ±0.03 | Expand CI |
| 14 | Bullet 6 | Older baselines: all 152 crops, fixed 0.5 threshold (marked separately) | Older baselines: all 152 crops at a fixed 0.5 threshold (marked *) | Tie to the footnote marker |
| 14 | Grid caption | Orange: test tiles (76 crops) Blue: calib tiles (76 crops) | Schematic tile layout. Orange: test tiles (76 crops); blue: calibration tiles (76 crops) | The note says the grid is schematic; separator missing |
| 14 | Note | "...check the arrangement against the tile map before presenting." | (delete the instruction; fix the grid or keep "schematic" on the slide) | Internal to-do left in speaker notes |

### Page 15: Experiments: what failed

| Page | Element | Current text | Corrected text | Reason |
|---|---|---|---|---|
| 15 | Chart label | Eight self-training arms (A to M) | Eight self-training arms (labelled A to M) | "A to M" is 13 letters for 8 arms; explain or relabel |
| 15 | Box 1 | Every route from the AIRS model stays below 0.32 | Every adaptation route from the AIRS model stays below IoU 0.32* | Add metric and protocol marker |
| 15 | Box 3 | Why: the AIRS model predicts about 5.7% roof on Jaipur, where about 28% is true. FDA and histogram matching made it worse. | Reason: the AIRS model labels about 5.7% of Jaipur pixels as roof, against a true share of about 28%. Fourier domain adaptation (FDA) and histogram matching made results worse. | "Why:" informal; expand FDA |
| 15 | Box 3 | Footprint training (0.706) worked in Jaipur but is not portable | Footprint training (IoU 0.706) worked in Jaipur but does not transfer to other cities without a footprint database | Clarify "portable" |
| 15 | Note | "nine self-training arms" | "eight self-training arms plus the best arm (R)" or match the chart | Note and chart count differ |
| 15 | Note | "about 6% roof" | "about 5.7% roof" | Match slide |

### Page 16: Experiments: what worked

| Page | Element | Current text | Corrected text | Reason |
|---|---|---|---|---|
| 16 | Box 2 | Route B: CrossEarth soft maps, then a ResNet-34 student. IoU 0.706 ± 0.005 | Route B: CrossEarth soft maps distilled into a ResNet-34 student; IoU 0.706 ± 0.005 (three seeds) | No Route A on the slide; see top-10 item 6 |
| 16 | Box 3 | Route C: self-trained CrossEarth, no footprints. IoU 0.717 (one run) | Route C: self-trained CrossEarth without footprints; IoU 0.717 (single run) | Fragments |
| 16 | Box 4 | Helped: TTA +0.010 | Helped: test-time augmentation, +0.010 IoU | Duplicates box 1; add unit |
| 16 | Box 5 | No gain: seed ensembles, MiT-B2, edge-weighted loss, 76-crop fine-tune | No gain: seed ensembles, MiT-B2 encoder, edge-weighted loss, fine-tuning on 76 crops | "edge-/weighted" breaks across lines; noun phrase |
| 16 | Caption | Footprint route (not portable), the shift: one example crop (calib half) | Footprint route: effect of the 7 px south, 3 px west shift on one calibration crop | Comma splice, unclear |
| 16 | Note | "the shift alone adds about 0.04 IoU on every seed" | (fine) | |

### Page 17: Results vs baselines

| Page | Element | Current text | Corrected text | Reason |
|---|---|---|---|---|
| 17 | Chart label | ResNet34 on shifted Open Buildings labels | ResNet-34 on shifted Open Buildings labels | Name consistency |
| 17 | Chart label | Best annotation-free arm | Best self-training arm (R) | p15 calls the same bar "Best self-training arm (R)" |
| 17 | Box 1 | +0.040 over CrossEarth zero-shot (0.677 to 0.717) | +0.040 IoU over zero-shot CrossEarth (0.677 to 0.717) | Unit; "zero-/shot" breaks across lines |
| 17 | Box 3 | About equal to the 0.706 models: one run, CI about ±0.03 | Statistically indistinguishable from the 0.706 models (single run; 95% CI about ±0.03) | Fragment |
| 17 | Bottom box | Older protocol (all 152 crops, fixed 0.5, hatched bars): AIRS source 0.154, our run of DUDA 0.274. Scale only, different data: about 86% of Inria supervised (0.831). | Hatched bars: older protocol* (all 152 crops, fixed 0.5 threshold); our run of DUDA scored 0.274. For scale only (different data): 0.717 is about 86% of supervised Inria performance (0.831). | Fragments; DUDA is not on the chart; 0.831 vs p7 best Inria 0.837 and the note says "Inria best", align the wording |
| 17 | Note | "Line B is from an older protocol" | "The hatched bars are from an older protocol" | No "Line B" exists on the slide |

### Page 18: Results: qualitative examples

| Page | Element | Current text | Corrected text | Reason |
|---|---|---|---|---|
| 18 | Bullet 1 | Four hand-labelled crops, chosen for variety, not for score | Four hand-labelled crops, chosen for variety rather than score | Smoother register |
| 18 | Bullet 2 | Image, hand label, ours (self-trained CrossEarth, + TTA) | Columns: image, hand label, Open Buildings, ours (self-trained CrossEarth with TTA) | Omits the Open Buildings column shown; "+ TTA" |
| 18 | Bullet 3 | Dense and cluttered crops stay hard: 0.48 and 0.32 IoU on two of the four | Dense and cluttered scenes remain difficult (IoU 0.48 and 0.32) | Metric order; informal "stay hard" |
| 18 | Bullet 4 | Two crops are from the calib half, two from the test half | Two crops are from the calibration half and two from the test half | Abbreviation |
| 18 | Row labels | Easy | Sparse, regular layout | "Easy" is informal |

### Page 19: Results: why below supervised SOTA

| Page | Element | Current text | Corrected text | Reason |
|---|---|---|---|---|
| 19 | Title | Results: why below supervised SOTA | Results: why accuracy is below the supervised state of the art | Fragment; unexpanded SOTA |
| 19 | Banner | 93% of wrong pixels are on roof edges; ignoring a 3 px band: 0.706 to 0.776 | 93% of misclassified pixels lie on roof edges; ignoring a 3 px band raises IoU from 0.706 to 0.776 | Fragment; "wrong pixels" informal |
| 19 | Box 1 | Tiny roofs: 23x smaller than in AIRS | Small roofs: 23× smaller than in AIRS | × |
| 19 | Box 3 | Off-nadir imagery: footprints sit 1.6 to 2 m off the roofs | Off-nadir imagery: footprints are offset 1.6 to 2.0 m from the visible roofs | Decimal consistency, register |
| 19 | Box 4 | Annotators differ: area ratio 1.02 vs 1.24 to 1.37 | Annotator disagreement: labelled-area ratio 1.02 for one annotator vs 1.24 to 1.37 for the others | Unclear what is compared |
| 19 | Chart y-axis | IoU of the 0.706 model | IoU of the ResNet-34 student (0.706) | Name the model |

### Page 20: Results: Jaipur energy estimate

| Page | Element | Current text | Corrected text | Reason |
|---|---|---|---|---|
| 20 | Box 3 | 50% usable roof assumed | Assumes 50% usable roof | Grammar (optional) |
| 20 | Box 4 | ...10 m² per kWp. Existing rooftop PV (59 to 94 MWp, lower bound) already removed | ...10 m² per kWp. Existing rooftop PV (59 to 94 MWp, a lower bound) has already been subtracted. | Missing verb and full stop |
| 20 | Box 5 | Usable share is not measured, so it is the dominant uncertainty; segmentation is about 2%. ... At 0.60: 2.6 to 2.9 GWp | The usable share is not measured and is the dominant uncertainty; segmentation contributes about 2%. ... At 0.60: 2.6 to 2.9 GWp. | "segmentation is about 2%" is ungrammatical; final full stop |
| 20 | Chart | k_usable = 0.33 row | add a label explaining 0.33, or drop the row | Text boxes mention 0.30, 0.50, 0.60 only |
| 20 | Chart header | TWh per year | TWh/yr | Unit consistency |
| 20 | Caption | Capacity range: left edge = calib-half area bias, right edge = test-half | Bar ends: left = area bias from the calibration half; right = area bias from the test half | Incomplete second clause; duplicates the chart axis label (keep one) |

### Page 21: Our contributions

| Page | Element | Current text | Corrected text | Reason |
|---|---|---|---|---|
| 21 | Title | Our contributions (black, underlined) | Contributions (house title style) | Title style |
| 21 | Bullet 1 | Hand-labelled roof test set for an Indian city (to our knowledge, the first) | To our knowledge, the first hand-labelled rooftop test set for an Indian city | Hedge placed awkwardly |
| 21 | Bullet 3 | Self-trained CrossEarth with calibrated pseudo-labels: 0.677 to 0.717 | Self-training CrossEarth with calibrated pseudo-labels raises IoU from 0.677 to 0.717 | No metric, no verb |
| 21 | Bullet 4 | Small student: 0.706 ± 0.005 (3 seeds), no footprints needed | A small student model reaches IoU 0.706 ± 0.005 (three seeds) without footprints | Fragment |
| 21 | Bullet 6 | Finding: source choice mattered more than adaptation method | Finding: the choice of source model mattered more than the adaptation method | Articles missing |
| 21 | Bullet 7 | Pixels to energy for Jaipur, with an error budget | An end-to-end pixel-to-energy estimate for Jaipur with an error budget | Fragment |

### Page 22: Conclusion

| Page | Element | Current text | Corrected text | Reason |
|---|---|---|---|---|
| 22 | Big numbers | 0.154* / 2 routes / 0.717 | IoU 0.154* / Two routes / IoU 0.717 | Unlabelled metric; numeral at start of a label |
| 22 | Problem bullet 1 | Western-trained roof model collapsed on Jaipur | The roof model trained on New Zealand data failed on Jaipur | "collapsed" informal; "Western" vague |
| 22 | Problem bullet 2 | UDA from that model stayed below 0.32* | Domain adaptation from that model stayed below IoU 0.32* | Metric |
| 22 | What we did bullet 1 | Foundation model plus self-training of CrossEarth | Self-training of the CrossEarth foundation model | Redundant |
| 22 | What we did bullet 2 | Small ResNet-34 student for city-scale runs | A small ResNet-34 student for city-scale inference | Article |
| 22 | Repetition | "no Jaipur labels used for training" appears in both column 2 and column 3 | Keep it once (column 3) | Duplicate |
| 22 | Result bullet 1 | No Jaipur labels used for training; about equal to the 0.706 route | No Jaipur labels used for training; on par with the 0.706 routes | "route" vs "routes" (two 0.706 models) |
| 22 | Footnote | *All 152 crops, fixed 0.5 threshold. Others: 76 test crops. | *All 152 crops, fixed 0.5 threshold. All other scores: 76 test crops, threshold set on the calibration half. | Match the p9 footnote |
| 22 | Note | "the model that did well on New Zealand roofs collapsed on Jaipur" | "...performed poorly on Jaipur" | Register |
| 22 | Note | "on the 166 crops our label review rated best" | clarify the 166 vs 152 vs 187 crop sets | Third crop count in the deck |

### Page 23: Future plan

| Page | Element | Current text | Corrected text | Reason |
|---|---|---|---|---|
| 23 | Title | Future plan | Future work | Standard heading; match outline |
| 23 | Subtitle | Making the result trustworthy (starts left of the title margin) | Strengthening the evidence (aligned with the title) | Misaligned; "trustworthy" implies it currently is not |
| 23 | Bullet 1 | Second seed for 0.717; repeat on a second city | Repeat the 0.717 run with further random seeds and on a second city | Fragment |
| 23 | Bullet 2 | Rerun on licensed imagery (licence of current tiles unresolved) | Re-run the pipeline on licensed imagery (the licence status of the current tiles is unresolved) | Fragment |
| 23 | Bullet 3 | Panel model on Jaipur to map existing PV properly | Train the panel model on Jaipur data to map existing PV reliably | "properly" informal; no verb |
| 23 | Bullet 6 | Release the test set if the licence allows | Release the test set if the imagery licence permits | Formal verb |
| 23 | Note | "the imagery looks Google-sourced" | "the imagery appears to be sourced from Google" | Register |

### Page 24: References

| Page | Element | Current text | Corrected text | Reason |
|---|---|---|---|---|
| 24 | Overall | Refs 1 to 6: Times bold, venue first, authors last; refs 7 to 15: Arial bold, short form | One style for all, e.g. "[n] Author(s), "Title," Venue, Year. URL/DOI." in one font, regular weight | Two inconsistent styles |
| 24 | Ref 1 | MICCAI / U-Net: ... / Ronneberger et al., 2015. https://arxiv.org/abs/1505.04597?utm_ | [1] O. Ronneberger, P. Fischer and T. Brox, "U-Net: Convolutional networks for biomedical image segmentation," MICCAI, 2015. https://arxiv.org/abs/1505.04597 | Tracking parameter; order |
| 24 | Ref 2 | Joule (Cell Press):2018. / Deployment Database in the United States / DeepSolar: A Machine Learning Framework to Efficiently Construct a Solar / Yu, J., et al. Link | [2] J. Yu et al., "DeepSolar: A machine learning framework to efficiently construct a solar deployment database in the United States," Joule, 2018. (DOI or publisher URL) | Title lines in wrong order; missing space after colon; bare "Link" to ResearchGate |
| 24 | Ref 3 | 3.Scientific Data (Nature) ... Bradbury, K., et al. (2016). | [3] K. Bradbury et al., "Distributed solar photovoltaic array location and extent dataset for remote sensing object identification," Scientific Data, 2016. https://www.nature.com/articles/sdata2016106 | Missing space after "3."; title differs from p30 |
| 24 | Ref 4 | ...Mapping of Buildings. https://... Chen, J., et al. (2019). | [4] Q. Chen et al., "Aerial imagery for roof segmentation: A large-scale dataset towards automatic mapping of buildings," ISPRS J. Photogramm. Remote Sens., 2019. (URL) | Author after URL; check first-author initial against the paper |
| 24 | Ref 5 | BDAPPV: ... from Aerial and  Satellite Imagery. | [5] A. Kasmi et al., "..." Remote Sensing, 2023. https://www.mdpi.com/2072-4292/15/5/1342 | Double space; check that the title and venue match the actual paper (BDAPPV is published in Scientific Data; the MDPI link may be a different paper) |
| 24 | Ref 6 | Maxar (WorldView-3 data). Clark, C. N., et al. (2023). arXiv id to verify | [6] C. N. Clark et al., "Investigating the resolution-performance trade-off for solar panel detection using satellite imagery," (venue), 2023. (verified URL) | Placeholder and dummy link `2303.XXXX`; "Maxar" is not a venue. Remove the reference if it cannot be verified before the talk |
| 24 | Ref 7 | Gong et al. CrossEarth. arXiv 2410.22629 | [7] Z. Gong et al., "CrossEarth: ...," arXiv:2410.22629, 2024. | Missing title and year |
| 24 | Ref 9 | Guthula et al. Align and Segment. arXiv 2607.10841 (numbers unverified) | [9] ... Guthula et al., "...," arXiv:2607.10841, 2026. | "(numbers unverified)" does not belong in a reference; move the caveat to p7 |
| 24 | Refs 11, 12 | UANet. arXiv 2307.12309 / UAGLNet. arXiv 2512.12941 | add authors, title, year | Incomplete entries |
| 24 | Ref 14 | Google Open Buildings. sites.research.google/open-buildings | [14] Google Research, "Open Buildings," https://sites.research.google/open-buildings (accessed Nov. 2026). | Missing scheme and access date |
| 24 | Ref 15 | Global Solar Atlas. Solargis data v2.2.68 | [15] Solargis / World Bank Group, "Global Solar Atlas 2.0," data v2.2.68, https://globalsolaratlas.info (accessed Nov. 2026). | Missing publisher, URL and date |
| 24 | Missing entries | PM Surya Ghar (p3), MNRE guidance (p13), WHU, Inria, DAFormer, HRDA, MIC, DINOv2, Mask2Former, Reins, SAM, FDA, Bhopal usable-share source (p20 chart) | add, or mark the slides with the source line | Claims on slides without a reference |
| 24 | Link colour | Red underlined links | Use the body colour or dark green | Red reads as an error highlight |
| 24 | Note | "The Align and Segment numbers are unverified, and the Clark et al. arXiv id is still to be checked." | Resolve both before the talk and delete this sentence | Admits unfinished work to the panel |

### Page 25: Thank you

| Page | Element | Current text | Corrected text | Reason |
|---|---|---|---|---|
| 25 | Text | THANK YOU! | Thank you | Sentence case; exclamation mark is informal (optional: add "Questions?") |
| 25 | Note | "the Round-1 details" | "the Round 1 details" | Round naming |

### Page 26: Backup divider

| Page | Element | Current text | Corrected text | Reason |
|---|---|---|---|---|
| 26 | Text | Backup | Backup slides: Round 1 material | Tells the panel what follows |

### Pages 27 to 39: Round 1 backup

| Page | Element | Current text | Corrected text | Reason |
|---|---|---|---|---|
| 27 to 39 | Round tag | "Round 1" tag appears only on p27 and p28 (Canva text also has a "Round 1" label near the literature review that is not visible in the PDF) | Put the same "Round 1" tag in the same corner on every backup slide | Consistency; possible hidden element |
| 27 | Title | Problem Statement | Problem statement | Sentence case |
| 27 | Image text | "...are treated as isolated tasks — no pipeline links both..." and "...energy metrics — area (m²)..." | "...are treated as isolated tasks; no pipeline links both..." / "...energy metrics: area (m²) and capacity (kW)..." | Em dashes in the image text |
| 28 | Title | Objective (underlined) | Objectives (Round 1) | Plural, three objectives; title style |
| 28 | Layout | Fully justified bullets with wide gaps ("Build   a   two-stage   pipeline") | Left-align | Rivers of white space |
| 28 | Bullet 1 | Build a two-stage pipeline - segment rooftops (M₁) and solar panels (M₂) from raw aerial RGB images, fully automated. | Build a fully automated two-stage pipeline that segments rooftops (M₁) and solar panels (M₂) in aerial RGB images. | Hyphen used as a dash |
| 28 | Bullet 2 | Convert masks into energy measurements - rooftop area, panel coverage, and capacity (kW) using P = A_solar × η. | Convert masks into rooftop area, panel coverage and capacity (kWp) using P = A_solar × η. | Hyphen as dash; capacity is not an energy measurement; serial comma used here but not elsewhere |
| 28 | Bullet 3 | Scale to full 10,000×10,000 px city images- enabling generation and loss studies... | Scale to full 10,000 × 10,000 px city images, enabling generation and loss studies... | Missing space before hyphen; hyphen as dash |
| 29 | Title | Literature Review | Literature review (Round 1) | Sentence case |
| 29 | Quote | “Convolutional Network for Biomedical  Image Segmentation” | “U-Net: Convolutional networks for biomedical image segmentation” | Actual title is plural "Networks"; double space; match ref 1 |
| 29 | Quote | “A Machine Learning Framework to Efficiently construct a Solar Deployment Database in the United States” | “DeepSolar: A machine learning framework to efficiently construct a solar deployment database in the United States” | Mixed capitalisation ("construct"); missing "DeepSolar:" |
| 29 | Bullets | ▪Encoder-decoder ... (no space after ▪) | ▪ Encoder-decoder ... | Spacing after bullet glyph |
| 29 | Bullet | Skip connections → preserves spatial detail for segmentation | Skip connections preserve spatial detail for segmentation | Arrow used as prose; verb agreement |
| 29 | Bullet | Detected ~1.47M solar installations across contiguous US | Detected about 1.47 million solar installations across the contiguous US | "~" and "M" informal; article |
| 29 | Bullet | ⚠ CAM segmentation less precise than pixel-level methods | Limitation: class activation map (CAM) segmentation is less precise than pixel-level methods | Warning emoji used as an icon; unexpanded CAM |
| 29 | Bullets | "·" used as a separator (EM + light microscopy · Code: public) | use a semicolon | Symbol as punctuation |
| 30 | Title | Literature Review | Literature review (Round 1) | Sentence case |
| 30 | Headings | Crowdsourced US Dataset / AIRS Dataset | Crowdsourced US dataset / AIRS dataset | Sentence case |
| 30 | Quotes | "Distributed Solar PV Array ..." (straight quotes) | curly quotes as on p29; title should match ref 3 | Quote style; title mismatch with ref 3 |
| 30 | Bullet | 601 TIFs (5000×5000 px, 0.3 m/px) - 4 California cities | 601 TIFF images (5,000 × 5,000 px, 0.3 m/px) from four Californian cities | Hyphen as dash; thousands separator |
| 30 | Bullet | Same 0.3 m/px resolution as our target → direct benchmark | Same 0.3 m/px resolution as our Round 1 target, so it serves as a direct benchmark | Arrow as prose; "our target" is now Jaipur at 0.266 m/px |
| 30 | Bullet | Baselines: PSPNet, FPN, FPN+MSFF - all IoU > 0.88 | Baselines: PSPNet, FPN and FPN+MSFF, all with IoU above 0.88 | Symbols as prose |
| 30 | Bullet | Our U-Net ResNet-34: IoU 0.9016 > PSPNet baseline (0.899) | Our U-Net (ResNet-34): IoU 0.8664 on the full test set (0.9016 on a 210-tile subset); PSPNet baseline 0.899 | Contradicts p4 and p38, which give 0.8664 as the headline |
| 31 | Title | What is semantic segmentation | What is semantic segmentation? | Missing question mark (p10 has one) |
| 31 | Text box | "...human-labelled ground- truth mask..." | "...human-labelled ground-truth mask..." | Stray space |
| 31 | Text box | "Inference: give it a new image - it produces   a coloured mask..." | "Inference: given a new image, the model produces a coloured mask..." | Hyphen as dash; extra spaces |
| 31 | Image | Legend "backgr" truncated; decoder box text "Predicts per-pixel class" clipped at right edge; overlay "Bottleneck" box leaves letters "C" and "n" of the underlying image visible | Re-export the diagram or redraw it | Clipped and overlapping text |
| 31 | Image | Blurry, low-resolution diagram | Use a sharper version | Legibility |
| 32 | Title | Experimentation and Results / Dataset Preprocessing (AIRS tiling) | Experiments and results (Round 1): dataset preprocessing, AIRS tiling | Duplicate title (also p33, p36); title case |
| 32 | Image text | Original images: 10,000 × 10,000 (very large) | Original images: 10,000 × 10,000 px | "(very large)" informal; unit |
| 32 | Image text | Generated ~128k training samples | Generated about 128,000 training samples | "~" and "k" informal |
| 33 | Title | Experimentation and Results / Dataset Preprocessing (BDAPPV) | Experiments and results (Round 1): dataset preprocessing, BDAPPV | Duplicate title; title case |
| 33 | Image text | Filtered extremely small/noisy panel regions (<0.1%) | Removed very small or noisy panel regions (below 0.1% of the image) | Slash and symbol as prose |
| 34 | Title | Experiment | U-Net architecture (Round 1) | Vague title |
| 34 | Figure | U-Net diagram reproduced without credit | add "Figure adapted from Ronneberger et al. (2015) [1]" | Uncredited figure |
| 34 | Logo | Logo sits lower and further right than on other slides | Align with the other slides | Layout |
| 35 | Title | Changes to U-Net (starts at the left edge) | Changes to U-Net (aligned with the standard margin) | Layout |
| 35 | Bullet | Composite loss = Dice + Binary Cross Entropy | Composite loss: Dice + binary cross-entropy | Capitalisation, hyphenation |
| 35 | Bullet | Mixed precision (AMP) → faster training, lower memory | Mixed-precision training (AMP) for faster training and lower memory use | Arrow as prose |
| 35 | Image legend | "Encoder (Res...34)Decoder" overlapping | Fix the legend in the source image | Overlapping text |
| 35 | Bullet | ResNet-34 encoder (ImageNet pretrained) | ResNet-34 encoder (ImageNet-pretrained) | p39 uses "pre-trained"; pick one ("pretrained") |
| 36 | Title | Experimentation and Results | Example predictions (Round 1) | Duplicate title |
| 36 | Captions | "512 × 512  Input Image" / "512 × 512 Output" / "400 × 400 Output Image" | "512 × 512 input image" / "512 × 512 output mask" / "400 × 400 output mask" | Double space, inconsistent labels, title case |
| 37 | Title | Estimated Energy per Solar Panel | Estimated capacity per solar panel | The slide computes capacity (kW), not energy; its own footer says "Energy estimate is computed as: Solar Capacity (kW) = ..." |
| 37 | Image text | GSD (AIRS) = 0.075 m/pixel vs side panel "GSD = 0.1 m/px" | use the GSD of the image actually shown, in one place | Two GSD values on one slide; the example is a BDAPPV image, not AIRS |
| 37 | Image text | segmentation → area → capacity; More detected panel pixels → higher estimated capacity | segmentation, then area, then capacity; More detected panel pixels give a higher estimated capacity | Arrows as prose |
| 38 | Title | Results – Rooftop Segmentation | Results: rooftop segmentation (Round 1) | Sentence case; colon style |
| 38 | Overlay | Headline: IoU 0.8664 on the full 13,096-tile test. 0.9016 is a 210-image subset. (orange text squeezed beside the title) | Move to a footnote: "Headline: IoU 0.8664 on the full 13,096-tile test set; 0.9016 is on a 210-tile subset." | Crowds the title; "image" vs "tile" |
| 38 | Table | PSPNet [1] | PSPNet [4] (or the correct number in the rebuilt list) | Ref 1 is U-Net |
| 38 | Table | 0.8990 (here) vs 0.899 (p30) | 0.899 in both | Decimal places |
| 38 | Image text | Optimizer: AdamW | Optimiser: AdamW | British spelling |
| 39 | Title | Results – Solar Panel Segmentation (Stage 2) | Results: solar panel segmentation, stage 2 (Round 1) | Sentence case; colon style |
| 39 | Table | Kasmi et al. [2] | Kasmi et al. [5] | Ref 2 is DeepSolar |
| 39 | Image text | Optimizer; pre-trained; Early Stopping; Strong Performance | Optimiser; pretrained; early stopping; strong performance | Spelling and capitalisation consistency |
| 39 | Image text | Generalisation gap ... < 0.6 IoU points | Generalisation gap between validation (0.8540) and test (0.8484) below 0.006 IoU | "IoU points" is ambiguous (0.0056 IoU = 0.56 percentage points) |
| Hidden | Canva text | resultssolar pnael | (delete) | Stray hidden text with a typo; not visible in the PDF but present in the design |

---

## D. Layout issues visible in the PDF (summary)

- Watermarks: p3 (Dreamstime), p4 (Made with Napkin), p33/p36/p37/p39 Google imagery watermarks (also relevant to the open licence question on p23).
- Clipped or broken text: p10 "26.6 / cm/px" line break, p11 "65 / min", p16 "edge- / weighted", p17 "zero- / shot", p7 "0.62†" orphan, p31 "backgr" and "class" clipped, p31 underlying "C...n" letters visible behind the Bottleneck box, p35 legend overlap.
- Inconsistent title fonts, colours and positions (see top-10 item 9); logo offset on p5, p22 and p34.
- Large empty areas on p18 (left half below bullets), p21 and p23 (bottom half). Consider larger type or a figure.
- Low-resolution images on p31, p32, p33, p37 to p39.
