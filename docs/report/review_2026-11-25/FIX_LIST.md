# Deck fix list, 2026-11-25 (BTP Round 2: Adapting to Indian cities, Canva DAHb1dJgXQY)

Merged from three read-only reviews in this folder. Exact replacement wording is in each report:
- `language_review.md`: spelling, capitalisation, register, references, per-page tables
- `flow_novelty_review.md`: storyline, novelty slide wording, proposed slide order, panel questions
- `numbers_review.md`: every number vs the repo, with source paths

Before-snapshot of the deck: `../versions/BTP_Round2_deck_BEFORE_review_2026-11-25_0105.pdf`.
Export an `_AFTER_` PDF to `../versions/` once the edits are done.

## A. Decisions needed first (they change many slides)

| # | Decision | Options | Note |
|---|---|---|---|
| A1 | Headline crop set | 152 (76/76, current slides) or 166 best (85/81) | Mixing them is the main numbers problem. 166 includes 35 new crops whose tiles may overlap self-training tiles; the 136-clean column avoids that. Safest: keep 152 as headline, quote 166 / 187 as a robustness line. |
| A2 | TTA rule per chart | all bars with TTA, or all without | Student 0.706 ± 0.005 is TTA on 152 but plain on 166 (TTA on 166 = 0.708 ± 0.005). |
| A3 | Open Buildings claim | keep "first city-scale check of Open Buildings, 0.50 IoU" as a contribution, or drop | Bar 0.499 is being removed; slide 17 and 21 notes still use it. |
| A4 | "Segmentation is about 2%" (slide 20) | replace with today's calib vs test bias spread (~9%) or drop | Old September budget figure. |
| A5 | 10 m²/kWp vs k_usable | confirm k_usable (D14) does not already include row spacing | Otherwise capacity is double-discounted. |
| A6 | Embedded videos | check whether `method_flow.mp4` / `pixels_to_energy.mp4` are in Canva | Both still show 5.3-6.0 GWp and 13.1 MWh / k 0.60. |

## B. Story and order (flow review)

1. Add a "What this work adds" slide right after the SOTA gap (slide 7). Add a one-sentence takeaway to the title slide.
2. Merge the test protocol (14) into the datasets slide (8); credibility must come before results.
3. Merge 11 and 12 (same cut-offs, 6,000 iterations, 65 min). Move 16's ablations and footprint image to backup.
4. Move pixels-to-energy (13) next to the energy result (20).
5. Add a robustness line: 0.715 (all 187) / 0.726 (best 166) / gap to footprint route ~0.01 on every subset; the 76-crop fine-tune gave no gain.
6. Wording: "where adaptation from the Western model failed", not "where UDA failed" (self-training CrossEarth is itself adaptation). Keep "about equal" for 0.717 vs 0.706.
7. Footnote the 0.154 → 0.717 jump as cross-protocol (AIRS at its best threshold: 0.174).
8. Target 16-17 main slides for 12-15 min. Build a Round 2 backup section (B1-B10 in the flow report) before the Round 1 slides.

## C. Contradictions and stale content (all reviews)

| Slide | Fix |
|---|---|
| 6 | Objective 4 promises a distilled U-Net for the city run; the city run uses self-trained CrossEarth. Reword. |
| 8 | "187 reviewed" next to "76 calib / 76 test": align with A1. |
| 9 / 10 | City-run arrow from self-trained CrossEarth (solid); delete Open Buildings row; student box "Student (CrossEarth A2S maps), 3 seeds". Route names (a)/(b) here vs B/C on 16: pick one naming. |
| 15 | Self-training arms "eight" on chart vs "nine" in notes. Footprint route mentioned before it is explained. |
| 16 | "TTA lifts every model" is false on 166 (student seed 1 0.710 → 0.704): say "lifts most models". |
| 17 notes | Remove "0.22 above Open Buildings" and "Line B" (not on slide). |
| 19 | "93% of wrong pixels on roof edges" → "on roof edges and partly covered roofs". |
| 20 | Chart row k 0.33 "Bhopal" vs text 0.30: make them match. A4. |
| 13 | "MNRE: 10 to 12 m²" → "MNRE ~10, PIB 10-12 m² per kWp"; add both to references (verify originals). |
| 21 notes | Open Buildings 0.50 claim (A3). |
| 22 notes | 0.726 on 166 (A1). |
| 8,920 vs ~8,900 tiles; 0.8484 vs 0.848 panel IoU | Use one value each. |
| If moving to 166 | CI ±0.025, 87% of Inria, +0.037 over zero-shot. |

## D. Language and polish (language review)

- Title slide: replace `[DATE]`; "fulfillmentof" → "fulfilment of"; clean "Supervisor :-" / "Submitted by :"; confirm the official programme name (23ucc560 suggests a different branch).
- One title convention: sentence case (about 15 titles break it; list in the report). One title font/position.
- British spelling throughout: metres, optimiser, fulfilment. "Round 1" not "Round-1"; "calibration" not "calib"; "×" not "x"; "ResNet-34".
- Spell out UDA, TTA, FDA, SOTA, GSD, PVOUT, CI at first use.
- Formal register: replace "Test honestly", "Planning is blind", "collapsed", "2 routes", "properly".
- Remove Dreamstime watermarks (slide 3) and the "Made with Napkin" badge (slide 4). Add the missing † footnote on slide 3.
- Delete hidden stray text "resultssolar pnael" (behind an image, probably p38/p39).
- Slide 14 notes: remove the to-do "check the arrangement against the tile map before presenting".
- References (24): one style; fix "arXiv id to verify" (2303.XXXX), the `?utm_` URL, bare "Link", "(numbers unverified)"; complete refs 7, 11, 12; add PM Surya Ghar, MNRE, PIB, WHU, Inria, DINOv2 and the other uncited sources. Use [n] citations on slides.
- Backup: PSPNet [1] → [4]; Kasmi [2] → [5]; p30 0.9016 vs 0.8664 headline (label as 210-tile subset); p31 clipped text; p37 titled "energy" but computes capacity, two GSD values; p38 "2,000 test tiles 0.8723" has no rooftop source (0.8723 is a BDAPPV solar val number); p32 "~128k samples" → 124,085 crops; p28 "850 kWh/m²/yr" not in repo.

## E. Slide 18 figure rebuilt (2026-11-25)
Replace the image with `docs/report/figs/qualitative_v2.png` (details in `figs/FIGS_NOTES.md`). Two old crops were
review-rejected. New caption:
"Four test-half crops, one per building-density class, each the reviewed crop closest to its class median (not chosen by score).
Self-training improves on CrossEarth zero-shot in every row: 0.74 to 0.79, 0.70 to 0.74, 0.64 to 0.74, 0.65 to 0.66.
Remaining errors are mainly at roof edges and between touching roofs."
Notes: drop "0.48 and 0.32", "Open Buildings ... all four", and "two calib, two test" (all four are test half now).
