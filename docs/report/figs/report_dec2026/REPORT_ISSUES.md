# Things to check in the report text (5 Dec 2026)

Found while building the figures, from the .docx exported at 12:48 on 5 Dec. The Google Doc is unchanged. In the final PDF, the three checked items below, reference [30], the Table 4.3 sentence and the 0.30 sentence in Section 4.10 are fixed (see `final_fixes.py`); the rest are not.

## Checked against repo files

1. **Section 4.6, calibration IoU.** "The calibration IoU is stable at about 0.70 for every seed" follows a sentence about the 152-crop set. On that set it is about 0.67 (`diagnostics/hand_labels/student_a2s_soft*.json`). About 0.70 is the value on the 166-crop set.
2. **Section 4.7, SAM.** "Worse than the plain teacher ... against 0.701": 0.701 is the *averaged* A2S + S2A teacher (`experiments/2026-11-22-crossearth-hand-scoring/README.md`).
3. **Section 3.2.2, crop count.** The report says 200 crops were drawn. `diagnostics/hand_labels/review_v2/index_v2_all.csv` lists 187 (166 best, 14 usable, 7 bad).

## Flagged during the figure work, not independently re-checked

- Reference [30] still prints "[full title and initials to be completed]".
- Section 4.5 says Table 4.3 gives both released checkpoints; its two rows are both A2S.
- Section 4.10 says the table spans the literature with 0.30 (Bhopal) at the low end; Table 4.8 starts at 0.33, which is not explained.
- Section 3.8 says area is divided by the area ratio, but equations 3.6 and 3.7 do not include it. The Table 3.1 energy row also omits that and the existing-panel subtraction.
- Sections 3.1 and 3.2.2 say test crops are only used for scoring; Table 4.8 also uses the test-half area ratio.
- Sections 4.6 and 4.12: "4.6 times" and "about 0.19 above the footprints" compare scores from different crop sets and threshold rules.
- Section 4.6: "better than its own teacher ... four standard deviations" counts seed noise only; 0.708 is inside the teacher's 95% CI.
- Section 4.12: "93% of the remaining error lies on roof edges" was measured on the Open Buildings model on the 152-crop set, and the category includes partly covered roofs.
- "Earlier test set" means 152 crops in most places but 136 in the Table 4.2 caption.
- Section 4.11 mentions 35 later-labelled crops left in training; Section 3.2.3 does not.
- The September error budget's PVOUT share used an older, wider PVOUT range than the Global Solar Atlas values now quoted.
- Section 4.3 panel IoUs predate the fix for the missing no-panel training images (Section 3.7).
- Section 5.1 mentions the encoder ranking reversing and a confidence filter hurting; no Chapter 4 result shows either.
- Table 2.1 cites Kasmi et al. [4] for the model comparison and provider drop; Section 2.7 credits the drop study to [25].
