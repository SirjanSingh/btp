# Pre-submission check, 5 December 2026

A full four-part audit (figures, numbers, story, references) was started on a second account. All four runs hit the usage
limit before writing their reports, so **the report has not had a complete audit**. Below is only what was checked.

## Fixed in the PDF (in `final_fixes.py`, checked against the repo)

| Section | Problem | Change |
|---|---|---|
| 4.3 | Source data of the baselines not stated | DUDA and the arms matched to it used only 125 labelled AIRS crops (`experiments/2026-10-30-duda/README.md`) |
| 4.5, 5.1 | "Source model mattered more than method" stated too strongly | Softened, with the small source set named |
| 4.6 | "Student better than teacher" counted seed noise only | Added that 0.708 is inside the teacher's 95% interval |
| 4.3, Figure 4.7 | Panel IoUs scored at different thresholds (0.5, 0.5, 0.8, 0.1) and trained without panel-free images | Stated in text and caption |
| 4.12 | "93% on roof edges" was measured on another model | Says so now |
| Table 3.1 | Energy row left out the area correction and panel subtraction | Added |

Also checked and correct: "0.721 to 0.726" on the 136 first-round crops (`review_v2/students_tta_old152only.json`).
Figures were re-viewed when built, and their plotted values were checked against the report's tables and result files.

## Not checked

- The 33 references against their sources, including whether Table 2.1 should credit the BDAPPV model comparison to [4].
- Every number in the text traced to a result file.
- Whether all nine self-training arms used the same 125 source crops (DUDA and the arms matched to it did).
- A full examiner-style read of the argument.

## Likely viva question

"Would the adaptation methods have worked with more source data?" Honest answer: we do not know. DUDA and the matched
arms had 125 labelled AIRS crops; we did not repeat them with the full set.
