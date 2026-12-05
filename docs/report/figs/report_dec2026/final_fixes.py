r"""Text corrections applied on top of the .docx wording when building the final PDF.

Each entry is (old, new, reason). `old` must occur exactly once in full_report/report.tex, so a changed
Doc makes the build stop here instead of silently skipping a fix.
"""

FIG = lambda name: r"Figure~\ref{fig:fig_%s}" % name

FIXES = [
    # factual corrections, each checked against the repo or the report's own tables
    ("drew roof outlines by hand on 200 crops of", "drew roof outlines by hand on 187 crops of",
     "review_v2/index_v2_all.csv lists 187 labelled crops (152 + 35 later); 200 was the number sampled"),
    ("The calibration IoU is stable at about 0.70 for every seed.",
     "On the same set the calibration IoU is stable at about 0.67 for every seed.",
     "student_a2s_soft*.json, 152-crop set"),
    ("worse than the plain teacher on both halves", "worse than the plain averaged teacher on both halves",
     "0.701 is the A2S + S2A average (crossearth-hand-scoring README)"),
    ("Table 4.3 gives the results for both released building checkpoints.",
     "Table 4.3 gives the results for the A2S checkpoint, with and without test-time augmentation.",
     "Table 4.3 has only A2S rows"),
    ("The values in the table span what we found in the literature, with 0.30 used for Bhopal [30] and 0.60 as our earlier assumption.",
     "The values in the table, together with the 0.30 case below, run from the figure used for Bhopal [30] to our earlier assumption of 0.60.",
     "Table 4.8 starts at 0.33, not 0.30"),
    (r"\bibitem{ref30} Saha and Mandal, study of rooftop solar potential for Bhopal, Current Urban Studies, vol. 4, no. 3, 2016. [full title and initials to be completed]",
     r"\bibitem{ref30} K. Saha and N. R. Mandal, ``Estimating solar PV potential for sustainable energy planning in tier-II cities of India: Case of Bhopal City,'' Current Urban Studies, vol. 4, no. 3, pp. 356-375, 2016.",
     "publisher page, doi 10.4236/cus.2016.43024"),
    # corrections from the 5 Dec audit
    ("followed by our implementation of DUDA [16] with a MiT-B5 teacher.",
     "followed by our implementation of DUDA [16] with a MiT-B5 teacher. The DUDA run, and the self-training arms it was set up to match, used only 125 labelled AIRS crops as source data.",
     "experiments/2026-10-30-duda/README.md"),
    ("They had failed because the source model was too weak for any of them to recover from.",
     "The most likely reason is that the source model, with little labelled source data behind the self-training runs, was too weak for any of them to recover from.",
     "claim softened: baselines used a small source set"),
    ("The main lesson is that the choice of source model mattered more than the choice of adaptation method.",
     "The main lesson, from what we tried, is that the choice of source model mattered more than the choice of adaptation method. Our self-training runs had little labelled source data, so we cannot say how far they would have gone with more of it.",
     "claim softened"),
    ("around four standard deviations of the seed-to-seed noise.",
     "around four standard deviations of the seed-to-seed noise. This counts seed noise only: 0.708 lies inside the teacher's 95\\% interval of 0.661 to 0.715.",
     "Table 4.3 interval"),
    (r"About 93\% of the remaining error lies on roof edges.",
     r"In the footprint-trained model, which scores about the same, about 93\% of the wrong pixels lie on roof edges and partly covered roofs.",
     "Section 4.8 was measured on that model"),
    ("A plain fixed threshold gave 0.6165.",
     "A plain fixed threshold gave 0.6165. These target scores are each at the best scoring threshold for that run, and the September runs used the earlier training set without panel-free images (Section 3.7).",
     "diagnostics/s4_crossdomain.json: best at 0.1; S1 README on the shared defect"),
    (r"per kWp $\times$ PVOUT 1,630 $\times$ 0.95 \\",
     r"per kWp $\times$ PVOUT 1,630 $\times$ 0.95, with area corrected by the hand-label area ratio and existing panels subtracted \\",
     "Table 3.1 omitted two steps of Section 3.8"),
    # references to the added figures
    ("Table 1.1 lists the differences we measured between the two datasets.",
     "Table 1.1 lists the differences we measured between the two datasets, and " + FIG("domain_gap") + " plots three of them.",
     "figure reference"),
    ("The system has a teacher and a student.",
     "The system has a teacher and a student (" + FIG("pipeline") + ").", "figure reference"),
    ("Table 4.1 gives the first round of adaptation methods.",
     "Table 4.1 and " + FIG("adaptation_ob") + " give the first round of adaptation methods.", "figure reference"),
    ("scored on them (Table 4.2).", "scored on them (Table 4.2, " + FIG("hand_iou_models") + ").", "figure reference"),
    ("0.696 and 0.702, so most", "0.696 and 0.702 (" + FIG("epochs") + "), so most", "figure reference"),
    ("Table 4.5 places this result next to the other routes.",
     "Table 4.5 and " + FIG("teacher_student") + " place this result next to the other routes.", "figure reference"),
    ("From the AIRS model's 0.155, the improvement is about 4.6 times.",
     FIG("qualitative") + " shows the student's output on four test crops. From the AIRS model's 0.155, the improvement is about 4.6 times.",
     "figure reference"),
    ("on the test half of the earlier 152-crop set. This analysis",
     "on the test half of the earlier 152-crop set (Table 4.7, " + FIG("error_edges") + "). This analysis", "figure reference"),
    ("in 135 to 151 crops.", "in 135 to 151 crops (" + FIG("solar") + ").", "figure reference"),
    ("The spread across the rows of Table 4.8 is much larger",
     "The spread across the rows of Table 4.8 (" + FIG("energy") + ") is much larger", "figure reference"),
    (r"giving a total of $\pm$15.2\%.", r"giving a total of $\pm$15.2\% (" + FIG("error_budget") + ").", "figure reference"),
]


def apply(tex):
    for old, new, reason in FIXES:
        n = tex.count(old)
        assert n == 1, "expected once, found %d (%s): %s" % (n, reason, old)
        tex = tex.replace(old, new)
    return tex
