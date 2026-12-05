# Final report: state and what is left (5 Dec 2026)

Final PDF: `lnmiit/Main.pdf` (41 pages), copied to `G:\amzn\BTP_Report_Dec2026_Final.pdf`.
It is the Google Doc text (unchanged since 2 Dec) in last semester's LNMIIT `Dissertation` class, with 11 figures and front pages.

## Changed from the Google Doc

All in `final_fixes.py`, applied at build time. The Doc itself is not edited.

| Where | Change |
|---|---|
| 3.2.2 | 200 hand-labelled crops changed to 187 (`review_v2/index_v2_all.csv`; 200 was the number sampled) |
| 4.6 | Calibration IoU "about 0.70" changed to "about 0.67" on the 152-crop set |
| 4.7 | "plain teacher" changed to "plain averaged teacher" |
| 4.5 | Table 4.3 now described as the A2S checkpoint with and without TTA |
| 4.10 | Sentence about 0.30 and 0.60 reworded, since Table 4.8 starts at 0.33 |
| [30] | Completed from the [publisher page](https://www.scirp.org/journal/paperinformation?paperid=71027) |
| 11 places | A mention of each figure added |
| Front pages | Title page, copyright, certificate added; abstract and acknowledgments newly written |

## Confirm (these are on the certificate and title page)

1. Title is the one registered. The 25 Nov deck and last semester used shorter titles.
2. Department "Computer Science and Engineering" for all three. One roll number is `23ucc`.
3. Supervisor Dr. Preety Singh, co-supervisor Dr. Aloke Datta (from the 25 Nov deck).
4. Author order: Khushi, Sirjan, Priyal.
5. Academic session 2026-2027.
6. The abstract and acknowledgments read the way the authors want.

## Library submission

From the Central Library's [Document Submission Form](https://lnmiit.ac.in/uploaded_files/Thesis_Article_BTP_Report_submission_form-update.pdf) (PDF dated 2023; copy at `G:\amzn\LNMIIT_Library_Submission_Form.pdf`):

- Tick "BTP Report"; title, name, roll number, keywords, subject area, department, LNMIIT email, alternate email and mobile, signature.
- Accept responsibility for the content (Yes/No).
- "Embargo Required (Restriction of access for full text)?" and why.
- Supervisor fills in: name, employee code, department, ORCID, email, signature; the checklist asks for the plagiarism percentage and softcopy or hardcopy. The INFLIBNET format question sits under "in case of Thesis/Dissertation".
- Lines for Assistant Registrar (Acad.) and Librarian.

Plagiarism: the [Guidelines for Teachers](https://lnmiit.ac.in/uploaded_files/7%20-%20Guidelines%20for%20Teachers.pdf) (version 1.1, 2018) say the supervisor submits a Turnitin print-out. The library's [Turnitin guide](https://lnmiit.ac.in/uploaded_files/Turnitin_user_guidelines.pdf) gives turnitinsupport@lnmiit.ac.in for account queries.

Not found in those documents or a web search: a deadline, a similarity limit, a submission address, whether the PDF must carry the signed certificate. The college mailbox was not searched. Ask the supervisor or the library.

## Embargo

The Jaipur imagery licence is unresolved (Section 4.11) and Figure 4.5 shows that imagery. Consider ticking "Embargo: Yes" and talking to the supervisor.

## Not changed

Points in `REPORT_ISSUES.md` that were not re-checked; Section 1.3 is not in the template's "Existing System" subsection form; Chapter 3 is "Proposed System" (template: "Proposed Work"); references are typed, not numbered by first citation.

## Rebuild

    python -I full_report/convert.py
    python make_lnmiit.py
    cd lnmiit
    latexmk -pdf Main.tex
