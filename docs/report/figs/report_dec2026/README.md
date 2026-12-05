# Figures for the December 2026 report

LaTeX (TikZ / pgfplots) figures for the B.Tech project report, plus a LaTeX copy of the whole report.

| What | Where |
|---|---|
| Each figure as PDF and 300 dpi PNG (use the PNG in Word or Google Docs) | `out/` |
| All figures in one PDF with captions | `out/all_figures.pdf` |
| Captions and where each figure goes | `CAPTIONS.txt` |
| Full report in LaTeX with the figures placed | `full_report/report.pdf` |
| Report in the LNMIIT template (the one to finish and submit) | `lnmiit/Main.pdf`, made by `python make_lnmiit.py` |
| What is still left before submission | `LNMIIT_CHECKLIST.md` |

Rebuild (needs MiKTeX):

    python qual_prep.py          # only for the qualitative figure
    python build.py              # all figures
    python make_preview.py       # combined preview
    cd full_report
    python -I convert.py         # reads the .docx (path is set inside the script)
    python -I check_fidelity.py
    latexmk -g -pdf -interaction=nonstopmode report.tex

Plotted numbers follow the report's tables and text. Source comments are at the top of or inside each `.tex`.
`fig_qualitative` and the report PDF contain Jaipur imagery, whose licence is still unresolved (see `docs/imagery_provenance.md`).
