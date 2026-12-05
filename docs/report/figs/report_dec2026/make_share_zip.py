r"""Bundle every text source and figure of the December report into one zip for the team.

Output: G:\amzn\BTP_report_all_text_and_figures.zip
"""
import subprocess, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCX = Path(r"G:\amzn\BTP Report - Rooftop Solar Estimation for Jaipur (Dec 2026).docx")
OUT = Path(r"G:\amzn\BTP_report_all_text_and_figures.zip")
ROOT = "BTP_report_text_and_figures"
JUNK = {".aux", ".log", ".lof", ".lot", ".toc", ".out", ".fls", ".fdb_latexmk"}

README = """BTP report: all text and figures (5 Dec 2026)

text/original_google_doc.docx   the report as exported from the Google Doc
text/final_report_text.txt      plain text of the final PDF (includes the corrections)
text/latex/                     LaTeX source of the final PDF. Upload this folder to Overleaf,
                                main file Main.tex, compiler pdfLaTeX
figures/png/                    every figure as a 300 dpi image (for Word or Google Docs)
figures/pdf/                    every figure as vector PDF
figures/all_figures.pdf         all figures with captions in one file
figures/source/                 LaTeX source of each figure (python build.py rebuilds them)
notes/                          captions, what is left before submission, open points in the text

The final report PDF is sent separately. Some figures contain Jaipur imagery whose licence is
unresolved, so please do not share this publicly.
"""


def main():
    text = subprocess.run(["pdftotext", "-layout", "-enc", "UTF-8", str(HERE / "lnmiit" / "Main.pdf"), "-"],
                          capture_output=True, check=True).stdout
    items = {"text/original_google_doc.docx": DOCX}
    latex = HERE / "lnmiit"
    for p in latex.rglob("*"):
        if p.is_file() and p.suffix not in JUNK and p.name != "Main.pdf" and "converted-to" not in p.name:
            items["text/latex/" + p.relative_to(latex).as_posix()] = p
    for p in sorted((HERE / "out").glob("fig_*")):
        items["figures/%s/%s" % (p.suffix[1:], p.name)] = p
    items["figures/all_figures.pdf"] = HERE / "out" / "all_figures.pdf"
    for p in sorted(HERE.glob("fig_*.tex")) + [HERE / n for n in ("btpstyle.tex", "build.py", "qual_prep.py",
                                                                  "make_preview.py", "manifest.json")]:
        items["figures/source/" + p.name] = p
    for p in sorted((HERE / "qual_img").glob("*.jpg")):
        items["figures/source/qual_img/" + p.name] = p
    for n in ("CAPTIONS.txt", "LNMIIT_CHECKLIST.md", "REPORT_ISSUES.md", "AUDIT_5DEC.md"):
        items["notes/" + n] = HERE / n
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.writestr(ROOT + "/README.txt", README)
        z.writestr(ROOT + "/text/final_report_text.txt", text)
        for name, path in items.items():
            z.write(path, ROOT + "/" + name)
    with zipfile.ZipFile(OUT) as z:
        assert z.testzip() is None
        n = z.namelist()
    pngs = sum("/figures/png/" in x for x in n)
    pdfs = sum("/figures/pdf/" in x for x in n)
    print("%s: %d files, %.1f MB, %d png, %d pdf figures" % (OUT, len(n), OUT.stat().st_size / 1e6, pngs, pdfs))


if __name__ == "__main__":
    main()
