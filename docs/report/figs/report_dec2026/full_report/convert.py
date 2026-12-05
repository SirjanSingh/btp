"""Convert the B.Tech report .docx into report.tex.

Usage (from anywhere):  python -I convert.py [path/to/report.docx]
Then, inside full_report/:  latexmk -pdf -interaction=nonstopmode report.tex < /dev/null

The docx is only read. Wording is copied as is; the script adds LaTeX markup,
escapes special characters, sets equations 3.1-3.8 as math and drops in the
figures listed in ../manifest.json. Any change in the docx that breaks an
assumption below stops the script with an assertion instead of passing silently.
"""
import json
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCX = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    r"G:\amzn\BTP Report - Rooftop Solar Estimation for Jaipur (Dec 2026).docx")
MANIFEST = HERE.parent / "manifest.json"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


# ---------------------------------------------------------------- docx reading
def run_text(r):
    out = []
    for c in r:
        if c.tag == W + "t":
            out.append(c.text or "")
        elif c.tag in (W + "tab", W + "br"):
            out.append(" ")
    return "".join(out)


def is_bold(r):
    b = r.find(f"{W}rPr/{W}b")
    return b is not None and b.get(W + "val") not in ("0", "false")


def runs(p):
    """[(text, bold)] with neighbouring runs of equal weight merged."""
    out = []
    for r in p.iter(W + "r"):
        t, b = run_text(r), is_bold(r)
        if not t:
            continue
        if out and out[-1][1] == b:
            out[-1] = (out[-1][0] + t, b)
        else:
            out.append((t, b))
    return out


def plain(p):
    return "".join(t for t, _ in runs(p)).replace("\xa0", " ").strip()


def style(p):
    s = p.find(f"{W}pPr/{W}pStyle")
    return s.get(W + "val") if s is not None else ""


def num_id(p):
    n = p.find(f"{W}pPr/{W}numPr/{W}numId")
    return n.get(W + "val") if n is not None else None


# ---------------------------------------------------------------- escaping
CHARS = {
    "\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$", "&": r"\&",
    "#": r"\#", "%": r"\%", "_": r"\_\allowbreak{}", "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "\xa0": "~", "±": r"$\pm$", "×": r"$\times$", "·": r"$\cdot$",
    "−": r"$-$", "→": r"$\rightarrow$", "≥": r"$\geq$", "σ": r"$\sigma$",
    "Σ": r"$\Sigma$", "τ": r"$\tau$", "ρ": r"$\rho$", "η": r"$\eta$",
    "°": r"\textdegree{}", "²": r"\textsuperscript{2}",
}
SPECIAL_TOKENS = {
    "10⁻⁴": r"$10^{-4}$",
    "k_usable": r"$k_{\mathrm{usable}}$",
    "A_roof": r"$A_{\mathrm{roof}}$",
    "A_pv": r"$A_{\mathrm{pv}}$",
    "https://globalsolaratlas.info": r"\url{https://globalsolaratlas.info}",
    "/hand_labels": r"/\allowbreak{}hand\_\allowbreak{}labels",
}
TOKEN_RE = re.compile("(" + "|".join(map(re.escape, SPECIAL_TOKENS)) + ")")


def esc(s):
    """Single pass escape: special multi-character tokens first, then per char."""
    parts = TOKEN_RE.split(s)
    out = []
    for i, part in enumerate(parts):
        if i % 2:
            out.append(SPECIAL_TOKENS[part])
            continue
        for ch in part:
            if ch in CHARS:
                out.append(CHARS[ch])
            else:
                assert ord(ch) < 127, f"unmapped character {ch!r} U+{ord(ch):04X} in {s!r}"
                out.append(ch)
    text = "".join(out)
    # straight double quotes -> typographic pairs
    if '"' in text:
        assert text.count('"') % 2 == 0, f"unbalanced quotes: {s!r}"
        bits = text.split('"')
        text = bits[0]
        for i, bit in enumerate(bits[1:]):
            text += ("``" if i % 2 == 0 else "''") + bit
    return text


def rich(p):
    """Paragraph text with the docx bold runs kept."""
    rs = [(t.replace("\xa0", " "), b) for t, b in runs(p)]
    return "".join(r"\textbf{" + esc(t) + "}" if b else esc(t) for t, b in rs).strip()


# ---------------------------------------------------------------- equations
# Hand-set; keyed by the number typed at the end of the docx line. EQ_SOURCE
# pins the docx text each one was set from, so an edited equation is noticed.
EQUATIONS = {
    "3.1": r"L(Z, T) = 0.5 \cdot L_{\mathrm{BCE}}(Z, T) + 0.5 \cdot L_{\mathrm{Dice}}(Z, T)",
    "3.2": r"L_{\mathrm{BCE}} = -\,\frac{1}{HW} \cdot \sum \Bigl[\, T_{ij} \cdot \log \sigma(Z_{ij})"
           r" + (1 - T_{ij}) \cdot \log\bigl(1 - \sigma(Z_{ij})\bigr) \Bigr]",
    "3.3": r"L_{\mathrm{Dice}} = 1 - \frac{2 \cdot \sum \sigma(Z_{ij}) \cdot T_{ij} + 1}"
           r"{\sum \sigma(Z_{ij}) + \sum T_{ij} + 1}",
    "3.4": r"M_{ij} = 1 \ \text{if}\ \sigma(Z_{ij}) \geq \tau, \ \text{else}\ 0",
    "3.5": r"\mathrm{IoU} = \frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FP} + \mathrm{FN}}",
    "3.6": r"A_{\mathrm{roof}} = N \cdot g^{2}",
    "3.7": r"P = \frac{A_{\mathrm{roof}} \cdot k_{\mathrm{usable}}}{\rho}"
           r" - A_{\mathrm{pv}} \cdot \eta \cdot 1~\mathrm{kW/m^{2}}",
    "3.8": r"E = P \cdot \mathrm{PVOUT} \cdot d",
}
EQ_SOURCE = {
    "3.1": "L(Z, T) = 0.5 · L_BCE(Z, T) + 0.5 · L_Dice(Z, T)",
    "3.2": "L_BCE = − (1 / HW) · Σ [ T_ij · log σ(Z_ij) + (1 − T_ij) · log(1 − σ(Z_ij)) ]",
    "3.3": "L_Dice = 1 − ( 2 · Σ σ(Z_ij) · T_ij + 1 ) / ( Σ σ(Z_ij) + Σ T_ij + 1 )",
    "3.4": "M_ij = 1 if σ(Z_ij) ≥ τ, else 0",
    "3.5": "IoU = TP / (TP + FP + FN)",
    "3.6": "A_roof = N · g²",
    "3.7": "P = A_roof · k_usable / ρ − A_pv · η · 1 kW/m²",
    "3.8": "E = P · PVOUT · d",
}
EQ_RE = re.compile(r"^(.*?)\s*\((\d\.\d)\)$")

# ---------------------------------------------------------------- tables
L = r">{\raggedright\arraybackslash}"
C = r">{\centering\arraybackslash}"


def X(weight=1.0, align=L):
    return align.replace(r">{", r">{\hsize=%s\hsize\linewidth=\hsize" % weight, 1) + "X"


# number -> (font size, column spec). Weights of the X columns sum to their count.
TABLES = {
    "1.1": (r"\small", X(1.15) + X(0.95) + X(0.9)),
    "2.1": (r"\footnotesize", X(0.9) + X(1.1) + X(0.95) + X(0.95) + X(1.1)),
    "3.1": (r"\small", "l" + X(1)),
    "4.1": (r"\small", X(1) + C + "p{5.8cm}"),
    "4.2": (r"\small", X(1) + "cccc"),
    "4.3": (r"\small", X(1) + C + "p{1.7cm}" + C + "p{1.2cm}" + C + "p{3.5cm}" + C + "p{1.5cm}"),
    "4.4": (r"\small", X(0.85) + X(0.95, C) + X(1.0, C) + X(1.1, C) + X(1.1, C)),
    "4.5": (r"\small", X(1.1) + X(0.9) + C + "p{2.6cm}"),
    "4.6": (r"\small", X(1) + C + "p{1.4cm}" + C + "p{2.6cm}" + C + "p{2.6cm}"),
    "4.7": (r"\small", X(1) + "c"),
    "4.8": (r"\small", X(1, C) + X(1, C) + X(1, C)),
}


def table_tex(tbl, number, caption, short):
    rows = []
    for tr in tbl.findall(W + "tr"):
        cells = []
        for tc in tr.findall(W + "tc"):
            ps = tc.findall(W + "p")
            assert len(ps) == 1, "multi-paragraph cell"
            cell = rich(ps[0])
            if cell.startswith("["):
                cell = "{}" + cell
            cells.append(cell)
        rows.append(cells)
    size, spec = TABLES[number]
    out = [r"\begin{table}[H]", r"\centering", size,
           r"\renewcommand{\arraystretch}{1.2}",
           r"\begin{tabularx}{\linewidth}{@{}" + spec + r"@{}}", r"\toprule",
           " & ".join(rows[0]) + r" \\", r"\midrule"]
    for n, row in enumerate(rows[1:]):
        assert len(row) == len(rows[0])
        if n and number == "2.1":          # many wrapped cells: separate the rows
            out.append(r"\addlinespace[3pt]")
        out.append(" & ".join(row) + r" \\")
    out += [r"\bottomrule", r"\end{tabularx}",
            r"\caption[%s]{%s}" % (esc(short), esc(caption)),
            r"\label{tab:%s}" % number, r"\end{table}"]
    return "\n".join(out)


# ---------------------------------------------------------------- figures
# tallest a figure may be, as a fraction of the text height (default 0.82)
MAX_HEIGHT = {"fig_qualitative": 0.63}


def figure_tex(entry, caption):
    name = entry["file"]
    path = f"../out/{name}.pdf"
    env = "\n".join([
        r"\begin{figure}[htbp]", r"\centering",
        r"\IfFileExists{%s}{\fitfigure[%s]{%s}}{\missingfigure{%s}}" % (
            path, MAX_HEIGHT.get(name, 0.82), path, esc(name)),
        r"\caption{%s}" % esc(caption),
        r"\label{fig:%s}" % name, r"\end{figure}"])
    if entry.get("optional"):
        return "\\IfFileExists{%s}{%%\n%s%%\n}{}" % (path, env)
    return env


PREAMBLE = r"""% Generated by convert.py - do not edit by hand.
\documentclass[12pt,a4paper]{report}
\usepackage[T1]{fontenc}
\usepackage{newtxtext,newtxmath}
\usepackage{amsmath}
\usepackage[margin=1in]{geometry}
\usepackage{graphicx}
\usepackage{booktabs,tabularx,array}
\usepackage{float}
\usepackage[section]{placeins}
\usepackage[font=small,labelfont=bf]{caption}
% protrusion only: font expansion fails on one newtx text-symbol font
\usepackage[expansion=false]{microtype}
\usepackage{url}
\usepackage[hidelinks]{hyperref}
\hypersetup{pdftitle={@PDFTITLE@}, pdfauthor={@PDFAUTHOR@}}
\setcounter{secnumdepth}{2}
\setcounter{tocdepth}{1}
\setlength{\emergencystretch}{2em}
\linespread{1.15}
\setlength{\parindent}{0pt}
\setlength{\parskip}{0.6em plus 0.2em minus 0.1em}
\renewcommand{\topfraction}{0.9}
\renewcommand{\bottomfraction}{0.8}
\renewcommand{\textfraction}{0.07}
\renewcommand{\floatpagefraction}{0.75}
\raggedbottom
\widowpenalty=10000
\clubpenalty=10000
% natural size if the figure fits, otherwise shrink; #1 = max height / textheight
\newsavebox{\figbox}
\newcommand{\fitfigure}[2][0.82]{%
  \sbox{\figbox}{\includegraphics{#2}}%
  \ifdim\wd\figbox>\linewidth
    \includegraphics[width=\linewidth,height=#1\textheight,keepaspectratio]{#2}%
  \else
    \ifdim\ht\figbox>#1\textheight
      \includegraphics[height=#1\textheight]{#2}%
    \else
      \usebox{\figbox}%
    \fi
  \fi}
\newcommand{\missingfigure}[1]{%
  \fbox{\parbox[c][5cm][c]{0.9\linewidth}{\centering\bfseries MISSING FIGURE\\[0.5em]
  \normalfont\ttfamily #1.pdf}}}
"""


def main():
    root = ET.fromstring(zipfile.ZipFile(DOCX).read("word/document.xml"))
    body = [e for e in root.find(W + "body") if e.tag in (W + "p", W + "tbl")]
    manifest = {m["file"]: m for m in json.loads(MANIFEST.read_text(encoding="utf-8"))}

    heads = {plain(e): i for i, e in enumerate(body) if e.tag == W + "p" and style(e) == "Heading1"}
    i_contents, i_lof, i_lot = heads["Contents"], heads["List of Figures"], heads["List of Tables"]
    i_ch1, i_bib = heads["Chapter 1"], heads["Bibliography"]

    # ---- title page (literal docx lines)
    title_lines = [plain(e) for e in body[:i_contents] if plain(e)]
    assert len(title_lines) == 8, title_lines
    title, kind, a1, a2, a3, dept, inst, date = title_lines

    def short_list(a, b):
        out = {}
        for e in body[a + 1:b]:
            m = re.match(r"^(\d\.\d+)\s+(.*)$", plain(e))
            if m:
                out[m.group(1)] = m.group(2)
        return out

    lot_short = short_list(i_lot, i_ch1)
    lof_docx = short_list(i_lof, i_lot)
    assert len(lot_short) == 11 and len(lof_docx) == 2

    out = []
    pre = PREAMBLE.replace("@PDFTITLE@", esc(title)).replace(
        "@PDFAUTHOR@", ", ".join(esc(a.split(" - ")[0]) for a in (a1, a2, a3)))
    out.append(pre)
    out.append(r"\begin{document}")
    out.append("\n".join([
        r"\begin{titlepage}", r"\centering", r"\vspace*{3cm}",
        r"{\LARGE\bfseries " + esc(title) + r"\par}", r"\vspace{1.5cm}",
        r"{\Large " + esc(kind) + r"\par}", r"\vspace{2.5cm}",
        r"{\large " + esc(a1) + r"\par}", r"{\large " + esc(a2) + r"\par}",
        r"{\large " + esc(a3) + r"\par}", r"\vfill",
        r"{\large " + esc(dept) + r"\par}", r"{\large " + esc(inst) + r"\par}",
        r"\vspace{1cm}", r"{\large " + esc(date) + r"\par}",
        r"\end{titlepage}"]))
    out.append("\\pagenumbering{roman}\n\\begingroup\\setlength{\\parskip}{0pt}\n"
               "\\tableofcontents\n"
               "\\listoffigures\n"
               "\\listoftables\n"
               "\\endgroup\n\\clearpage\n\\pagenumbering{arabic}")

    used = []

    def add_figure(name, caption=None):
        e = manifest[name]
        out.append(figure_tex(e, caption or e["caption"]))
        used.append(name)

    # figures anchored after a table caption, or after a paragraph holding a phrase
    after_table = {"1.1": "fig_domain_gap", "4.1": "fig_adaptation_ob",
                   "4.2": "fig_hand_iou_models", "4.5": "fig_teacher_student",
                   "4.7": "fig_error_edges", "4.8": "fig_energy"}
    after_phrase = {
        "0.678, 0.697, 0.703, 0.691, 0.696 and 0.702": "fig_epochs",
        "Over the whole study area, intersecting the panel masks": "fig_solar",  # 2nd para of 4.9
        "In the error budget we drew up": "fig_error_budget",
    }
    placeholders = {"[Insert block diagram": ("3.1", "fig_pipeline"),
                    "[Insert qualitative figure": ("4.1", "fig_qualitative")}

    chapter = section = subsection = table_no = 0
    eq_seen, in_list = [], None
    pending_table = None
    skip = set()
    i = i_ch1
    while i < i_bib:
        el = body[i]
        if i in skip:
            i += 1
            continue
        if el.tag == W + "tbl":
            assert pending_table is None
            pending_table = el
            i += 1
            continue
        text, st, nid = plain(el), style(el), num_id(el)
        if in_list and nid != in_list:
            out.append(r"\end{enumerate}")
            in_list = None
        if not text:
            i += 1
            continue

        m = re.match(r"^TABLE (\d\.\d+):\s*(.*)$", text)
        if m:
            number, caption = m.groups()
            table_no += 1
            assert pending_table is not None and number == f"{chapter}.{table_no}", number
            out.append(table_tex(pending_table, number, caption, lot_short[number]))
            pending_table = None
            if number in after_table:
                add_figure(after_table[number])
            i += 1
            continue
        assert pending_table is None, "table without caption before: " + text

        key = next((k for k in placeholders if text.startswith(k)), None)
        if key:
            figno, name = placeholders[key]
            cm = re.match(r"^FIGURE (\d\.\d+):\s*(.*)$", plain(body[i + 1]))
            assert cm and cm.group(1) == figno
            assert cm.group(2) == manifest[name]["caption"], "manifest caption differs from docx"
            add_figure(name, cm.group(2))
            skip.add(i + 1)
            i += 1
            continue

        if st == "Heading1":
            cm = re.match(r"^Chapter (\d)$", text)
            assert cm, text
            chapter += 1
            assert int(cm.group(1)) == chapter
            section = table_no = 0
            out.append(r"\chapter{%s}" % esc(plain(body[i + 1])))
            skip.add(i + 1)
        elif st in ("Heading2", "Heading3"):
            hm = re.match(r"^([\d.]+)\s+(.*)$", text)
            if st == "Heading2":
                section += 1
                subsection = 0
                assert hm.group(1) == f"{chapter}.{section}", text
                out.append(r"\section{%s}" % esc(hm.group(2)))
            else:
                subsection += 1
                assert hm.group(1) == f"{chapter}.{section}.{subsection}", text
                out.append(r"\subsection{%s}" % esc(hm.group(2)))
        elif EQ_RE.match(text):
            body_eq, number = EQ_RE.match(text).groups()
            assert body_eq == EQ_SOURCE[number], f"equation {number} changed: {body_eq!r}"
            assert number == f"{chapter}.{len(eq_seen) + 1}", number
            eq_seen.append(number)
            out.append("\\begin{equation}\n" + EQUATIONS[number] +
                       "\n\\label{eq:%s}\n\\end{equation}" % number)
        elif nid:
            if not in_list:
                out.append(r"\begin{enumerate}")
                in_list = nid
            item = rich(el)
            if item.startswith("["):
                item = "{}" + item
            out.append(r"\item " + item)
        else:
            assert not text.startswith(("FIGURE ", "[Insert")), text
            out.append(rich(el))
            for phrase, name in after_phrase.items():
                if phrase in text:
                    add_figure(name)
        i += 1
    if in_list:
        out.append(r"\end{enumerate}")

    assert len(eq_seen) == 8, eq_seen
    assert sorted(used) == sorted(manifest), f"figures not placed exactly once: {used}"

    # ---- bibliography, same [n] numbering
    refs = [plain(e) for e in body[i_bib + 1:] if e.tag == W + "p" and plain(e)]
    out.append("\\clearpage\\phantomsection\\addcontentsline{toc}{chapter}{\\bibname}")
    out.append(r"\begin{thebibliography}{%d}" % len(refs))
    for n, ref in enumerate(refs, 1):
        rm = re.match(r"^\[(\d+)\]\s+(.*)$", ref)
        assert rm and int(rm.group(1)) == n, ref
        out.append(r"\bibitem{ref%d} %s" % (n, esc(rm.group(2))))
    out.append(r"\end{thebibliography}")
    out.append(r"\end{document}")

    (HERE / "report.tex").write_text("\n\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print(f"report.tex written: {chapter} chapters, 11 tables, {len(eq_seen)} equations, "
          f"{len(used)} figure slots, {len(refs)} references")


if __name__ == "__main__":
    main()
