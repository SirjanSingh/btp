r"""Put the converted report into the LNMIIT Dissertation template used last semester.

Reads  full_report/report.tex (made by full_report/convert.py) and the class files in G:\amzn\btp_report.
Writes lnmiit/ : a self-contained project (can be zipped and uploaded to Overleaf).

Chapters/ and Figures/ are regenerated on every run. AuxPages/ (title, certificate, abstract,
acknowledgements) are written only if missing, so hand edits there survive a re-run.

Build:  cd lnmiit  &&  latexmk -pdf Main.tex
"""
import re, shutil
from pathlib import Path

import final_fixes

HERE = Path(__file__).resolve().parent
TEMPLATE = Path(r"G:\amzn\btp_report")
OUT = HERE / "lnmiit"

TITLE = "An End-to-End Pipeline for Solar Energy Generation Estimation from Satellite Imagery"
DEPT = "Computer Science and Engineering"
# order as on the December report
AUTHORS = [("Khushi Singhal", "23ucc560"), ("Sirjan Singh", "23ucs715"), ("Priyal Maheshwari", "23ucs681")]
# names as on the Round 2 deck of 25 November 2026
SUPERVISOR, CO_SUPERVISOR = "Dr.\\ Preety Singh", "Dr.\\ Aloke Datta"

MAIN = r"""\documentclass[a4paper, 11pt, oneside]{Dissertation}
\usepackage{times}
\usepackage{epsfig}
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{latexsym}
\usepackage{graphicx}
\usepackage{multirow}
\usepackage[english]{babel}
\usepackage{longtable}
\usepackage[numbers]{natbib}
\usepackage{booktabs,tabularx,array}
\usepackage{float}
\usepackage[section]{placeins}
\usepackage{url}
\graphicspath{{Figures/}{./}}
\renewcommand{\baselinestretch}{1.2}
\onecolumn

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
\newcommand{\missingfigure}[1]{\fbox{MISSING FIGURE #1}}

% Red tag on the drafted front pages. Change \draftfalse to \drafttrue to show it.
\newif\ifdraft
\draftfalse
\newcommand{\draftmark}[1]{\ifdraft\par{\color{red}\bfseries [DRAFT: #1]}\par\fi}

\begin{document}
\hypersetup{urlcolor=black,
  pdftitle={@TITLE@},
  pdfauthor={Khushi Singhal, Sirjan Singh, Priyal Maheshwari},
  pdfsubject={B.Tech Project Report, The LNM Institute of Information Technology},
  pdfkeywords={semantic segmentation, domain adaptation, rooftop solar potential, remote sensing}}
\sloppy
\pagenumbering{roman}

\input{AuxPages/title1.tex}
\input{AuxPages/Copyright.tex}
\input{AuxPages/certificate.tex}

\chapter*{Acknowledgments}
\input{AuxPages/acknowledgements.tex}

\chapter*{Abstract}
\input{AuxPages/abstract.tex}

\pagestyle{fancy}
\tableofcontents
\listoffigures
\listoftables
\newpage

\mainmatter
@CHAPTERS@
\newpage
\addtotoc{Bibliography}
\lhead{\emph{Bibliography}}
{\small
\input{Chapters/bibliography.tex}
}
\end{document}
"""

TITLEPAGE = r"""\thispagestyle{empty}
\begin{center}
{\Large \bf @TITLE@}

\vspace*{1.2cm}
{\large Project report submitted in partial fulfillment\\}
{\large of the requirements for the degree of\\}

\vspace*{0.6cm}
{\it {\large Bachelor of Technology}\\
{\large in\\}
{\large @DEPT@\\}}

\vspace*{0.6cm}
{\large by}

\vspace*{0.4cm}
@AUTHORLINES@

\vspace*{0.6cm}
{\large Under the Guidance of\\}
{\large @SUP@\\}
{\large Co-supervisor: @COSUP@\\}

\vspace*{0.8cm}
{\psfig{figure=Figures/LNMIIT.png,width=40mm}\\}

\vspace*{1.0cm}
{\large Department of @DEPT@\\}
{\large The LNM Institute of Information Technology, Jaipur\\}

\vspace*{0.6cm}
{\large December 2026\\}
\end{center}
\clearpage
"""

COPYRIGHT = r"""\thispagestyle{empty}
\begin{center}
\vspace*{\fill}\textcopyright\ \textbf{The LNM INSTITUTE OF INFORMATION TECHNOLOGY Jaipur-2026.}\\
\textbf{All rights reserved.}
\end{center}
\clearpage
"""

CERTIFICATE = r"""\newpage
\thispagestyle{empty}
\vspace*{1.0cm}
\begin{center}
{\Large The LNM Institute of Information Technology\\}
{\Large Jaipur, India\\}
\vspace*{2cm}
{\Large \bf CERTIFICATE\\}
\vspace*{1cm}
\end{center}
This is to certify that the project entitled ``@TITLE@'', submitted by @AUTHORSENTENCE@ in partial fulfillment of the requirement of the degree of Bachelor of Technology (B.\,Tech.), is a bonafide record of the work carried out by them at the Department of @DEPT@, The LNM Institute of Information Technology, Jaipur, (Rajasthan) India, during the academic session 2026--2027 under our supervision and guidance, and the same has not been submitted elsewhere for the award of any other degree. In our opinion, this report is of the standard required for the award of the degree of Bachelor of Technology (B.\,Tech.).

\vspace*{3cm}
\begin{tabular}{p{1.2in}p{3.4in}}
\rule{1in}{0.4pt} & \hfill\rule{2.5in}{0.4pt}\\
Date & \hfill Supervisor: @SUP@\\[2cm]
\rule{1in}{0.4pt} & \hfill\rule{2.5in}{0.4pt}\\
Date & \hfill Co-supervisor: @COSUP@\\
\end{tabular}
\clearpage
"""

ACK = r"""\draftmark{written for you, change it to what you want to say}

We are grateful to our supervisor, @SUP@, and our co-supervisor, @COSUP@, for their guidance and feedback during this project.

We thank The LNM Institute of Information Technology for access to the DGX node on which the models in this report were trained and tested. We also thank the authors of the AIRS, BDAPPV and WHU Building datasets, of Google Open Buildings, and of CrossEarth for releasing their data and weights.

Finally, we thank our families and friends for their support.

\vspace*{1cm}
@SIGNATURES@
"""

# every number below is taken from Sections 4.12 and 5.1 of the report
ABSTRACT = r"""\draftmark{summarised from Sections 4.12 and 5.1, check before submission}

This report describes a pipeline that estimates how much electricity the rooftops of a city could produce with solar panels, using satellite imagery, applied to Jaipur. The imagery covers about 175~km\textsuperscript{2} in 16 tiles at 26.6~cm per pixel. The task needs a map of every roof, a map of the panels that are already installed, and a way of turning area into energy. Our starting point was a U-Net with a ResNet-34 encoder that reached 0.9016 IoU on a 210-tile test subset of the AIRS dataset from Christchurch. On roofs drawn by hand on Jaipur imagery the same model scored only 0.155, and nine self-training variants and DUDA starting from it stayed at or below 0.328.

We instead use CrossEarth, a remote sensing foundation model built on a frozen DINOv2 backbone, as a teacher. With no adaptation it scores 0.689 on our test crops. It labels 8,920 unlabelled Jaipur crops, and the ResNet-34 U-Net is trained to reproduce its soft roof probabilities. No Jaipur label is used for training. A set of 166 hand-labelled crops is split by tile into 85 crops that choose the decision threshold and 81 crops that are used only for scoring. Over three seeds the student reaches $0.708 \pm 0.005$ IoU. This is slightly above its own teacher and within noise of a model trained on shifted Google Open Buildings footprints, which needs a footprint product and an offset measured on hand labels. An error breakdown of that footprint model, which has a similar score, shows that about 93\% of the wrong pixels lie on roof edges and partly covered roofs.

Existing panels are found with a separately retrained segmentation model and subtracted from the roof potential. At a usable roof share of 0.50 and 10~m\textsuperscript{2} of roof per kWp, the 168~km\textsuperscript{2} processed have a technical rooftop potential of 2.14 to 2.39~GWp, or 3.32 to 3.69~TWh per year, and at least 59 to 93~MWp of solar is already installed. These figures describe technical potential and are not a forecast of what will be installed. The usable roof share is assumed and is the largest unknown. The work covers a single city, and the licence of the imagery is unresolved.

\noindent\textbf{Index Terms:} semantic segmentation, domain adaptation, foundation models, knowledge distillation, rooftop solar potential, remote sensing.
"""


def fill(text):
    lines = "\n".join(r"{\large %s \quad -- \quad Roll No.\ %s\\}" % a for a in AUTHORS)
    n = ["%s (%s)" % a for a in AUTHORS]
    values = {
        "@TITLE@": TITLE, "@DEPT@": DEPT, "@SUP@": SUPERVISOR, "@COSUP@": CO_SUPERVISOR,
        "@AUTHORLINES@": lines, "@AUTHORSENTENCE@": ", ".join(n[:-1]) + " and " + n[-1],
        "@SIGNATURES@": "\n".join(r"\noindent\textit{%s}\\" % a[0] for a in AUTHORS),
    }
    for k, v in values.items():
        text = text.replace(k, v)
    return text


def main():
    src = final_fixes.apply((HERE / "full_report" / "report.tex").read_text(encoding="utf-8"))
    start = src.index(r"\chapter{Introduction}")
    cut = src.index(r"\clearpage\phantomsection\addcontentsline{toc}{chapter}{\bibname}")
    bib = src[src.index(r"\begin{thebibliography}"):src.index(r"\end{thebibliography}") + len(r"\end{thebibliography}")]
    parts = [p for p in re.split(r"(?=^\\chapter\{)", src[start:cut], flags=re.M) if p.strip()]
    assert len(parts) == 5, len(parts)

    for sub in ("AuxPages", "Chapters", "Figures"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    for f in ("Dissertation.cls", "lstpatch.sty", "subfig.sty", "subfigure-2.1.sty"):
        shutil.copy(TEMPLATE / f, OUT / f)
    shutil.copy(TEMPLATE / "Figures" / "LNMIIT.png", OUT / "Figures" / "LNMIIT.png")

    calls = []
    for i, part in enumerate(parts, 1):
        head, body = part.split("\n", 1)
        for name in re.findall(r"\.\./out/(fig_\w+)\.pdf", body):
            shutil.copy(HERE / "out" / f"{name}.pdf", OUT / "Figures" / f"{name}.pdf")
        body = body.replace("../out/", "Figures/")
        (OUT / "Chapters" / f"Chapter{i}.tex").write_text(body.strip() + "\n", encoding="utf-8")
        calls.append("%s\n\\lhead{\\emph{chapter: %02d}}\n\\input{Chapters/Chapter%d.tex}\n" % (head.strip(), i, i))
    (OUT / "Chapters" / "bibliography.tex").write_text(bib + "\n", encoding="utf-8")
    (OUT / "Main.tex").write_text(MAIN.replace("@CHAPTERS@", "\n".join(calls)).replace("@TITLE@", TITLE), encoding="utf-8")

    pages = {"title1": TITLEPAGE, "Copyright": COPYRIGHT, "certificate": CERTIFICATE,
             "acknowledgements": ACK, "abstract": ABSTRACT}
    for name, text in pages.items():
        p = OUT / "AuxPages" / f"{name}.tex"
        if not p.exists():
            p.write_text(fill(text), encoding="utf-8")
    print("wrote", OUT, "with", len(list((OUT / "Figures").glob("fig_*.pdf"))), "figures")


if __name__ == "__main__":
    main()
