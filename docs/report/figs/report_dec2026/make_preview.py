"""Write all_figures.tex from manifest.json (one figure per block with its caption) and compile it to out/all_figures.pdf."""
import json, sys
from pathlib import Path
from build import build

HERE = Path(__file__).resolve().parent
ESC = {"%": r"\%", "&": r"\&", "_": r"\_", "#": r"\#"}


def esc(s):
    return "".join(ESC.get(c, c) for c in s)


items = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
body, missing = [], []
for it in items:
    if not (HERE / "out" / f"{it['file']}.pdf").exists():
        if not it.get("optional"):
            missing.append(it["file"])
        continue
    body.append(
        "\\begin{figure}[H]\\centering\n"
        f"\\includegraphics[width=\\linewidth,height=0.86\\textheight,keepaspectratio]{{out/{it['file']}.pdf}}\n"
        f"\\caption{{{esc(it['caption'])}}}\n"
        f"\\par\\footnotesize File: \\texttt{{{esc(it['file'])}}}. Insert in Section {it['section']}: {esc(it['after'])}.\n"
        "\\end{figure}\n")
tex = ("\\documentclass[11pt,a4paper]{article}\n\\usepackage[T1]{fontenc}\n\\usepackage{newtxtext,newtxmath,graphicx,float}\n"
       "\\usepackage[margin=2.2cm]{geometry}\n\\begin{document}\n" + "\n".join(body) + "\\end{document}\n")
(HERE / "all_figures.tex").write_text(tex, encoding="utf-8")
if missing:
    print("MISSING:", missing)
sys.exit(0 if build("all_figures") else 1)
