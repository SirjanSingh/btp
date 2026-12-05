"""Compile figure .tex files to out/<name>.pdf and out/<name>.png (300 dpi).

Usage:  python build.py              # every fig_*.tex in this folder
        python build.py fig_x fig_y  # only these (safe to run in parallel on different names)
"""
import subprocess, sys, shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
AUX = HERE / "_build"


def build(name):
    aux = AUX / name
    aux.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    r = subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"-output-directory=_build/{name}", f"{name}.tex"],
        cwd=HERE, stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace", timeout=600)
    pdf = aux / f"{name}.pdf"
    if r.returncode != 0 or not pdf.exists():
        print(f"FAIL {name}\n{r.stdout[-2500:]}")
        return False
    shutil.copy(pdf, OUT / pdf.name)
    subprocess.run(["pdftocairo", "-png", "-r", "300", "-singlefile", str(OUT / pdf.name), str(OUT / name)],
                   check=True, capture_output=True, timeout=300)
    over = [l for l in r.stdout.splitlines() if l.startswith("Overfull")]
    print(f"OK   {name}" + (f"  ({len(over)} overfull boxes)" if over else ""))
    return True


if __name__ == "__main__":
    names = [Path(a).stem for a in sys.argv[1:]] or sorted(p.stem for p in HERE.glob("fig_*.tex"))
    ok = [build(n) for n in names]
    sys.exit(0 if all(ok) else 1)
