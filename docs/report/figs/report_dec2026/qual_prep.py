"""Overlay the hand label and the student prediction on four Jaipur crops, for fig_qualitative.tex.

Crops and masks come from ../qual_st (exported on the DGX by qual_student_dgx.py: ResNet-34 student, seed 0,
8-way TTA, threshold 0.55; per density bin, the test-half crop whose IoU is closest to the bin median among the
66 reviewed test crops that have saved student probabilities).
"""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "qual_st"
OUT = HERE / "qual_img"
OUT.mkdir(exist_ok=True)
HAND, PRED = (255, 212, 0), (37, 125, 224)


def overlay(img, mask, colour):
    a = np.asarray(img, dtype=np.float32).copy()
    a[mask] = 0.62 * a[mask] + 0.38 * np.array(colour, dtype=np.float32)
    m = Image.fromarray((mask * 255).astype(np.uint8))
    edge = (np.asarray(m) > 127) & ~(np.asarray(m.filter(ImageFilter.MinFilter(5))) > 127)
    a[edge] = colour
    return Image.fromarray(a.round().astype(np.uint8))


rows = []
for i, p in enumerate(json.loads((SRC / "picks.json").read_text())):
    n = p["name"]
    img = Image.open(SRC / "img" / f"{n}.png").convert("RGB")
    gt = np.asarray(Image.open(SRC / "gt" / f"{n}.png").convert("L")) > 127
    st = np.asarray(Image.open(SRC / "st" / f"{n}.png").convert("L")) > 127
    iou = (gt & st).sum() / (gt | st).sum()
    assert abs(iou - p["st"]) < 0.001, (n, iou, p["st"])
    img.save(OUT / f"r{i}_img.jpg", quality=90)
    overlay(img, gt, HAND).save(OUT / f"r{i}_gt.jpg", quality=90)
    overlay(img, st, PRED).save(OUT / f"r{i}_st.jpg", quality=90)
    rows.append((p["tag"], round(float(iou), 2)))
print(rows)
