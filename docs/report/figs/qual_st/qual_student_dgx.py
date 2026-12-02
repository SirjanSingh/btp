"""Pick slide-19 crops by the STUDENT's IoU (seed 0, 8-way TTA, thr 0.55 = its calib choice on the 166 set) and export
masks. Rule: per density bin, test-half crops marked keep in Sirjan's review; the one whose student IoU is closest to the
bin median. Also exports CrossEarth zero-shot (+TTA, thr 0.50) masks and the teacher soft map for the slide-12 figure.
Run from ~/btp on the DGX. Writes ~/qual_student/{img,gt,zs,st,soft}/<name>.png and picks.json."""
import csv, json, os
import numpy as np
from PIL import Image

OUT = os.path.expanduser("~/qual_student")
idx = list(csv.DictReader(open("data/hand_r12b2/index.csv")))
names = [r["name"][:-4] for r in idx]
rev = json.load(open("data/hand_r12b2/handreview_sirjan_2026-11-24.json"))["decisions"]
st = np.load("diagnostics/hand_labels/student_a2s_soft_last_tta8_probs.npz")["p"].astype(np.float32)
zs = np.load("data/cache_ce/crossearth_whu_a2s_c0_probs.npz")["crossearth_whu_a2s_c0+tta"].astype(np.float32)
assert st.shape[0] == zs.shape[0] == len(idx) == 152

gts = [np.asarray(Image.open(r["mask"]).convert("L")) > 127 for r in idx]
iou = lambda g, m: (g & m).sum() / max((g | m).sum(), 1)

# sanity: pooled test IoU of the student on the test-half keep crops (should be close to 0.714 on the 81 of 166)
test = [i for i, r in enumerate(idx) if r["half"] == "test" and rev.get(names[i], {}).get("v") == "keep"]
I = sum((gts[i] & (st[i] >= 0.55)).sum() for i in test); U = sum((gts[i] | (st[i] >= 0.55)).sum() for i in test)
Iz = sum((gts[i] & (zs[i] >= 0.50)).sum() for i in test); Uz = sum((gts[i] | (zs[i] >= 0.50)).sum() for i in test)
print("test keep crops in old 152:", len(test), "student pooled", round(I / U, 4), "zero-shot pooled", round(Iz / Uz, 4))

picks = []
for b, tag in [("very_dense", "Very dense"), ("dense", "Dense"), ("moderate", "Moderate"), ("sparse", "Sparse")]:
    cand = [i for i in test if idx[i]["bin"] == b]
    s = {i: iou(gts[i], st[i] >= 0.55) for i in cand}
    med = float(np.median(list(s.values())))
    i = min(cand, key=lambda j: abs(s[j] - med))
    picks.append(dict(tag=tag, name=names[i], n=len(cand), median=round(med, 3),
                      st=round(float(s[i]), 3), zs=round(float(iou(gts[i], zs[i] >= 0.5)), 3)))
    print(picks[-1])
    for sub in ("img", "gt", "zs", "st", "soft"):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)
    Image.open(idx[i]["img"]).convert("RGB").save(f"{OUT}/img/{names[i]}.png")
    Image.fromarray((gts[i] * 255).astype(np.uint8)).save(f"{OUT}/gt/{names[i]}.png")
    Image.fromarray(((zs[i] >= 0.5) * 255).astype(np.uint8)).save(f"{OUT}/zs/{names[i]}.png")
    Image.fromarray(((st[i] >= 0.55) * 255).astype(np.uint8)).save(f"{OUT}/st/{names[i]}.png")
    Image.fromarray(np.clip(zs[i] * 255, 0, 255).astype(np.uint8)).save(f"{OUT}/soft/{names[i]}.png")
json.dump(picks, open(f"{OUT}/picks.json", "w"), indent=1)
