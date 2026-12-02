"""score.py - model panels vs Codex outlines (Codex = reference, pending Sirjan's visual confirmation).
Pixel level: pooled precision / recall / IoU. Array level: a Codex polygon is 'found' if any model pixel falls in it;
a model blob (8-connected, >= 4 px) is 'confirmed' if it touches any Codex polygon.
Area factor = Codex area / model area: how much the citywide model area would scale if Codex were right everywhere.
--exclude NAME[,NAME] drops crops Sirjan rejects; --low drops low-confidence Codex polygons."""
import argparse, csv, json, os
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
H = os.path.dirname(os.path.abspath(__file__)); GSD2 = 0.266 ** 2
ap = argparse.ArgumentParser(); ap.add_argument("--exclude", default=""); ap.add_argument("--low", action="store_true")
a = ap.parse_args(); ex = set(x for x in a.exclude.split(",") if x)
rows = [r for r in csv.DictReader(open(os.path.join(H, "selection.csv"))) if r["name"] not in ex]
agg = {}; per = []
for r in rows:
    n = r["name"]; p = os.path.join(H, "codex", n[:-4] + ".json")
    if not os.path.exists(p): continue
    pr = np.asarray(Image.open(os.path.join(H, "pred", n)).convert("L")) > 127
    gt = np.zeros((512, 512), bool); npoly = found = 0
    for pa in json.load(open(p))["panels"]:
        if a.low and pa["confidence"] == "low": continue
        pts = [tuple(map(float, q[:2])) for q in pa["polygon"] if len(q) >= 2]
        if len(pts) < 3: continue
        m = Image.new("L", (512, 512), 0); ImageDraw.Draw(m).polygon(pts, fill=255); m = np.asarray(m) > 127
        gt |= m; npoly += 1; found += bool((m & pr).any())
    lab, k = ndimage.label(pr, np.ones((3, 3)))
    blobs = [lab == i for i in range(1, k + 1) if (lab == i).sum() >= 4]
    conf = sum(bool((b & gt).any()) for b in blobs)
    d = dict(tp=int((gt & pr).sum()), fp=int((pr & ~gt).sum()), fn=int((gt & ~pr).sum()), gt=int(gt.sum()), pred=int(pr.sum()),
             polys=npoly, polys_found=found, blobs=len(blobs), blobs_confirmed=conf)
    per.append(dict(name=n, group=r["group"], **d))
    for g in (r["group"], "all"):
        s = agg.setdefault(g, dict.fromkeys(d, 0)); s["crops"] = s.get("crops", 0) + 1
        for kk, v in d.items(): s[kk] += v
out = {}
for g, s in agg.items():
    out[g] = dict(crops=s["crops"], codex_m2=s["gt"] * GSD2, model_m2=s["pred"] * GSD2,
                  pixel_precision=s["tp"] / max(s["pred"], 1), pixel_recall=s["tp"] / max(s["gt"], 1),
                  pixel_iou=s["tp"] / max(s["tp"] + s["fp"] + s["fn"], 1),
                  arrays_codex=s["polys"], arrays_found_by_model=s["polys_found"],
                  model_blobs=s["blobs"], model_blobs_confirmed=s["blobs_confirmed"],
                  area_factor_codex_over_model=s["gt"] / max(s["pred"], 1))
json.dump(dict(excluded=sorted(ex), drop_low=a.low, groups=out, per_crop=per), open(os.path.join(H, "scores.json"), "w"), indent=1)
for g, s in out.items(): print(g, {k: round(v, 3) if isinstance(v, float) else v for k, v in s.items()})
