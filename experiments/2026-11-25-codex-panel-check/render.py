"""render.py - per crop: [image | Codex outlines (cyan) | model panels (yellow) | overlap] + pixel scores. Usage: python render.py [name ...]"""
import json, os, sys, csv
import numpy as np
from PIL import Image, ImageDraw
H = os.path.dirname(os.path.abspath(__file__))
GSD2 = 0.266 ** 2
def gt_mask(name):
    p = os.path.join(H, "codex", name[:-4] + ".json")
    m = Image.new("L", (512, 512), 0); polys = []
    if os.path.exists(p):
        for pa in json.load(open(p))["panels"]:
            pts = [tuple(map(float, q[:2])) for q in pa["polygon"] if len(q) >= 2]
            if len(pts) >= 3:
                ImageDraw.Draw(m).polygon(pts, fill=255); polys.append((pts, pa["confidence"]))
    return np.asarray(m) > 127, polys, os.path.exists(p)
def one(name):
    im = Image.open(os.path.join(H, "img", name)).convert("RGB")
    pr = np.asarray(Image.open(os.path.join(H, "pred", name)).convert("L")) > 127
    gt, polys, ok = gt_mask(name)
    a = im.copy(); d = ImageDraw.Draw(a)
    for pts, c in polys: d.polygon(pts, outline=(0, 255, 255) if c != "low" else (255, 0, 255), width=2)
    b = np.asarray(im).copy(); b[pr] = (0.35 * b[pr] + 0.65 * np.array([255, 215, 0])).astype(np.uint8)
    c = np.asarray(im).copy() // 2
    c[gt & pr] = (0, 220, 0); c[pr & ~gt] = (255, 60, 60); c[gt & ~pr] = (60, 120, 255)
    out = Image.new("RGB", (2048 + 30, 540), (20, 20, 20))
    for i, x in enumerate((im, a, Image.fromarray(b), Image.fromarray(c))): out.paste(x, (i * 522, 28))
    tp, fp, fn = int((gt & pr).sum()), int((pr & ~gt).sum()), int((gt & ~pr).sum())
    t = (f"{name}   Codex {gt.sum()*GSD2:.0f} m2   model {pr.sum()*GSD2:.0f} m2   overlap {tp*GSD2:.0f} m2   "
         f"[image | Codex outline (cyan, magenta=low) | model (yellow) | green=both red=model only blue=Codex only]")
    ImageDraw.Draw(out).text((6, 8), t, fill=(255, 255, 255))
    os.makedirs(os.path.join(H, "review"), exist_ok=True)
    out.save(os.path.join(H, "review", name[:-4] + ".jpg"), quality=88)
    return dict(name=name, codex_done=ok, gt_px=int(gt.sum()), pred_px=int(pr.sum()), tp=tp, fp=fp, fn=fn)
if __name__ == "__main__":
    names = sys.argv[1:] or [r["name"] for r in csv.DictReader(open(os.path.join(H, "selection.csv")))]
    for n in names: print(one(n))
