"""sheets.py - numbered review sheets, 5 crops each: [image | Codex outlines (cyan) | model panels (yellow)]."""
import csv, json, os
import numpy as np
from PIL import Image, ImageDraw
H = os.path.dirname(os.path.abspath(__file__)); S = 400; GSD2 = 0.266 ** 2
rows = list(csv.DictReader(open(os.path.join(H, "selection.csv"))))
sc = {r["name"]: r for r in json.load(open(os.path.join(H, "scores.json")))["per_crop"]}
os.makedirs(os.path.join(H, "sheets"), exist_ok=True)
for s in range(0, len(rows), 5):
    sheet = Image.new("RGB", (3 * S + 40, 5 * (S + 26)), (25, 25, 25)); d = ImageDraw.Draw(sheet)
    for j, r in enumerate(rows[s:s + 5]):
        n = r["name"]; im = Image.open(os.path.join(H, "img", n)).convert("RGB")
        a = im.copy(); da = ImageDraw.Draw(a)
        for pa in json.load(open(os.path.join(H, "codex", n[:-4] + ".json")))["panels"]:
            pts = [tuple(q[:2]) for q in pa["polygon"]]
            if len(pts) >= 3: da.polygon(pts, outline=(0, 255, 255) if pa["confidence"] != "low" else (255, 0, 255), width=3)
        pr = np.asarray(Image.open(os.path.join(H, "pred", n)).convert("L")) > 127
        b = np.asarray(im).copy(); b[pr] = (0.3 * b[pr] + 0.7 * np.array([255, 215, 0])).astype(np.uint8)
        y = j * (S + 26)
        for i, x in enumerate((im, a, Image.fromarray(b))): sheet.paste(x.resize((S, S)), (10 + i * (S + 10), y + 22))
        q = sc[n]
        d.text((10, y + 5), f"#{s + j + 1}  {n}  ({r['group']})   Codex {q['gt']*GSD2:.0f} m2, {q['polys']} arrays  |  model {q['pred']*GSD2:.0f} m2", fill=(255, 255, 255))
    sheet.save(os.path.join(H, "sheets", f"sheet_{s // 5 + 1}_crops_{s + 1}-{s + 5}.jpg"), quality=85)
print(sorted(os.listdir(os.path.join(H, "sheets"))))
