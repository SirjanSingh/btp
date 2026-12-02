"""overlay.py <qname> - draw pass-1 polygons on the quarter (for the fix pass) and print them as text."""
import json, os, sys
from PIL import Image, ImageDraw
H = os.path.dirname(os.path.abspath(__file__)); n = sys.argv[1]
d = json.load(open(os.path.join(H, "raw", n + ".json"))); im = Image.open(os.path.join(H, "q", n + ".png")).convert("RGB"); dr = ImageDraw.Draw(im)
for p in d["panels"]:
    pts = [tuple(q[:2]) for q in p["polygon"]]
    if len(pts) >= 3: dr.polygon(pts, outline=(0, 255, 255) if p["confidence"] != "low" else (255, 0, 255), width=3)
im.save(os.path.join(H, "overlay", n + ".png"))
print(json.dumps([{"polygon": [[round(a) for a in q[:2]] for q in p["polygon"]], "confidence": p["confidence"]} for p in d["panels"]]) if d["panels"] else "[] (none)")
