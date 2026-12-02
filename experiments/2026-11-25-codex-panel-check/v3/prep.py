"""prep.py - split each 512 crop into 4 quarters (256 px) and enlarge 4x to 1024 px -> v3/q/<name>_q<0-3>.png"""
import csv, os
from PIL import Image
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(H)
for r in csv.DictReader(open(os.path.join(R, "selection.csv"))):
    im = Image.open(os.path.join(R, "img", r["name"])).convert("RGB")
    for q, (x, y) in enumerate(((0, 0), (256, 0), (0, 256), (256, 256))):
        im.crop((x, y, x + 256, y + 256)).resize((1024, 1024), Image.LANCZOS).save(os.path.join(H, "q", f"{r['name'][:-4]}_q{q}.png"))
