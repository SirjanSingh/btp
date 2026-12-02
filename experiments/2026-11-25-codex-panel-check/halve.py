"""halve.py - convert Codex 2x-image polygons (codex_raw/) to 512-px coordinates (codex/)."""
import json, os, sys
H = os.path.dirname(os.path.abspath(__file__))
for f in sys.argv[1:] or os.listdir(os.path.join(H, "codex_raw")):
    if not f.endswith(".json"): continue
    d = json.load(open(os.path.join(H, "codex_raw", f)))
    for p in d["panels"]: p["polygon"] = [[q[0] / 2, q[1] / 2] for q in p["polygon"]]
    json.dump(d, open(os.path.join(H, "codex", f), "w"))
