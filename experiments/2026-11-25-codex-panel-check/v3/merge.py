"""merge.py - quarter polygons (pass 2 'fix', else pass 1) back to 512-px crop coordinates -> ../codex_v3/<name>.json"""
import csv, json, os
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(H)
OFF = ((0, 0), (256, 0), (0, 256), (256, 256)); os.makedirs(os.path.join(R, "codex_v3"), exist_ok=True); used = {"fix": 0, "raw": 0, "missing": 0}
for r in csv.DictReader(open(os.path.join(R, "selection.csv"))):
    n = r["name"][:-4]; panels, notes = [], []
    for q, (ox, oy) in enumerate(OFF):
        src = next((s for s in ("fix", "raw") if os.path.exists(os.path.join(H, s, f"{n}_q{q}.json")) and os.path.getsize(os.path.join(H, s, f"{n}_q{q}.json"))), None)
        if not src: used["missing"] += 1; continue
        used[src] += 1; d = json.load(open(os.path.join(H, src, f"{n}_q{q}.json")))
        notes.append(f"q{q}: {d['notes']}")
        for p in d["panels"]:
            panels.append(dict(polygon=[[ox + min(max(a[0], 0), 1024) / 4, oy + min(max(a[1], 0), 1024) / 4] for a in p["polygon"] if len(a) >= 2], confidence=p["confidence"]))
    json.dump(dict(panels=panels, notes=" | ".join(notes)), open(os.path.join(R, "codex_v3", n + ".json"), "w"))
print(used)
