#!/usr/bin/env python
"""
rescore_hand_187.py - like rescore_hand_subsets.py but over all 187 reviewed crops: the original 152
(saved probability caches) plus the 35 crops that had masks but were not in index.csv (predictions
run fresh, inference only). No training.

Models scored on all 187: CrossEarth self-trained + TTA8 (maps are 8-bit PNG = P(roof)*255) and
r34_c0_shift (Open Buildings labels, shifted) plain / + TTA8.
Subsets from the handreview/1 JSON: ALL (incl. remove), KEEP-only ("best"), KEEP+MAYBE ("usable").
Crop halves: each tile is wholly calib or test; new crops take their tile's half from index.csv.
Protocol as before: threshold chosen on the calib half, pooled IoU on the test half, crop bootstrap CI.
Also: predicted roof on crops with an empty mask (false positives) and the new-35 crops on their own.
"""
import argparse
import csv
import json
import os

import numpy as np
from PIL import Image

HL = "diagnostics/hand_labels/"
SWEEP = np.round(np.arange(0.05, 0.951, 0.05), 2)


def counts(prob, hand, thr):
    p = prob > thr
    return np.stack([(p & hand).sum((1, 2)), (p & ~hand).sum((1, 2)), (~p & hand).sum((1, 2))], 1).astype(np.int64)


def iou(c):
    t = c.sum(0)
    return float(t[0] / max(t.sum(), 1))


def ratio(c):
    t = c.sum(0)
    return float((t[0] + t[1]) / max(t[0] + t[2], 1))


def main(a):
    rows = list(csv.DictReader(open(a.index)))
    tile = lambda n: "_".join(n.split("_")[:2])
    tile_half = {tile(r["name"]): r["half"] for r in rows}
    names152 = [r["name"].replace(".png", "") for r in rows]
    new = sorted(os.path.splitext(f)[0] for f in os.listdir(a.new_img))
    names = names152 + new
    is_new = np.array([False] * len(names152) + [True] * len(new))
    dec = json.load(open(a.review))["decisions"]
    v = np.array([dec[n]["v"] for n in names])
    half = np.array([tile_half[tile(n)] for n in names])
    hand = np.stack([np.asarray(Image.open(os.path.join(a.masks, n + ".png")).convert("L")) > 127 for n in names])
    empty = hand.sum((1, 2)) == 0
    print(f"crops {len(names)} (152 old + {len(new)} new) | review {dict(zip(*np.unique(v, return_counts=True)))} "
          f"| empty-mask crops {int(empty.sum())} (new: {int((empty & is_new).sum())})")

    def load(tag):
        if tag == "CE self-trained + TTA8":
            old = np.load(HL + "crossearth_selftrain_r1_probs.npz")["ce_selftrain_r1+tta"].astype(np.float32)
            nw = np.stack([np.asarray(Image.open(os.path.join(a.new_ce, n + ".png")).convert("L")).astype(np.float32) / 255
                           for n in new])
        else:
            key = "r34_c0_shift" + ("+tta" if tag.endswith("TTA8") else "")
            old = np.load(HL + "ensemble_budget_probs.npz")[key].astype(np.float32)
            z = np.load(HL + "new35_r34_probs.npz")
            order = {n: i for i, n in enumerate([s.replace(".png", "") for s in z["names"]])}
            nw = z[key].astype(np.float32)[[order[n] for n in new]]
        return np.concatenate([old, nw])

    subsets = {"ALL 187 (incl. remove)": np.ones(len(names), bool), "BEST (keep)": v == "keep",
               "USABLE (keep+maybe)": v != "remove"}
    rng = np.random.default_rng(0)
    out = {}
    for tag in ("CE self-trained + TTA8", "r34_c0_shift (Open Buildings) plain", "r34_c0_shift (Open Buildings) + TTA8"):
        prob = load(tag)
        C = {t: counts(prob, hand, t) for t in SWEEP}
        res = {}
        for sname, sm in subsets.items():
            cal, tst = sm & (half == "calib"), sm & (half == "test")
            thr = max(SWEEP, key=lambda t: iou(C[t][cal]))
            ti = np.where(tst)[0]
            boot = [iou(C[thr][rng.choice(ti, len(ti))]) for _ in range(500)]
            e = sm & empty
            fp_m2 = float(C[thr][e][:, 1].sum() * 0.266 ** 2) if e.any() else 0.0
            res[sname] = dict(n=int(sm.sum()), n_calib=int(cal.sum()), n_test=int(tst.sum()), thr=float(thr),
                              calib_iou=iou(C[thr][cal]), test_iou=iou(C[thr][tst]),
                              ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                              area_calib=ratio(C[thr][cal]), area_test=ratio(C[thr][tst]),
                              empty_crops=int(e.sum()), fp_roof_m2_on_empty=fp_m2,
                              fp_m2_per_empty_crop=fp_m2 / max(int(e.sum()), 1))
        thr = res["USABLE (keep+maybe)"]["thr"]
        nm = is_new & (v != "remove")
        res["NEW-35 alone (keep+maybe), thr as USABLE"] = dict(n=int(nm.sum()), pooled_iou=iou(C[thr][nm]),
                                                              area_ratio=ratio(C[thr][nm]))
        out[tag] = res
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"\n{'model':38s} {'subset':24s} n(c/t)   thr calib  TEST  [95% CI]        area c/t  FPm2/empty")
    for tag, res in out.items():
        for s in subsets:
            r = res[s]
            print(f"{tag:38s} {s:24s} {r['n_calib']:>3}/{r['n_test']:<3}  {r['thr']:.2f} {r['calib_iou']:.3f} {r['test_iou']:.3f} "
                  f"[{r['ci95'][0]:.3f},{r['ci95'][1]:.3f}]  {r['area_calib']:.2f}/{r['area_test']:.2f}   "
                  f"{r['fp_m2_per_empty_crop']:.0f} ({r['empty_crops']} empty)")
        print(f"{'':38s} {res['NEW-35 alone (keep+maybe), thr as USABLE']}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--index", default="data/hand_r12b2/index.csv")
    p.add_argument("--review", default="data/hand_r12b2/handreview_sirjan_2026-11-24.json")
    p.add_argument("--masks", default="data/hand_r12b2/masks")
    p.add_argument("--new_img", default="data/hand_new35_img")
    p.add_argument("--new_ce", default="data/hand_new35_ce_maps")
    p.add_argument("--out", default=HL + "subsets_187.json")
    main(p.parse_args())
