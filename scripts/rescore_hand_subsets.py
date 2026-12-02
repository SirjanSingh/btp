#!/usr/bin/env python
"""
rescore_hand_subsets.py - re-score SAVED hand-crop probability maps on label-quality subsets.
No training, no inference: only reads the *_probs.npz caches written by score_crossearth_hand.py /
hand_ensemble_budget.py / student scoring, plus the hand masks.

Subsets come from a handreview/1 JSON (decisions: keep / maybe / remove per crop):
  ALL152   every crop (the number reported so far)
  BEST     keep only
  USABLE   keep + maybe          (the "remove" crops are dropped from both)
Protocol is the same as before: crops are split calib/test by `half` in index.csv, threshold is
chosen on the calib half, IoU is pooled over the test half, crop bootstrap 95% CI.
Two threshold rules are reported per subset:
  thr@subset   re-chosen on that subset's calib half
  thr@all152   the threshold chosen on the full 152-crop calib half (no re-tuning)
Also reports predicted/hand area ratio per half (feeds the energy calibration) and the score of the
dropped crops on their own.

Usage (DGX, host python is fine; needs numpy + PIL):
  python scripts/rescore_hand_subsets.py --index data/hand_r12b2/index.csv \
     --review data/hand_r12b2/handreview_sirjan_2026-11-24.json --out diagnostics/hand_labels/subsets.json
"""
import argparse
import csv
import json

import numpy as np
from PIL import Image

HL = "diagnostics/hand_labels/"
MODELS = [  # tag -> (npz, key)
    ("CE self-trained, plain", HL + "crossearth_selftrain_r1_probs.npz", "ce_selftrain_r1"),
    ("CE self-trained + TTA8", HL + "crossearth_selftrain_r1_probs.npz", "ce_selftrain_r1+tta"),
    ("ResNet student (a2s soft) + TTA8, seed0", HL + "student_a2s_soft_last_tta8_probs.npz", "p"),
    ("ResNet student (a2s soft) + TTA8, seed1", HL + "student_a2s_soft_s1_last_tta8_probs.npz", "p"),
    ("ResNet student (a2s soft) + TTA8, seed2", HL + "student_a2s_soft_s2_last_tta8_probs.npz", "p"),
    ("r34_c0_shift (OB labels), plain", HL + "ensemble_budget_probs.npz", "r34_c0_shift"),
    ("r34_c0_shift (OB labels) + TTA8", HL + "ensemble_budget_probs.npz", "r34_c0_shift+tta"),
]
SWEEP = np.round(np.arange(0.05, 0.951, 0.05), 2)


def counts(prob, hand, thr):
    p = prob > thr
    tp = (p & hand).sum((1, 2)).astype(np.int64)
    return np.stack([tp, (p & ~hand).sum((1, 2)), (~p & hand).sum((1, 2))], 1)   # tp, fp, fn


def iou(c):
    t = c.sum(0)
    return float(t[0] / max(t.sum(), 1))


def area_ratio(c):
    t = c.sum(0)
    return float((t[0] + t[1]) / max(t[0] + t[2], 1))


def main(a):
    rows = list(csv.DictReader(open(a.index)))
    names = [r["name"].replace(".png", "") for r in rows]
    dec = json.load(open(a.review))["decisions"]
    v = np.array([dec[n]["v"] for n in names])
    half = np.array([r["half"] for r in rows])
    hand = np.stack([np.asarray(Image.open(r["mask"]).convert("L")) > 127 for r in rows])
    subsets = {"ALL152": np.ones(len(rows), bool), "BEST (keep)": v == "keep",
               "USABLE (keep+maybe)": v != "remove"}
    print({k: int(m.sum()) for k, m in subsets.items()}, "dropped:", {x: int((v == x).sum()) for x in ("maybe", "remove")})
    for k, m in subsets.items():
        print(f"  {k}: calib {int((m & (half == 'calib')).sum())}  test {int((m & (half == 'test')).sum())}")

    rng = np.random.default_rng(0)
    out = {"n": {k: int(m.sum()) for k, m in subsets.items()}, "models": {}}
    for tag, f, key in MODELS:
        prob = np.load(f)[key].astype(np.float32)
        C = {t: counts(prob, hand, t) for t in SWEEP}
        res = {}
        thr_all = max(SWEEP, key=lambda t: iou(C[t][(half == "calib")]))
        for sname, sm in subsets.items():
            cal, tst = sm & (half == "calib"), sm & (half == "test")
            thr_sub = max(SWEEP, key=lambda t: iou(C[t][cal]))
            ti = np.where(tst)[0]
            boot = [iou(C[thr_sub][rng.choice(ti, len(ti))]) for _ in range(500)]
            res[sname] = dict(
                thr_subset=float(thr_sub), calib_iou=iou(C[thr_sub][cal]), test_iou=iou(C[thr_sub][tst]),
                test_ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                test_iou_at_thr_all152=iou(C[thr_all][tst]),
                area_ratio_calib=area_ratio(C[thr_sub][cal]), area_ratio_test=area_ratio(C[thr_sub][tst]))
        dropped = {x: float(iou(C[thr_all][v == x])) for x in ("maybe", "remove")}
        res["thr_all152"] = float(thr_all)
        res["dropped_crops_iou_at_thr_all152"] = dropped
        out["models"][tag] = res
    json.dump(out, open(a.out, "w"), indent=1)

    print(f"\n{'model':44s} {'subset':20s} thr  calibIoU TESTiou  [95% CI]        @thr152  area c/t")
    for tag, res in out["models"].items():
        for sname in subsets:
            r = res[sname]
            print(f"{tag:44s} {sname:20s} {r['thr_subset']:.2f} {r['calib_iou']:.3f}    {r['test_iou']:.3f}  "
                  f"[{r['test_ci95'][0]:.3f},{r['test_ci95'][1]:.3f}]  {r['test_iou_at_thr_all152']:.3f}   "
                  f"{r['area_ratio_calib']:.2f}/{r['area_ratio_test']:.2f}")
        print(f"{'':44s} dropped-crop IoU @thr152: {res['dropped_crops_iou_at_thr_all152']}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--index", required=True)
    p.add_argument("--review", required=True)
    p.add_argument("--out", default=HL + "subsets.json")
    main(p.parse_args())
