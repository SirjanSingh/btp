#!/usr/bin/env python
"""
student_energy_city.py - ResNet-34 student (AIRS-initialised, trained on CrossEarth A2S soft maps):
 A) pick the threshold on the calib half of the 166 best hand crops (8-way dihedral TTA and plain),
    report calib/test IoU and predicted/hand area ratio per half (same rule as hand_ensemble_budget.py:
    sweep 0.15..0.70 step 0.05, max pooled calib IoU);
 B) run the same model over all 9,072 city crops (data/jaipur_weak/{train,val}/images) and accumulate roof
    pixels (and the intersection with the saved panel masks) WITHOUT writing any map to disk.
Run on the DGX inside run_docker.sh (one process per seed, one GPU each):
  ./run_docker.sh 3 "python scripts/student_energy_city.py --seed 1 --out diagnostics/student_energy_s1.json"
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch
from PIL import Image
import segmentation_models_pytorch as smp

MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
CK = {0: "checkpoints_st/student_a2s_soft.pth", 1: "checkpoints_st/student_a2s_soft_s1.pth",
      2: "checkpoints_st/student_a2s_soft_s2.pth"}
SWEEP = [round(t, 2) for t in np.arange(0.15, 0.71, 0.05)]
GSD = 0.266


def both(model, x):
    """-> (plain, tta8) sigmoid maps, shape (B,H,W) each."""
    acc, plain = 0, None
    for k in range(4):
        for flip in (False, True):
            t = torch.rot90(x, k, (2, 3))
            if flip:
                t = torch.flip(t, (3,))
            p = torch.sigmoid(model(t))
            if flip:
                p = torch.flip(p, (3,))
            p = torch.rot90(p, -k, (2, 3))
            if k == 0 and not flip:
                plain = p
            acc = acc + p
    return plain[:, 0], (acc / 8)[:, 0]


def load(paths, dev):
    x = torch.from_numpy(np.stack([np.asarray(Image.open(p).convert("RGB")) for p in paths]))
    return ((x.permute(0, 3, 1, 2).float() / 255. - MEAN) / STD).to(dev)


def counts(prob, hand, thr):
    p = prob > thr
    return np.stack([(p & hand).sum((1, 2)), (p & ~hand).sum((1, 2)), (~p & hand).sum((1, 2))], 1).astype(np.int64)


def iou(c):
    t = c.sum(0)
    return float(t[0] / max(t.sum(), 1))


def area_ratio(c):
    t = c.sum(0)
    return float((t[0] + t[1]) / max(t[0] + t[2], 1))


def main(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {dev}", flush=True)
    m = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1)
    ck = torch.load(CK[a.seed], map_location="cpu")
    m.load_state_dict(ck.get("model_state", ck))
    m = m.to(dev).eval()

    rows = list(csv.DictReader(open(a.index)))
    half = np.array([r["half"] for r in rows])
    hand = np.stack([np.asarray(Image.open(r["mask"]).convert("L")) > 127 for r in rows])
    pl, tt = [], []
    with torch.no_grad():
        for i in range(0, len(rows), 8):
            x = load([r["img"] for r in rows[i:i + 8]], dev)
            p, t = both(m, x)
            pl.append(p.cpu().numpy().astype(np.float16)); tt.append(t.cpu().numpy().astype(np.float16))
    pl, tt = np.concatenate(pl).astype(np.float32), np.concatenate(tt).astype(np.float32)
    cal, tst = half == "calib", half == "test"
    out = dict(seed=a.seed, ckpt=CK[a.seed], n_crops=len(rows), n_calib=int(cal.sum()), n_test=int(tst.sum()), hand={})
    thr = {}
    for tag, prob in (("plain", pl), ("tta8", tt)):
        C = {t: counts(prob, hand, t) for t in SWEEP}
        t = max(SWEEP, key=lambda t: iou(C[t][cal]))
        thr[tag] = t
        out["hand"][tag] = dict(thr=t, calib_iou=iou(C[t][cal]), test_iou=iou(C[t][tst]),
                                area_ratio_calib=area_ratio(C[t][cal]), area_ratio_test=area_ratio(C[t][tst]))
        print(tag, out["hand"][tag], flush=True)

    files = []
    for s in ("train", "val"):
        d = os.path.join(a.crops, s, "images")
        files += [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(".png")]
    pan = {k: os.path.join(a.panel_root + k) for k in ("2.6", "3.4")}
    px = dict(n=len(files), roof_plain=0, roof_tta=0, pan26=0, pan34=0, pan26_all=0, pan34_all=0)
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(files), a.batch):
            fb = files[i:i + a.batch]
            p, t = both(m, load(fb, dev))
            rp = (p > thr["plain"]).cpu().numpy()
            rt = (t > thr["tta8"]).cpu().numpy()
            px["roof_plain"] += int(rp.sum()); px["roof_tta"] += int(rt.sum())
            for j, f in enumerate(fb):
                n = os.path.basename(f)
                for k, key in (("2.6", "pan26"), ("3.4", "pan34")):
                    q = np.asarray(Image.open(os.path.join(pan[k], n)).convert("L")) > 127
                    px[key] += int((q & rt[j]).sum()); px[key + "_all"] += int(q.sum())
            if (i // a.batch) % 40 == 0:
                print(f"{i}/{len(files)} {time.time()-t0:.0f}s", flush=True)
    f = GSD ** 2 / 1e6
    out["city"] = dict(n_crops=px["n"], thr_plain=thr["plain"], thr_tta8=thr["tta8"],
                       roof_km2_plain=px["roof_plain"] * f, roof_km2_tta8=px["roof_tta"] * f,
                       panel_on_roof_km2_s2_6=px["pan26"] * f, panel_on_roof_km2_s3_4=px["pan34"] * f,
                       panel_km2_all_s2_6=px["pan26_all"] * f, panel_km2_all_s3_4=px["pan34_all"] * f,
                       roof_px_tta8=px["roof_tta"], seconds=time.time() - t0)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out["city"], indent=1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True, choices=(0, 1, 2))
    p.add_argument("--index", default="data/hand_r12b2/review_v2/index_v2_best.csv")
    p.add_argument("--crops", default="data/jaipur_weak")
    p.add_argument("--panel_root", default="data/jaipur_panel_s")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--out", required=True)
    main(p.parse_args())
