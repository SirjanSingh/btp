#!/usr/bin/env python
"""
panel_masks_jaipur.py - run the Jaipur-ready solar model over every crop and save the panel mask,
so panel area can later be intersected with ANY roof mask (here: the self-trained CrossEarth roofs).

Same recipe as existing_pv_area.py: crop (512 px, 0.266 m/px) upsampled --scale times to the BDAPPV
pixel size, solar U-Net, sigmoid > --solar_thr, resized back to 512. Masks are saved as 1-bit PNG
(panels are sparse, so each file is tiny). No roof model is run here.

Stage 2 (--combine) intersects the saved panel masks with roof PNGs from crossearth_teacher_maps.py
(value/255 = P(roof); roof = value >= roof_thr*255) and sums areas per tile and in total.

Usage (DGX, inside run_docker.sh):
  python scripts/panel_masks_jaipur.py --solar_ckpt <best.pth> --scale 2.6 --out data/jaipur_panel_s2.6
  python scripts/panel_masks_jaipur.py --combine --panel_dir data/jaipur_panel_s2.6 \
      --roof_dir data/jaipur_ce_selftrain_maps --roof_thr 0.50 --out diagnostics/existing_pv_ce_s2.6.json
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np
from PIL import Image

GSD = 0.266


def run_solar(a):
    import torch
    import torch.nn.functional as F
    import segmentation_models_pytorch as smp
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {dev}", flush=True)
    MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
    STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
    ck = torch.load(a.solar_ckpt, map_location="cpu")
    m = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1)
    m.load_state_dict(ck.get("model_state", ck))
    m = m.to(dev).eval()
    files = []
    for s in ("train", "val"):
        d = os.path.join(a.crops, s, "images")
        files += [os.path.join(d, f) for f in sorted(os.listdir(d))]
    os.makedirs(a.out, exist_ok=True)
    S = int(round(512 * a.scale / 32)) * 32
    with torch.no_grad():
        for i in range(0, len(files), a.batch):
            fb = files[i:i + a.batch]
            x = torch.from_numpy(np.stack([np.asarray(Image.open(f).convert("RGB")) for f in fb]))
            x = ((x.permute(0, 3, 1, 2).float() / 255. - MEAN) / STD).to(dev)
            xs = F.interpolate(x, size=(S, S), mode="bilinear", align_corners=False)
            ps = [torch.sigmoid(m(xs[j:j + a.solar_batch])) for j in range(0, len(xs), a.solar_batch)]
            p = F.interpolate(torch.cat(ps), size=(512, 512), mode="bilinear", align_corners=False)[:, 0]
            p = (p > a.solar_thr).cpu().numpy()
            for f, q in zip(fb, p):
                Image.fromarray((q * 255).astype(np.uint8)).convert("1").save(
                    os.path.join(a.out, os.path.basename(f)))
            if i % (a.batch * 50) == 0:
                print(f"{i}/{len(files)}", flush=True)


def combine(a):
    names = sorted(os.listdir(a.panel_dir))
    thr = int(round(a.roof_thr * 255))
    tiles = defaultdict(lambda: np.zeros(3, np.int64))   # roof, panel, panel_on_roof (px)
    missing = 0
    for n in names:
        rp = os.path.join(a.roof_dir, n)
        if not os.path.exists(rp):
            missing += 1
            continue
        roof = np.asarray(Image.open(rp).convert("L")) >= thr
        pan = np.asarray(Image.open(os.path.join(a.panel_dir, n)).convert("L")) > 127
        t = n.split("_")[0] + "_" + n.split("_")[1]
        tiles[t] += np.array([int(roof.sum()), int(pan.sum()), int((roof & pan).sum())])
    px = GSD ** 2
    tot = sum(tiles.values())
    out = dict(
        n_crops=len(names) - missing, missing_roof_maps=missing, roof_dir=a.roof_dir, roof_thr=a.roof_thr,
        panel_dir=a.panel_dir,
        roof_km2=tot[0] * px / 1e6, panel_km2=tot[1] * px / 1e6, panel_on_roof_km2=tot[2] * px / 1e6,
        panel_share_of_roof=tot[2] / max(tot[0], 1),
        existing_capacity_MWp_at_eta020=tot[2] * px * 0.20 / 1e3,
        per_tile={t: dict(roof_km2=v[0] * px / 1e6, panel_on_roof_m2=v[2] * px,
                          share=v[2] / max(v[0], 1)) for t, v in sorted(tiles.items())},
        note="panel area is a lower bound: the solar model misses part of some arrays (gallery check)")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "per_tile"}, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--combine", action="store_true")
    p.add_argument("--crops", default="data/jaipur_weak")
    p.add_argument("--solar_ckpt")
    p.add_argument("--solar_thr", type=float, default=0.5)
    p.add_argument("--scale", type=float, default=2.6)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--solar_batch", type=int, default=2)
    p.add_argument("--out", required=True)
    p.add_argument("--panel_dir")
    p.add_argument("--roof_dir")
    p.add_argument("--roof_thr", type=float, default=0.50)
    a = p.parse_args()
    combine(a) if a.combine else run_solar(a)
