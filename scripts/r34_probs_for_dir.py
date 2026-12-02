#!/usr/bin/env python
"""
r34_probs_for_dir.py - run a ResNet34 U-Net checkpoint on every PNG in a directory and save
float16 probabilities (plain and 8-way dihedral TTA) as one npz, keyed '<tag>' and '<tag>+tta'
with images in sorted-filename order (names stored under 'names').
Same preprocessing as rooftop/train.py: RGB/255, ImageNet mean/std, full 512x512, sigmoid.

  python scripts/r34_probs_for_dir.py --ckpt <best.pth> --dir data/hand_new35_img --tag r34_c0_shift \
      --out diagnostics/hand_labels/new35_r34_probs.npz
"""
import argparse
import os

import numpy as np
import torch
from PIL import Image
import segmentation_models_pytorch as smp

MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)


def dihedral(model, x):
    acc = 0
    for k in range(4):
        for flip in (False, True):
            t = torch.rot90(x, k, (2, 3))
            if flip:
                t = torch.flip(t, (3,))
            p = torch.sigmoid(model(t))
            if flip:
                p = torch.flip(p, (3,))
            acc = acc + torch.rot90(p, -k, (2, 3))
    return acc / 8


def main(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {dev}", flush=True)
    ck = torch.load(a.ckpt, map_location="cpu")
    m = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1)
    m.load_state_dict(ck.get("model_state", ck))
    m = m.to(dev).eval()
    names = sorted(f for f in os.listdir(a.dir) if f.endswith(".png"))
    plain, tta = [], []
    with torch.no_grad():
        for n in names:
            x = torch.from_numpy(np.asarray(Image.open(os.path.join(a.dir, n)).convert("RGB")))[None]
            x = ((x.permute(0, 3, 1, 2).float() / 255. - MEAN) / STD).to(dev)
            plain.append(torch.sigmoid(m(x))[0, 0].cpu().numpy().astype(np.float16))
            tta.append(dihedral(m, x)[0, 0].cpu().numpy().astype(np.float16))
    np.savez_compressed(a.out, names=np.array(names), **{a.tag: np.stack(plain), a.tag + "+tta": np.stack(tta)})
    print("saved", a.out, len(names), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--dir", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--out", required=True)
    main(p.parse_args())
