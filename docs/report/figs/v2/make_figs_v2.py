"""Round 2 deck figures, set 2 (data-driven). Run: python docs/report/figs/v2/make_figs_v2.py
Inputs (read-only copies of DGX files; see FIGS_V2_NOTES.md):
  SP/dgx_pull/crossearth_selftrain_r1_probs.npz, index.csv, masks/   (hand masks, self-trained probabilities)
  SP/teacher/crossearth_whu_{a2s,s2a}_c0_probs.npz                   (zero-shot teacher probabilities, key '...+tta')
  SP/airs/airs77_{image,label}.png                                   (1816 px crop of AIRS christchurch_77, streamed from the DGX)
"""
import csv
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.patches import FancyArrowPatch, Rectangle
from PIL import Image

try:
    from scipy import ndimage as ndi
except Exception:  # pragma: no cover
    ndi = None

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
SP = os.environ.get("BTP_SP", r"D:\tmp\claude\482079d6fb74fddf\a144e34a-c426-4369-956d-549027b08380\scratchpad")
CREAM, GREEN, INK, GREY, WARM, BLUE = "#F3ECDC", "#1E7450", "#1F2A24", "#8A8F8B", "#C8742B", "#2F6FA8"
PALEBLUE = "#CFE0EE"
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.edgecolor": GREY, "hatch.linewidth": 1.0,
})
RES = {}


def save(fig, name):
    fig.savefig(os.path.join(HERE, name), dpi=200, facecolor=CREAM, transparent=False)
    plt.close(fig)


# ------------------------------------------------------------------ data helpers
rows = list(csv.DictReader(open(os.path.join(SP, "dgx_pull", "index.csv"), encoding="utf-8")))
NAME2I = {r["name"]: i for i, r in enumerate(rows)}
_cache = {}


def find(name, sub):
    for g in ("sirjan", "priyal", "khushi"):
        p = os.path.join(ROOT, "labelling", "r12_batch2", g, sub, name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"{sub}/{name}")


def img(name):
    return np.asarray(Image.open(find(name, "images")).convert("RGB"))


def gt(name):
    return np.asarray(Image.open(os.path.join(SP, "dgx_pull", "masks", name)).convert("L")) > 127


def ob(name):
    return np.asarray(Image.open(find(name, "openbuildings_reference")).convert("L")) > 127


def probs(key, f, k=None):
    if f not in _cache:
        _cache[f] = np.load(f)
    return _cache[f][k or key]


def ours():
    return probs(None, os.path.join(SP, "dgx_pull", "crossearth_selftrain_r1_probs.npz"), "ce_selftrain_r1+tta")


def teacher(i):
    a = probs(None, os.path.join(SP, "teacher", "crossearth_whu_a2s_c0_probs.npz"), "crossearth_whu_a2s_c0+tta")[i]
    s = probs(None, os.path.join(SP, "teacher", "crossearth_whu_s2a_c0_probs.npz"), "crossearth_whu_s2a_c0+tta")[i]
    return (a.astype(np.float32) + s.astype(np.float32)) / 2.0


def iou(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def translate(m, dy, dx):
    """Shift a boolean mask by (dy, dx) pixels with zero fill (dy>0 = south, dx<0 = west)."""
    out = np.zeros_like(m)
    h, w = m.shape
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    out[yd, xd] = m[ys, xs]
    return out


def dilate(m, n):
    if ndi is not None:
        return ndi.binary_dilation(m, structure=np.ones((3, 3), bool), iterations=n)
    out = m.copy()
    for _ in range(n):
        o = out.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                o |= np.roll(np.roll(out, dy, 0), dx, 1)
        out = o
    return out


def erode(m, n):
    return ~dilate(~m, n)


def outline(ax, m, colour, lw=1.4):
    ax.contour(m.astype(float), levels=[0.5], colors=[colour], linewidths=lw)


def badge(ax, text, loc=(0.97, 0.03), ha="right", va="bottom", fs=14):
    ax.text(loc[0], loc[1], text, transform=ax.transAxes, ha=ha, va=va, fontsize=fs, fontweight="bold",
            color=INK, bbox=dict(boxstyle="round,pad=0.3", fc=CREAM, ec="none", alpha=0.94))


def clean(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor(GREY); s.set_linewidth(0.6)


# ------------------------------------------------------------------ 1 chain_tile
def chain_tile(name):
    i = NAME2I[name]
    im, g, p = img(name), gt(name), ours()[i].astype(np.float32) >= 0.50
    T = teacher(i)
    heat = LinearSegmentedColormap.from_list("cg", [CREAM, "#9CC9B4", GREEN])
    fig, axes = plt.subplots(1, 4, figsize=(16, 5.4), facecolor=CREAM, gridspec_kw=dict(wspace=0.14))
    axes[0].imshow(im)
    h = axes[1].imshow(T, cmap=heat, vmin=0.27, vmax=0.73)
    pl = np.zeros(T.shape + (3,))
    pl[:] = matplotlib.colors.to_rgb(PALEBLUE)
    pl[(T > 0.30) & (T < 0.50)] = matplotlib.colors.to_rgb("#B9B7B0")
    pl[T >= 0.50] = matplotlib.colors.to_rgb(GREEN)
    axes[2].imshow(pl)
    axes[3].imshow(im)
    ov = np.zeros(p.shape + (4,)); ov[p] = to_rgba(BLUE, 0.5)
    axes[3].imshow(ov)
    outline(axes[3], p, BLUE, 1.0)
    outline(axes[3], g, GREEN, 1.6)
    for a in axes:
        clean(a)
    cap = ["Jaipur tile", "Teacher probability", "Pseudo-label", "Self-trained prediction"]
    for a, c in zip(axes, cap):
        a.set_xlabel(c, fontsize=16, labelpad=8)
    cax = axes[1].inset_axes([0.08, 0.05, 0.84, 0.035])
    cb = fig.colorbar(h, cax=cax, orientation="horizontal", ticks=[0.27, 0.5, 0.73])
    cb.ax.tick_params(labelsize=11, length=3); cb.outline.set_edgecolor(GREY)
    cb.ax.set_xticklabels(["0.27", "0.50", "0.73"], bbox=None)
    # legend for the pseudo-label panel, inside the axes bottom-left
    from matplotlib.patches import Patch
    axes[2].legend(handles=[Patch(fc=GREEN, label="roof (>= 0.50)"), Patch(fc="#B9B7B0", label="ignored (0.30 to 0.50)"),
                            Patch(fc=PALEBLUE, label="background (<= 0.30)")], loc="lower left", fontsize=10.5,
                   frameon=True, facecolor=CREAM, edgecolor="none", framealpha=0.94)
    axes[3].legend(handles=[Patch(fc="none", ec=GREEN, lw=1.6, label="hand label"),
                            Patch(fc=to_rgba(BLUE, 0.5), ec=BLUE, label="prediction")], loc="lower left", fontsize=10.5,
                   frameon=True, facecolor=CREAM, edgecolor="none", framealpha=0.94)
    badge(axes[3], f"IoU {iou(p, g):.2f}", loc=(0.97, 0.97), va="top")
    fig.subplots_adjust(left=0.01, right=0.995, top=0.98, bottom=0.12)
    # arrows between panels (figure coordinates)
    for a, b in zip(axes[:-1], axes[1:]):
        pa, pb = a.get_position(), b.get_position()
        x0, x1 = pa.x1 + 0.004, pb.x0 - 0.004
        fig.add_artist(FancyArrowPatch((x0, 0.55), (x1, 0.55), transform=fig.transFigure, arrowstyle="-|>",
                                       mutation_scale=22, lw=2.2, color=INK))
    save(fig, "chain_tile.png")
    RES["chain_tile"] = dict(name=name, half=rows[i]["half"], ours_iou=iou(p, g),
                             teacher_roof_share=float((T >= .5).mean()), ignored_share=float(((T > .3) & (T < .5)).mean()))


# ------------------------------------------------------------------ 2 teacher_hist
def teacher_hist():
    n = len(rows)
    edges = np.linspace(0.26, 0.74, 97)
    tot = np.zeros(len(edges) - 1)
    reg = np.zeros(3)  # background, ignored, roof
    reg_test = np.zeros(3)
    allv_min, allv_max = 1.0, 0.0
    for i in range(n):
        T = teacher(i).ravel()
        allv_min, allv_max = min(allv_min, float(T.min())), max(allv_max, float(T.max()))
        tot += np.histogram(T, bins=edges)[0]
        c = np.array([(T <= 0.30).sum(), ((T > 0.30) & (T < 0.50)).sum(), (T >= 0.50).sum()], float)
        reg += c
        if rows[i]["half"] == "test":
            reg_test += c
    share, share_t = reg / reg.sum(), reg_test / reg_test.sum()
    fig, ax = plt.subplots(figsize=(12, 6), facecolor=CREAM)
    ax.set_facecolor(CREAM)
    mid = (edges[:-1] + edges[1:]) / 2
    cols = [PALEBLUE if m <= 0.30 else ("#B9B7B0" if m < 0.50 else GREEN) for m in mid]
    ax.bar(mid, tot, width=np.diff(edges), color=cols, edgecolor=CREAM, linewidth=0.4)
    ax.set_yscale("log")
    ax.axvline(0.30, color=INK, ls="--", lw=1.4); ax.axvline(0.50, color=INK, ls="--", lw=1.4)
    ymax = tot.max() * 1.6
    ax.set_ylim(max(tot[tot > 0].min() * 0.5, 1), ymax)
    ax.set_xlim(0.255, 0.745)
    ax.text(0.30, ymax * 0.8, " cut-off 0.30", ha="left", va="top", fontsize=13)
    ax.text(0.50, ymax * 0.8, " cut-off 0.50", ha="left", va="top", fontsize=13)
    NL = chr(10)
    for x, t, c in ((0.285, f"background{NL}{share[0]*100:.0f}% of pixels", "#4C7FA5"),
                    (0.40, f"ignored{NL}{share[1]*100:.0f}%", "#6B6A64"),
                    (0.62, f"roof{NL}{share[2]*100:.0f}%", GREEN)):
        ax.text(x, 1.02, t, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=15,
                fontweight="bold", color=c, clip_on=False)
    ax.annotate("", xy=(0.269, 1.28), xytext=(0.731, 1.28), xycoords=ax.get_xaxis_transform(),
                textcoords=ax.get_xaxis_transform(), arrowprops=dict(arrowstyle="<->", color=WARM, lw=2), annotation_clip=False)
    ax.text(0.50, 1.30, "all teacher outputs fall inside 0.27 to 0.73", transform=ax.get_xaxis_transform(), ha="center",
            va="bottom", fontsize=14, color=WARM, fontweight="bold", clip_on=False)
    ax.set_xlabel("Teacher roof probability (A2S + S2A, 8-way TTA, mean)", fontsize=14)
    ax.set_ylabel("Pixels (log scale)", fontsize=14)
    ax.tick_params(labelsize=12)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.76, bottom=0.13)
    save(fig, "teacher_hist.png")
    RES["teacher_hist"] = dict(share_all152=dict(background=share[0], ignored=share[1], roof=share[2]),
                               share_test76=dict(background=share_t[0], ignored=share_t[1], roof=share_t[2]),
                               min=allv_min, max=allv_max)


# ------------------------------------------------------------------ 3 shift_overlay
def shift_overlay():
    best = None
    stats = []
    for i, r in enumerate(rows):
        n = r["name"]
        g, o = gt(n), ob(n)
        if o.mean() < 0.22 or g.mean() < 0.15:
            continue
        a, b, c = iou(o, g), iou(translate(o, 7, -3), g), iou(translate(o, -7, 3), g)
        stats.append((b - a, n, a, b, c, o.mean(), g.mean()))
    stats.sort(reverse=True)
    gain, n, a, b, c, osh, gsh = stats[0]
    g, o, im = gt(n), ob(n), img(n)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.2), facecolor=CREAM, gridspec_kw=dict(wspace=0.03))
    for ax, m, t, v in ((axes[0], o, "Open Buildings as published", a),
                        (axes[1], translate(o, 7, -3), "After shifting 7 px south, 3 px west", b)):
        ax.imshow(im)
        ov = np.zeros(m.shape + (4,)); ov[m] = to_rgba(WARM, 0.25); ax.imshow(ov)
        outline(ax, m, WARM, 1.5); outline(ax, g, GREEN, 1.5)
        clean(ax); ax.set_xlabel(t, fontsize=15, labelpad=8)
        badge(ax, f"IoU {v:.2f}", loc=(0.97, 0.97), va="top")
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(fc="none", ec=WARM, lw=1.5, label="Open Buildings footprint"),
                            Patch(fc="none", ec=GREEN, lw=1.5, label="hand label")], loc="lower left", fontsize=11,
                   frameon=True, facecolor=CREAM, edgecolor="none", framealpha=0.94)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.09)
    save(fig, "shift_overlay.png")
    # pooled over all 152 and test half
    def pooled(sh, half=None):
        I = U = 0
        for r in rows:
            if half and r["half"] != half:
                continue
            o2 = translate(ob(r["name"]), *sh) if sh else ob(r["name"]); g2 = gt(r["name"])
            I += (o2 & g2).sum(); U += (o2 | g2).sum()
        return float(I / U)
    RES["shift_overlay"] = dict(name=n, half=[r["half"] for r in rows if r["name"] == n][0], ob_share=osh, hand_share=gsh,
                                iou_unshifted=a, iou_7S_3W=b, iou_opposite_7N_3E=c,
                                pooled_all=dict(unshifted=pooled(None), shifted=pooled((7, -3)), opposite=pooled((-7, 3))),
                                top5=[(s[1], round(s[2], 3), round(s[3], 3)) for s in stats[:5]])


# ------------------------------------------------------------------ 4 ground_scale
def ground_scale(jaipur_name):
    air = np.asarray(Image.open(os.path.join(SP, "airs", "airs77_image.png")).convert("RGB"))
    jp = img(jaipur_name)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.4), facecolor=CREAM, gridspec_kw=dict(wspace=0.04))
    side_m = 512 * 0.266
    for ax, im, mpp, lab, px in ((axes[0], air, 0.075, "AIRS, New Zealand: 7.5 cm per pixel", air.shape[1]),
                                 (axes[1], jp, 0.266, "Jaipur: 26.6 cm per pixel", jp.shape[1])):
        ax.imshow(im, extent=(0, px, px, 0))
        clean(ax)
        bar = 50.0 / mpp
        x0, y0 = px * 0.05, px * 0.93
        ax.add_patch(Rectangle((x0, y0 - px * 0.012), bar, px * 0.024, fc="white", ec=INK, lw=1.2))
        ax.text(x0 + bar / 2, y0 - px * 0.03, "50 m", ha="center", va="bottom", fontsize=15, fontweight="bold",
                color="white", bbox=dict(boxstyle="round,pad=0.2", fc=INK, ec="none", alpha=0.75))
        ax.set_xlabel(f"{lab}\n{px} px across the same {side_m:.0f} m", fontsize=14, labelpad=8)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.14)
    save(fig, "ground_scale.png")
    RES["ground_scale"] = dict(jaipur=jaipur_name, side_m=side_m, ratio_side=26.6 / 7.5, ratio_area=(26.6 / 7.5) ** 2,
                               airs_px=int(air.shape[1]), jaipur_px=int(jp.shape[1]))


# Headline (2026-11-25): final model = ResNet-34 student, 0.706 +- 0.005 (3 seeds) on the 81 test crops of the 166
# reviewed set (diagnostics/hand_labels/review_v2/students_tta_best.json, plain). Was 0.717 (self-trained CrossEarth, 152 set).
OURS = 0.706


# ------------------------------------------------------------------ 5 sota_bars
def sota_bars():
    items = [("Inria, supervised (UANet)", 0.831, "x"), ("Inria, supervised (UAGLNet)", 0.837, "x"),
             ("WHU, supervised (DeepSwinLite)", 0.92, "x"), ("WHU, zero-shot (Grounded-SAM)", 0.71, "x"),
             ("Rural India, supervised (mIoU)", 0.61, "d"), ("Ours: student, Jaipur test half", OURS, "o")]
    items = sorted(items, key=lambda t: t[1])
    fig, ax = plt.subplots(figsize=(12, 6), facecolor=CREAM)
    ax.set_facecolor(CREAM)
    for k, (lab, v, kind) in enumerate(items):
        if kind == "o":
            ax.barh(k, v, color=WARM, height=0.62)
        elif kind == "d":
            ax.barh(k, v, fc=CREAM, ec=GREY, ls="--", lw=1.6, hatch="//", height=0.62)
        else:
            ax.barh(k, v, fc="#C9D8CF", ec=GREEN, lw=1.0, hatch="//", height=0.62)
        lab_v = {0.92: "about 0.92", 0.71: "about 0.71", 0.61: "0.61"}.get(v, f"{v:.3f}")
        ax.text(v + 0.008, k, lab_v, va="center", fontsize=15, fontweight="bold",
                color=WARM if kind == "o" else INK)
    ax.set_yticks(range(len(items))); ax.set_yticklabels([t[0] for t in items], fontsize=14)
    ax.set_xlim(0, 1.12); ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax.tick_params(axis="x", labelsize=12)
    ax.set_xlabel("IoU (best known)", fontsize=14)
    ax.axvline(OURS, color=WARM, ls=":", lw=1.4)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.text(0.99, 0.015, "Different datasets and protocols: for scale only, not a ranking. Rural India: Rangdal et al., ISPRS Annals 2025.",
             ha="right", va="bottom", fontsize=12, color="#555A56")
    fig.subplots_adjust(left=0.30, right=0.98, top=0.97, bottom=0.17)
    save(fig, "sota_bars.png")


# ------------------------------------------------------------------ 6 failed_bars
def failed_bars():
    fig, ax = plt.subplots(figsize=(12, 6), facecolor=CREAM)
    ax.set_facecolor(CREAM)
    rowsb = [("AIRS source model, no adaptation", 0.154, None), ("Eight self-training arms (A to M)", 0.04, 0.13),
             ("Our run of DUDA (WACV 2026)", 0.274, None), ("Best self-training arm (R)", 0.317, None)]
    for k, (lab, lo, hi) in enumerate(rowsb[::-1]):
        if hi is None:
            ax.barh(k, lo, fc="#E4E0D3", ec=GREY, hatch="//", height=0.58)
            ax.text(lo + 0.01, k, f"{lo:.3f}", va="center", fontsize=15, fontweight="bold")
        else:
            ax.barh(k, hi, fc="#E4E0D3", ec=GREY, hatch="//", height=0.58)
            ax.barh(k, hi - lo, left=lo, fc="#D1CBB8", ec=GREY, height=0.58)
            ax.text(hi + 0.01, k, f"{lo:.2f} to {hi:.2f}", va="center", fontsize=15, fontweight="bold")
    ax.set_yticks(range(len(rowsb))); ax.set_yticklabels([r[0] for r in rowsb[::-1]], fontsize=14)
    ax.set_xlim(0, 0.9)
    ax.axvline(OURS, color=WARM, ls="--", lw=2)
    ax.text(OURS - 0.006, 3.45, f"ours (student), test half: {OURS:.3f}\n(different protocol)", ha="right", va="top", fontsize=13,
            color=WARM, fontweight="bold")
    ax.set_ylim(-0.6, 3.6)
    ax.set_xlabel("IoU on hand-labelled Jaipur roofs: all 152 crops, fixed 0.5 threshold", fontsize=14)
    ax.tick_params(axis="x", labelsize=12)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.subplots_adjust(left=0.33, right=0.98, top=0.97, bottom=0.13)
    save(fig, "failed_bars.png")


# ------------------------------------------------------------------ 7 edge_zoom
def edge_zoom():
    P = ours()
    cands = []
    for i, r in enumerate(rows):
        if r["half"] != "test":
            continue
        n = r["name"]; g = gt(n); p = P[i].astype(np.float32) >= 0.50
        if g.mean() < 0.12:
            continue
        band = dilate(g, 3) & ~erode(g, 3)
        err = p ^ g
        edge_share = (err & band).sum() / max(err.sum(), 1)
        keep = ~band
        iou_ex = ((p & g) & keep).sum() / max(((p | g) & keep).sum(), 1)
        cands.append((iou(p, g) - 0.2 * (1 - edge_share), n, iou(p, g), float(iou_ex), float(edge_share)))
    cands.sort(reverse=True)
    _, n, v, vex, es = cands[0]
    i = NAME2I[n]; g = gt(n); p = P[i].astype(np.float32) >= 0.50; im = img(n)
    band = dilate(g, 3) & ~erode(g, 3)
    # 160 px window with the most hand-label boundary pixels that also contains errors
    bd = band.astype(float); err = (p ^ g).astype(float)
    best, by, bx = -1, 0, 0
    for y in range(0, 512 - 160 + 1, 16):
        for x in range(0, 512 - 160 + 1, 16):
            s = bd[y:y + 160, x:x + 160].sum() * (1 + err[y:y + 160, x:x + 160].mean() * 4)
            if s > best:
                best, by, bx = s, y, x
    sl = (slice(by, by + 160), slice(bx, bx + 160))
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.2), facecolor=CREAM, gridspec_kw=dict(wspace=0.03))
    for k, ax in enumerate(axes):
        ax.imshow(im[sl], interpolation="nearest")
        gz, pz, bz = g[sl], p[sl], band[sl]
        if k == 1:
            ov = np.zeros(bz.shape + (4,)); ov[bz] = to_rgba(WARM, 0.45); ax.imshow(ov)
        outline(ax, pz, BLUE, 4.0); outline(ax, gz, GREEN, 1.6)
        clean(ax)
        ax.set_xlabel("Hand label (green) vs prediction (blue)" if k == 0 else "Same, with the 3 px band around hand edges shaded",
                      fontsize=14, labelpad=8)
    badge(axes[0], f"IoU {v:.2f} on this crop", loc=(0.03, 0.97), ha="left", va="top", fs=14)
    badge(axes[1], f"{vex:.2f} with the band ignored", loc=(0.03, 0.97), ha="left", va="top", fs=14)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.10)
    save(fig, "edge_zoom.png")
    RES["edge_zoom"] = dict(name=n, window_yx=(by, bx), iou_full=v, iou_band_ignored=vex, edge_error_share=float(es),
                            top3=[(c[1], round(c[2], 3), round(c[3], 3), round(c[4], 3)) for c in cands[:3]])


def teacher_hist_soft():
    """Slide 13 (student story, 2026-11-25): the A2S teacher (8-way TTA, the maps the student learns from) on the 152
    hand crops, no cut-off bands. Counts computed on the DGX from data/cache_ce/crossearth_whu_a2s_c0_probs.npz
    ('crossearth_whu_a2s_c0+tta') and saved to teacher_a2s_hist.json."""
    d = json.load(open(os.path.join(HERE, "teacher_a2s_hist.json")))
    edges, tot = np.array(d["edges"]), np.array(d["counts"], float)
    fig, ax = plt.subplots(figsize=(12, 6), facecolor=CREAM)
    ax.set_facecolor(CREAM)
    mid = (edges[:-1] + edges[1:]) / 2
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("t", ["#CFE0EE", GREEN])
    ax.bar(mid, tot, width=np.diff(edges), color=[cmap((m - 0.27) / 0.46) for m in mid], edgecolor=CREAM, linewidth=0.4)
    ax.set_yscale("log")
    ymax = tot.max() * 1.6
    ax.set_ylim(max(tot[tot > 0].min() * 0.5, 1), ymax)
    ax.set_xlim(0.255, 0.745)
    ax.annotate("", xy=(d["min"], 1.10), xytext=(d["max"], 1.10), xycoords=ax.get_xaxis_transform(),
                textcoords=ax.get_xaxis_transform(), arrowprops=dict(arrowstyle="<->", color=WARM, lw=2),
                annotation_clip=False)
    ax.text(0.50, 1.13, f"every teacher output lies between {d['min']:.2f} and {d['max']:.2f}",
            transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=15, color=WARM, fontweight="bold",
            clip_on=False)
    ax.text(0.285, 0.92, "background", transform=ax.get_xaxis_transform(), ha="left", fontsize=14, color="#4C7FA5")
    ax.text(0.715, 0.92, "roof", transform=ax.get_xaxis_transform(), ha="right", fontsize=14, color=GREEN)
    ax.set_xlabel("Teacher roof probability (CrossEarth WHU-A2S, 8-way TTA): used as soft targets, no cut-off",
                  fontsize=14)
    ax.set_ylabel("Pixels (log scale)", fontsize=14)
    ax.tick_params(labelsize=12)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.85, bottom=0.13)
    save(fig, "teacher_hist_soft.png")


if __name__ == "__main__":
    if "--charts" in sys.argv:
        sota_bars(); failed_bars(); teacher_hist_soft(); sys.exit(0)
    # chart-only figures first, then image figures
    sota_bars()
    failed_bars()
    teacher_hist()
    shift_overlay()
    ground_scale("map67_3-2_002560_000000.png")
    chain_tile(os.environ.get("CHAIN_CROP", "map67_1-1_008192_002560.png"))
    edge_zoom()
    json.dump(RES, open(os.path.join(HERE, "results_v2.json"), "w"), indent=1, default=float)
    print(json.dumps(RES, indent=1, default=float))
