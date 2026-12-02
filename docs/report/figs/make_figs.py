"""Presentation figures for the BTP deck. Run: python docs/report/figs/make_figs.py
Numbers come from the repo files named in FIGS_NOTES.md. Predictions are NOT drawn (not present locally)."""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
CREAM, GREEN, INK, GREY, WARM = "#F3ECDC", "#1E7450", "#1F2A24", "#8A8F8B", "#C8742B"
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.edgecolor": GREY, "hatch.linewidth": 1.0,
})


def save(fig, name):
    fig.savefig(os.path.join(HERE, name), dpi=200, facecolor=CREAM, transparent=False)
    plt.close(fig)


def base(figsize=(12, 6)):
    fig, ax = plt.subplots(figsize=figsize, facecolor=CREAM)
    ax.set_facecolor(CREAM)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return fig, ax


# ---------------------------------------------------------------- 1 progression
def progression():
    # (label, value, ci or None, kind)   kind: base | ref | ours
    g1 = [("AIRS source model, no adaptation", 0.154, None, "hatch"),
          ("Best annotation-free arm", 0.317, None, "hatch")]
    g2 = [("Open Buildings masks", 0.499, None, "grey"),
          ("CrossEarth zero-shot", 0.677, (0.650, 0.704), "green"),
          ("ResNet34 on shifted Open Buildings labels", 0.706, None, "green"),
          ("Self-trained CrossEarth (ours)", 0.717, (0.689, 0.745), "ours")]
    fig, ax = base()
    y, ys, labels = 0.0, [], []
    heads = []
    for head, grp in (("Our baseline runs: all 152 crops, fixed 0.5 threshold", g1),
                      ("Test half (76 crops): threshold chosen on calib half", g2)):
        heads.append((y, head))
        y += 0.9
        for lab, v, ci, kind in grp:
            col = {"hatch": GREY, "grey": GREY, "green": GREEN, "ours": WARM}[kind]
            ax.barh(y, v, height=0.62, color=CREAM if kind == "hatch" else col,
                    edgecolor=col, linewidth=1.4, hatch="////" if kind == "hatch" else None, zorder=2)
            end = v
            if ci:
                ax.errorbar(v, y, xerr=[[v - ci[0]], [ci[1] - v]], color=INK, capsize=4, lw=1.2, zorder=3)
                end = ci[1]
            txt = f"{v:.3f}"
            ax.text(end + 0.012, y, txt, va="center", ha="left", fontsize=17, fontweight="bold",
                    color=WARM if kind == "ours" else INK)
            ys.append(y)
            labels.append(lab)
            y += 0.85
        y += 0.55
    ax.set_ylim(y - 0.5, -0.5)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=15)
    for yy, h in heads:
        ax.text(0.0, yy - 0.05, h, fontsize=13.5, color=GREEN, fontweight="bold", va="bottom", ha="left",
                transform=ax.get_yaxis_transform() if False else ax.transData)
    ax.set_xlim(0, 0.86)
    ax.set_xlabel("IoU on Jaipur hand-labelled roofs", fontsize=14)
    ax.tick_params(axis="x", labelsize=13)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GREY, alpha=0.25, zorder=0)
    fig.text(0.97, 0.015, "Thin bars: 95% bootstrap CI over crops. Ours is a single run.",
             fontsize=11, color=GREY, ha="right", va="bottom")
    fig.subplots_adjust(left=0.36, right=0.97, top=0.97, bottom=0.16)
    save(fig, "progression.png")


# ------------------------------------------------------ 2 energy sensitivity
def energy():
    CAL, TEST = 5.29, 5.98   # GWp at k=0.60, calib-half / test-half area bias (repo)
    TW = (8.2, 9.3)          # TWh/yr at k=0.60 (repo)
    rows = []                # (k, lo, hi, twh_lo, twh_hi, note)
    for k, lo, hi, tl, th in [(0.60, 5.29, 5.98, 8.2, 9.3), (0.50, 4.41, 4.98, 6.8, 7.7),
                               (0.33, 2.91, 3.29, 4.5, 5.1)]:
        rows.append((k, lo, hi, tl, th))
    s = 0.30 / 0.60          # capacity and energy are linear in k_usable
    rows.append((0.30, CAL * s, TEST * s, TW[0] * s, TW[1] * s))
    notes = {0.60: "current assumption", 0.30: "only verified Indian source (Bhopal)"}
    fig, ax = base()
    for i, (k, lo, hi, tl, th) in enumerate(rows):
        col = WARM if k == 0.60 else GREEN
        ax.barh(i, hi - lo, left=lo, height=0.5, color=col, zorder=2)
        ax.text(lo - 0.08, i, f"{lo:.2f}", ha="right", va="center", fontsize=15)
        ax.text(hi + 0.08, i, f"{hi:.2f}", ha="left", va="center", fontsize=15)
        ax.text(7.35, i, f"{tl:.1f} to {th:.1f}", ha="left", va="center", fontsize=15, color=INK)
        if k in notes:
            ax.text((lo + hi) / 2, i - 0.42, notes[k], ha="center", va="bottom", fontsize=12.5,
                    color=WARM if k == 0.60 else GREEN, fontweight="bold")
    ax.text(7.35, -0.78, "TWh per year", fontsize=12.5, color=GREY, ha="left", va="bottom")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"k_usable = {r[0]:.2f}" for r in rows], fontsize=15)
    ax.set_ylim(len(rows) - 0.4, -1.0)
    ax.set_xlim(0, 9.4)
    ax.set_xticks(range(0, 8))
    ax.set_xlabel("Rooftop solar capacity, GWp (left edge: calib-half area bias, right edge: test-half)", fontsize=13)
    ax.tick_params(axis="x", labelsize=13)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GREY, alpha=0.25, zorder=0)
    fig.subplots_adjust(left=0.15, right=0.97, top=0.95, bottom=0.13)
    save(fig, "energy_sensitivity.png")


# ---------------------------------------------------------------- 3 edge band
def edge_band():
    n = [0, 1, 2, 3]
    v = [0.706, 0.736, 0.759, 0.776]
    fig, ax = base()
    ax.plot(n, v, color=GREEN, lw=2.6, zorder=2)
    ax.scatter(n, v, s=150, color=GREEN, zorder=3)
    ax.scatter([0], [v[0]], s=150, color=WARM, zorder=4)
    for x, y in zip(n, v):
        ax.text(x, y + 0.006, f"{y:.3f}", ha="center", va="bottom", fontsize=18, fontweight="bold",
                color=WARM if x == 0 else INK)
    ax.set_xticks(n)
    ax.set_xticklabels(["0 (as scored)", "1 px", "2 px", "3 px (about 80 cm)"], fontsize=14)
    ax.set_xlabel("Band ignored around each hand-drawn roof edge", fontsize=14)
    ax.set_ylabel("IoU of the 0.706 model", fontsize=14)
    ax.set_ylim(0.68, 0.80)
    ax.set_xlim(-0.35, 3.35)
    ax.tick_params(axis="y", labelsize=13)
    ax.grid(axis="y", color=GREY, alpha=0.25, zorder=0)
    ax.text(0.0, 0.7905, "93% of wrong pixels lie on roof boundaries", fontsize=16, color=GREEN,
            fontweight="bold", ha="left", va="top")
    fig.subplots_adjust(left=0.09, right=0.97, top=0.96, bottom=0.14)
    save(fig, "edge_band.png")


# ---------------------------------------------------------------- 4 qualitative
CROPS = [("Dense", "khushi", "map67_3-2_002560_000000.png"),
         ("Large flat roofs", "priyal", "map67_3-3_001024_009728.png"),
         ("Clutter and vegetation", "khushi", "map67_2-3_012288_003584.png"),
         ("Easy", "priyal", "map67_1-1_008192_002560.png")]


BLUE = "#2F6FA8"


def qualitative():
    """4th column = self-trained CrossEarth (+8-way TTA, threshold 0.50), thresholded masks saved in pred/
    from the DGX file diagnostics/hand_labels/crossearth_selftrain_r1_probs.npz (row order = data/hand_r12b2/index.csv;
    recomputed pooled IoU 0.7174 on the 76 test crops, matching the repo's 0.717)."""
    fig, axes = plt.subplots(4, 4, figsize=(12, 12), facecolor=CREAM,
                             gridspec_kw=dict(wspace=0.02, hspace=0.02))
    heads = ["Image", "Hand label", "Open Buildings", "Ours (self-trained)"]
    ious = []
    for r, (tag, grp, name) in enumerate(CROPS):
        d = os.path.join(ROOT, "labelling", "r12_batch2", grp)
        img = np.asarray(Image.open(os.path.join(d, "images", name)).convert("RGB"))
        gt = np.asarray(Image.open(os.path.join(d, "labels", name)).convert("L")) > 127
        ob = np.asarray(Image.open(os.path.join(d, "openbuildings_reference", name)).convert("L")) > 127
        pr = np.asarray(Image.open(os.path.join(HERE, "pred", name)).convert("L")) > 127
        iou_ob = (gt & ob).sum() / max((gt | ob).sum(), 1)
        iou_pr = (gt & pr).sum() / max((gt | pr).sum(), 1)
        ious.append((tag, name, iou_ob, iou_pr))
        colours = {"gt": GREEN, "ob": WARM, "pr": BLUE}
        for c, panel in enumerate(["img", "gt", "ob", "pr"]):
            ax = axes[r, c]
            ax.imshow(img)
            if panel != "img":
                m = {"gt": gt, "ob": ob, "pr": pr}[panel]
                ov = np.zeros(img.shape[:2] + (4,))
                ov[m] = matplotlib.colors.to_rgba(colours[panel], 0.55)
                ax.imshow(ov)
                ax.contour(m.astype(float), levels=[0.5], colors=[colours[panel]], linewidths=0.6)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_edgecolor(GREY); s.set_linewidth(0.6)
            if r == 0:
                ax.set_title(heads[c], fontsize=15, color=INK, pad=6)
            if c == 0:
                ax.set_ylabel(tag, fontsize=14, color=INK)
            if panel in ("ob", "pr"):
                ax.text(0.97, 0.03, f"IoU {iou_ob if panel == 'ob' else iou_pr:.2f}", transform=ax.transAxes,
                        ha="right", va="bottom", fontsize=14, fontweight="bold", color=INK,
                        bbox=dict(boxstyle="round,pad=0.25", fc=CREAM, ec="none", alpha=0.92))
    fig.subplots_adjust(left=0.05, right=0.99, top=0.965, bottom=0.01)
    save(fig, "qualitative.png")
    return ious


# ---------------------------------------------------------------- 4b qualitative v2 (2026-11-25)
# Rebuilt because two v1 crops (Dense, Clutter) were marked "remove" in Sirjan's label review.
# Selection rule (not by score): for each density bin in data/hand_r12b2/index.csv, the TEST-half crop marked
# "keep" in handreview_sirjan_2026-11-24.json whose self-trained CrossEarth IoU is closest to that bin's median
# (median over keep crops in the bin). Masks: threshold 0.50 on the +TTA probs, exported from the DGX files
# crossearth_selftrain_r1_probs.npz and data/cache_ce/crossearth_whu_a2s_c0_probs.npz (row order verified:
# pooled test IoU 0.7174 / 0.677, matching the deck). Files in qual_v2/{img,gt,ours,zs}/.
CROPS_V2 = [("Very dense", "map67_3-3_010240_003584"),
            ("Dense", "map67_2-2_011264_001536"),
            ("Moderate", "map67_4-1_006656_009728"),
            ("Sparse", "map67_4-3_006144_004096")]


def qualitative_v2():
    q = os.path.join(HERE, "qual_v2")
    fig, axes = plt.subplots(4, 4, figsize=(12, 12), facecolor=CREAM,
                             gridspec_kw=dict(wspace=0.02, hspace=0.02))
    heads = ["Image", "Hand label", "CrossEarth zero-shot", "Ours (self-trained)"]
    colours = {"gt": GREEN, "zs": WARM, "pr": BLUE}
    out = []
    for r, (tag, name) in enumerate(CROPS_V2):
        load = lambda sub: np.asarray(Image.open(os.path.join(q, sub, name + ".png")).convert("L")) > 127
        img = np.asarray(Image.open(os.path.join(q, "img", name + ".png")).convert("RGB"))
        gt, zs, pr = load("gt"), load("zs"), load("ours")
        iou = {k: (gt & m).sum() / max((gt | m).sum(), 1) for k, m in (("zs", zs), ("pr", pr))}
        out.append((tag, name, round(float(iou["zs"]), 3), round(float(iou["pr"]), 3)))
        for c, panel in enumerate(["img", "gt", "zs", "pr"]):
            ax = axes[r, c]
            ax.imshow(img)
            if panel != "img":
                m = {"gt": gt, "zs": zs, "pr": pr}[panel]
                ov = np.zeros(img.shape[:2] + (4,))
                ov[m] = matplotlib.colors.to_rgba(colours[panel], 0.55)
                ax.imshow(ov)
                ax.contour(m.astype(float), levels=[0.5], colors=[colours[panel]], linewidths=0.6)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_edgecolor(GREY); s.set_linewidth(0.6)
            if r == 0:
                ax.set_title(heads[c], fontsize=15, color=INK, pad=6)
            if c == 0:
                ax.set_ylabel(tag, fontsize=14, color=INK)
            if panel in ("zs", "pr"):
                ax.text(0.97, 0.03, f"IoU {iou[panel]:.2f}", transform=ax.transAxes,
                        ha="right", va="bottom", fontsize=14, fontweight="bold", color=INK,
                        bbox=dict(boxstyle="round,pad=0.25", fc=CREAM, ec="none", alpha=0.92))
    fig.subplots_adjust(left=0.05, right=0.99, top=0.965, bottom=0.01)
    save(fig, "qualitative_v2.png")
    return out


# ------------------------------------------------- 5 student-story figures (2026-11-25, final model = student)
# Crop picks and masks: qual_st/ (made on the DGX by qual_st/qual_student_dgx.py). Rule: per density bin, test-half
# crops marked keep, the one whose STUDENT IoU is closest to the bin median. Student = seed 0, 8-way TTA, thr 0.55
# (its calib-half choice on the 166 set, same as the city run). Zero-shot = CrossEarth WHU-A2S +TTA, thr 0.50.
def _crops_st():
    import json
    return json.load(open(os.path.join(HERE, "qual_st", "picks.json")))


def qualitative_student():
    q = os.path.join(HERE, "qual_st")
    fig, axes = plt.subplots(4, 4, figsize=(12, 12), facecolor=CREAM, gridspec_kw=dict(wspace=0.02, hspace=0.02))
    heads = ["Image", "Hand label", "CrossEarth zero-shot", "Student (ours)"]
    colours = {"gt": GREEN, "zs": WARM, "st": BLUE}
    out = []
    for r, p in enumerate(_crops_st()):
        name = p["name"]
        load = lambda sub: np.asarray(Image.open(os.path.join(q, sub, name + ".png")).convert("L")) > 127
        img = np.asarray(Image.open(os.path.join(q, "img", name + ".png")).convert("RGB"))
        m = {"gt": load("gt"), "zs": load("zs"), "st": load("st")}
        iou = {k: (m["gt"] & m[k]).sum() / max((m["gt"] | m[k]).sum(), 1) for k in ("zs", "st")}
        out.append((p["tag"], name, round(float(iou["zs"]), 3), round(float(iou["st"]), 3)))
        for c, panel in enumerate(["img", "gt", "zs", "st"]):
            ax = axes[r, c]
            ax.imshow(img)
            if panel != "img":
                ov = np.zeros(img.shape[:2] + (4,))
                ov[m[panel]] = matplotlib.colors.to_rgba(colours[panel], 0.55)
                ax.imshow(ov)
                ax.contour(m[panel].astype(float), levels=[0.5], colors=[colours[panel]], linewidths=0.6)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_edgecolor(GREY); s.set_linewidth(0.6)
            if r == 0:
                ax.set_title(heads[c], fontsize=15, color=INK, pad=6)
            if c == 0:
                ax.set_ylabel(p["tag"], fontsize=14, color=INK)
            if panel in ("zs", "st"):
                ax.text(0.97, 0.03, f"IoU {iou[panel]:.2f}", transform=ax.transAxes, ha="right", va="bottom",
                        fontsize=14, fontweight="bold", color=INK,
                        bbox=dict(boxstyle="round,pad=0.25", fc=CREAM, ec="none", alpha=0.92))
    fig.subplots_adjust(left=0.05, right=0.99, top=0.965, bottom=0.01)
    save(fig, "qualitative_student.png")
    return out


def teacher_student():
    """Slide 12: one test-half crop -> teacher soft map -> student prediction (hand label as outline)."""
    q = os.path.join(HERE, "qual_st")
    p = _crops_st()[0]
    name = p["name"]
    img = np.asarray(Image.open(os.path.join(q, "img", name + ".png")).convert("RGB"))
    soft = np.asarray(Image.open(os.path.join(q, "soft", name + ".png")).convert("L")) / 255.0
    gt = np.asarray(Image.open(os.path.join(q, "gt", name + ".png")).convert("L")) > 127
    st = np.asarray(Image.open(os.path.join(q, "st", name + ".png")).convert("L")) > 127
    iou = (gt & st).sum() / max((gt | st).sum(), 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), facecolor=CREAM, gridspec_kw=dict(wspace=0.08))
    axes[0].imshow(img)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("t", [CREAM, GREEN])
    im = axes[1].imshow(soft, cmap=cmap, vmin=0.27, vmax=0.73)
    axes[2].imshow(img)
    ov = np.zeros(img.shape[:2] + (4,)); ov[st] = matplotlib.colors.to_rgba(BLUE, 0.5)
    axes[2].imshow(ov)
    axes[2].contour(gt.astype(float), levels=[0.5], colors=[GREEN], linewidths=1.2)
    axes[2].text(0.97, 0.03, f"IoU {iou:.2f}", transform=axes[2].transAxes, ha="right", va="bottom", fontsize=15,
                 fontweight="bold", color=INK, bbox=dict(boxstyle="round,pad=0.25", fc=CREAM, ec="none", alpha=0.92))
    for ax, t in zip(axes, ["Jaipur crop (test half)", "Teacher soft map (CrossEarth, TTA)",
                            "Student prediction (blue), hand label (green line)"]):
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(t, fontsize=15, color=INK, pad=8)
    cb = fig.colorbar(im, ax=axes[1], orientation="horizontal", fraction=0.05, pad=0.04)
    cb.set_ticks([0.27, 0.5, 0.73]); cb.ax.tick_params(labelsize=12)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.04)
    save(fig, "teacher_student.png")
    return name, round(float(iou), 3)


def results_student():
    """Slide 18. Test half of the 166 reviewed crops (81 test, threshold from the 85 calib), no TTA; TTA in label.
    Sources: diagnostics/hand_labels/review_v2/{ce_a2s_best,students_tta_best}.json. Old protocol: all 152, thr 0.5."""
    g1 = [("AIRS source model, no adaptation", 0.154, None, "", "hatch"),
          ("Best annotation-free arm (from AIRS)", 0.317, None, "", "hatch")]
    g2 = [("CrossEarth zero-shot (teacher)", 0.655, (0.622, 0.684), "0.689 with TTA", "green"),
          ("Footprint route: ResNet-34 on shifted\nOpen Buildings (not portable)", 0.704, None, "0.714 with TTA", "grey"),
          ("Student, 3 seeds (ours, final)", 0.706, (0.701, 0.710), "0.708 with TTA", "ours")]
    fig, ax = base()
    y, ys, labels, heads = 0.0, [], [], []
    for head, grp in (("Older protocol: all 152 crops, fixed 0.5 threshold", g1),
                      ("Test half of 166 reviewed crops (81 crops), threshold from the calibration half", g2)):
        heads.append((y, head)); y += 0.9
        for lab, v, ci, tta, kind in grp:
            col = {"hatch": GREY, "grey": GREY, "green": GREEN, "ours": WARM}[kind]
            ax.barh(y, v, height=0.62, color=CREAM if kind == "hatch" else col, edgecolor=col, linewidth=1.4,
                    hatch="////" if kind == "hatch" else None, zorder=2)
            end = v
            if ci:
                ax.errorbar(v, y, xerr=[[v - ci[0]], [ci[1] - v]], color=INK, capsize=4, lw=1.2, zorder=3)
                end = ci[1]
            ax.text(end + 0.012, y, f"{v:.3f}", va="center", ha="left", fontsize=17, fontweight="bold",
                    color=WARM if kind == "ours" else INK)
            if tta:
                ax.text(end + 0.105, y, f"({tta})", va="center", ha="left", fontsize=12.5, color=GREY)
            ys.append(y); labels.append(lab); y += 0.85
        y += 0.55
    ax.set_ylim(y - 0.5, -0.5)
    ax.set_yticks(ys); ax.set_yticklabels(labels, fontsize=14.5)
    for yy, h in heads:
        ax.text(0.0, yy - 0.05, h, fontsize=13.5, color=GREEN, fontweight="bold", va="bottom", ha="left")
    ax.set_xlim(0, 0.98)
    ax.set_xlabel("IoU on Jaipur hand-labelled roofs", fontsize=14)
    ax.tick_params(axis="x", labelsize=13); ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GREY, alpha=0.25, zorder=0)
    fig.text(0.97, 0.015, "Teacher: 95% bootstrap CI over crops. Student: range over 3 seeds.",
             fontsize=11, color=GREY, ha="right", va="bottom")
    fig.subplots_adjust(left=0.33, right=0.97, top=0.97, bottom=0.16)
    save(fig, "results_student.png")


def energy_student():
    """Slide 20. Mean of 3 student seeds, 10 m2/kWp; experiments/2026-11-25-student-energy/results.json."""
    import json
    d = json.load(open(os.path.join(ROOT, "experiments", "2026-11-25-student-energy", "results.json")))["mean_of_seeds"]
    rows = [(k, *d[f"k{k:.2f}_m10"]["GWp"], *d[f"k{k:.2f}_m10"]["TWh"]) for k in (0.60, 0.50, 0.30)]
    notes = {0.50: "central case (assumed)", 0.30: "only verified Indian source (Bhopal)"}
    fig, ax = base()
    for i, (k, lo, hi, tl, th) in enumerate(rows):
        col = WARM if k == 0.50 else GREEN
        ax.barh(i, hi - lo, left=lo, height=0.5, color=col, zorder=2)
        ax.text(lo - 0.04, i, f"{lo:.2f}", ha="right", va="center", fontsize=15)
        ax.text(hi + 0.04, i, f"{hi:.2f}", ha="left", va="center", fontsize=15)
        ax.text(3.45, i, f"{tl:.1f} to {th:.1f}", ha="left", va="center", fontsize=15, color=INK)
        if k in notes:
            ax.text((lo + hi) / 2, i - 0.4, notes[k], ha="center", va="bottom", fontsize=12.5,
                    color=WARM if k == 0.50 else GREEN, fontweight="bold")
    ax.text(3.45, -0.72, "TWh per year", fontsize=12.5, color=GREY, ha="left", va="bottom")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"Usable share {r[0]:.2f}" for r in rows], fontsize=15)
    ax.set_ylim(len(rows) - 0.4, -1.0)
    ax.set_xlim(0, 4.1)
    ax.set_xticks([0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    ax.set_xlabel("Rooftop solar capacity, GWp (left edge: calibration-half area bias, right edge: test-half)",
                  fontsize=13)
    ax.tick_params(axis="x", labelsize=13); ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GREY, alpha=0.25, zorder=0)
    fig.subplots_adjust(left=0.17, right=0.97, top=0.95, bottom=0.13)
    save(fig, "energy_student.png")
    return rows


if __name__ == "__main__":
    import sys
    if "--student" in sys.argv:
        print(qualitative_student()); print(teacher_student()); results_student(); print(energy_student())
        sys.exit(0)
    if "--qual-v2" in sys.argv:
        for t in qualitative_v2():
            print("crop", t)
        sys.exit(0)
    progression()
    energy()
    edge_band()
    for t in qualitative():
        print("crop", t)
    print("done ->", HERE)
