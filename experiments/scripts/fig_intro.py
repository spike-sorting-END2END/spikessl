"""
Figures 1 and 2 of the AAAI-27 NeuroAI short paper.
  Figure 1: the four-stage sorting pipeline; a brace under the representation stage lists the four classes of
            self-supervised objective we compare.
  Figure 2: (a) units recovered on simulation by a GMM given K and by HDBSCAN with K unknown, with the linear
            probe; (b) t-SNE of h (std-PCA 10, the input of HDBSCAN) for SimCLR (tau = 0.1) and VICReg-LV,
            seed 0, on the 20,000 evaluation spikes of the drifting simulation; grey: all spikes, colour: three
            randomly chosen units (>= 100 spikes).

  CUDA_VISIBLE_DEVICES=4 env -u LD_LIBRARY_PATH .venv/bin/python scripts/fig_intro.py
Output: aaai2027_neruoai_overleaf/Figures/fig{1,2}.pdf (+ stageA/analysis/fig{1,2}.png for preview)
"""
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, PathPatch
from matplotlib.path import Path as MPath

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    sys.path.insert(0, str(p))

RUNS = [("SimCLR, $\\tau$ = 0.1", "simclr_com_neuron_s0_cmp6"),
        ("VICReg-LV", "vicreg_com_neuron_s0_cmp6weak")]
# seed-0 linear probe (linear_probe.json, raw_random) and HDBSCAN units (fair_eval.json, default setting)
STATS = {"SimCLR, $\\tau$ = 0.1": (0.953, 2), "VICReg-LV": (0.971, 54)}
UNIT_COL = ["#E69F00", "#0072B2", "#009E73"]          # Okabe-Ito, colour-blind safe
UNIT_MK = ["o", "^", "s"]
INK, MUTED, GRID, ACCENT = "#222222", "#777777", "#C8C8C8", "#0072B2"

plt.rcParams.update({"font.size": 7, "font.family": "serif", "font.serif": ["Nimbus Roman", "Times", "Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "axes.linewidth": 0.5, "pdf.fonttype": 42})


def embeddings():
    import torch
    from spike_dataset import SpikeCache, EvalSpikeDataset
    from evaluate import collect_views, embed
    from train import load_encoder
    from exp_fair_eval import std_pca
    cache = SpikeCache(ROOT / "stageA" / "drifting")
    wf, xy, mask, lab = collect_views(EvalSpikeDataset(cache, origin="com"), max_n=20000)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    H = {}
    for name, run in RUNS:
        enc, _ = load_encoder(str(ROOT / "stageA" / "runs" / run / "encoder.pt"), dev)
        H[name] = std_pca(embed(enc, wf, xy, mask, dev))
    return H, lab["global_id"], wf


def stage_icon(ax, i, cx, cy, iw, ih, wave, rng):
    """icon of pipeline stage i inside the region [cx, cx + iw] x [cy, cy + ih]"""
    t = np.linspace(0, 1, 160)
    if i == 0:                        # filtered multichannel traces
        for k in range(3):
            ax.plot(cx + iw * t, cy + 0.15 + 0.3 * k + 0.08 * rng.standard_normal(160), lw=0.5, color=INK)
    elif i == 1:                      # one trace with detected spikes
        s = 0.06 * rng.standard_normal(160)
        for p in (30, 90, 135):
            s[p:p + 4] += np.array([-0.45, -0.25, 0.12, 0.05])
        ax.plot(cx + iw * t, cy + 0.55 + s, lw=0.5, color=INK)
        ax.plot([cx, cx + iw], [cy + 0.25] * 2, lw=0.4, ls=(0, (2, 2)), color=MUTED)
        for p in (30, 90, 135):
            ax.plot(cx + iw * t[p], cy + 0.05, marker="|", ms=4, mew=0.8, color=ACCENT)
    elif i == 2:                      # waveform on a few channels -> a point
        wv = wave / np.abs(wave).max()
        tt = np.linspace(0, 0.55 * iw, wv.shape[0])
        for k in range(wv.shape[1]):
            ax.plot(cx + tt, cy + 0.2 + 0.18 * k + 0.25 * wv[:, k], lw=0.5, color=INK)
        ax.annotate("", (cx + iw - 0.05, cy + 0.5), (cx + 0.65 * iw, cy + 0.5),
                    arrowprops=dict(arrowstyle="-|>", lw=0.5, color=ACCENT, mutation_scale=5))
        ax.plot(cx + iw - 0.02, cy + 0.5, "o", ms=3, color=ACCENT)
    else:                             # density clusters
        for c, (mx, my) in zip(UNIT_COL, [(0.25, 0.65), (0.55, 0.3), (0.8, 0.75)]):
            p = rng.normal([mx, my], [0.05, 0.08], (25, 2))
            ax.scatter(cx + iw * p[:, 0], cy + ih * p[:, 1], s=1.5, color=c, lw=0)


def box(ax, x, y, w, h, fc="white", ec=GRID, lw=0.6, r=0.15, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.02,rounding_size={r}", fc=fc, ec=ec, lw=lw, **kw))


def pill(ax, x, y, text, fc, tc, fs=5.9, h=0.36):
    w = 0.095 * len(text) * fs / 5.9 + 0.28
    box(ax, x, y, w, h, fc=fc, ec="none", r=0.17)
    ax.text(x + w / 2, y + h / 2 - 0.01, text, ha="center", va="center", fontsize=fs, color=tc)
    return x + w


def arrow(ax, p0, p1, color=MUTED, lw=0.6, ms=6):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color))


def panel_overview(ax, wave):
    """Figure 1 (two columns): the sorting pipeline (top) and what we vary and evaluate (bottom)."""
    W, H = 20.0, 7.0
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    rng = np.random.default_rng(1)
    LIGHT = "#EEF4FA"
    # ---------------- top row: the pipeline
    stages = [("Preprocess", "filter, whiten"), ("Detect", "threshold"),
              ("Represent", "spike $\\to h$"), ("Cluster", "$K$ unknown")]
    w, h0, y0, gap = 3.2, 1.75, 4.95, 1.4
    xs = [(W - 4 * w - 3 * gap) / 2 + i * (w + gap) for i in range(4)]
    for i, ((title, sub), x) in enumerate(zip(stages, xs)):
        ours = i == 2
        box(ax, x, y0, w, h0, fc=LIGHT if ours else "white", ec=ACCENT if ours else (ACCENT if i == 3 else GRID),
            lw=1.0 if ours else 0.6)
        ax.text(x + w / 2, y0 + h0 - 0.2, title, ha="center", va="top", fontsize=7.5, fontweight="bold",
                color=ACCENT if i >= 2 else INK)
        ax.text(x + w / 2, y0 - 0.12, sub, ha="center", va="top", fontsize=6.5, color=INK if i >= 2 else MUTED)
        if i < 3:
            arrow(ax, (x + w + 0.08, y0 + h0 / 2), (xs[i + 1] - 0.08, y0 + h0 / 2))
        stage_icon(ax, i, x + 0.5, y0 + 0.15, w - 1.0, 0.95, wave, rng)

    # ---------------- zoom wedges into the two bottom panels
    pl, pr, pt, pb = (0.15, 14.75), (15.1, 19.85), 4.15, 0.1
    yb = y0 - 0.55                                       # below the stage subtitles
    for (bx0, bx1), (qx0, qx1) in (((xs[2], xs[2] + w), pl), ((xs[3], xs[3] + w), pr)):
        ax.add_patch(plt.Polygon([(bx0, y0), (bx1, y0), (bx1, yb), (qx1, pt), (qx0, pt), (bx0, yb)], fc=LIGHT,
                                 ec="none", alpha=0.55, zorder=0))
        for bx, qx in ((bx0, qx0), (bx1, qx1)):
            ax.plot([bx, bx, qx], [y0, yb, pt], lw=0.5, ls=(0, (2, 2)), color=ACCENT, zorder=0)
    for qx0, qx1 in (pl, pr):
        box(ax, qx0, pb, qx1 - qx0, pt - pb, fc="white", ec=ACCENT, lw=0.8, r=0.2)
    ax.text(pl[0] + 0.3, pt - 0.22, "What we vary: the learned representation", ha="left", va="top",
            fontsize=7.5, fontweight="bold", color=ACCENT)
    ax.text(pr[0] + 0.3, pt - 0.22, "How we evaluate it", ha="left", va="top",
            fontsize=7.5, fontweight="bold", color=ACCENT)

    # ---------------- (A) views and augmentations
    hy = 3.3
    ax.text(2.35, hy, "Augmented views", ha="center", va="top", fontsize=6.8, fontweight="bold", color=INK)
    wv = wave / np.abs(wave).max()
    t0 = np.linspace(0, 0.85, wv.shape[0])
    for k in range(wv.shape[1]):
        ax.plot(0.55 + t0, 2.05 + 0.17 * k + 0.22 * wv[:, k], lw=0.5, color=INK)
    ax.text(0.97, 1.78, "spike", ha="center", va="top", fontsize=5.9, color=MUTED)
    arrow(ax, (1.55, 2.3), (2.05, 2.3), ms=5)
    for j, (dy, sc) in enumerate(((2.75, 1.0), (2.28, 0.8), (1.81, 1.15))):
        v = wv * sc + 0.08 * rng.standard_normal(wv.shape)
        sh = [0, 1, -1][j]
        for k in range(wv.shape[1] - 1):
            kk = min(max(k + sh, 0), wv.shape[1] - 1)
            ax.plot(2.25 + 1.1 * np.linspace(0, 1, len(v)), dy + 0.1 * k - 0.1 + 0.15 * v[:, kk],
                    lw=0.45, color=INK, alpha=0.9)
    ax.text(2.8, 1.5, "2 global + 4 local views", ha="center", va="top", fontsize=5.9, color=MUTED)

    # ---------------- (B) shared encoder: probe channels around the neuron -> channel tokens -> Transformer -> h
    ox = 0.4                                             # horizontal offset of the block
    arrow(ax, (4.5, 2.0), (4.8 + ox, 2.0), ms=5)
    ax.text(7.0 + ox, hy, "Shared encoder", ha="center", va="top", fontsize=6.8, fontweight="bold", color=INK)
    # probe: two columns of channels, the neuron (star) and the coordinates of each channel relative to it
    chx, chy = np.array([5.0, 5.38]) + ox, np.linspace(0.95, 2.95, 8)
    gx, gy = np.meshgrid(chx, chy)
    ax.scatter(gx, gy, s=7, marker="s", color="#CFCFCF", lw=0, zorder=2)
    nx, ny = 5.2 + ox, 1.98
    used = [(chx[0], chy[4]), (chx[1], chy[4]), (chx[0], chy[3]), (chx[1], chy[3])]   # channels nearest the neuron
    ax.scatter(*zip(*used), s=7, marker="s", color=ACCENT, lw=0, zorder=3)
    ax.plot(nx, ny, marker="*", ms=6, color=INK, zorder=4)
    ax.annotate("", xy=(chx[1], chy[4]), xytext=(nx, ny),
                arrowprops=dict(arrowstyle="-|>", lw=0.5, color=INK, mutation_scale=3.5), zorder=4)
    # arXiv re-render (larger text): move the label left so it clears "waveform (CNN)"
    ax.text(5.05 + ox - (0.3 if os.environ.get("ARXIV_FIG") else 0), 0.78, "neuron-centred\ncoordinates",
            ha="center", va="top", fontsize=5.5, color=MUTED,
            linespacing=1.0)
    # tokens: [CLS] + one token per channel = waveform (shared CNN) + Fourier position code
    tx, tw, th = 6.0 + ox, 1.0, 0.34
    tys = [2.62, 2.12, 1.70, 1.28, 0.86]
    box(ax, tx, tys[0], tw, th, fc=ACCENT, ec="none", r=0.06)
    ax.text(tx + tw / 2, tys[0] + th / 2, "[CLS]", ha="center", va="center", fontsize=5.6, color="white")
    wv = wave / np.abs(wave).max()
    for k, ty in enumerate(tys[1:]):
        box(ax, tx, ty, tw, th, fc="white", ec=ACCENT, lw=0.45, r=0.06)
        tt = np.linspace(0, 0.6 * tw, wv.shape[0])
        ax.plot(tx + 0.06 + tt, ty + th * 0.6 + 0.13 * wv[:, k % wv.shape[1]], lw=0.45, color=INK)
        ax.add_patch(plt.Rectangle((tx + 0.74 * tw, ty + 0.06), 0.2 * tw, th - 0.12, fc="#9CC3E3", ec="none"))
        ux, uy = used[k]
        ax.plot([ux + 0.07, tx - 0.03], [uy, ty + th / 2], lw=0.35, color="#9CC3E3", zorder=1)
    ax.text(tx + tw / 2 + 0.05, 0.75, "waveform (CNN)\n+ position", ha="center", va="top", fontsize=5.5,
            color=MUTED, linespacing=1.0)
    # Transformer over all tokens, h = output at [CLS]
    bx0, bx1 = 7.3 + ox, 8.3 + ox
    box(ax, bx0, tys[-1], bx1 - bx0, tys[0] + th - tys[-1], fc=LIGHT, ec=ACCENT, lw=0.6, r=0.1)
    ax.text((bx0 + bx1) / 2, (tys[-1] + tys[0] + th) / 2, "Trans-\nformer", ha="center", va="center",
            fontsize=6.3, color=INK, linespacing=1.0)
    for ty in tys:
        arrow(ax, (tx + tw + 0.04, ty + th / 2), (bx0 - 0.03, ty + th / 2), lw=0.45, ms=3.5)
    yh = tys[0] + th / 2
    arrow(ax, (bx1 + 0.03, yh), (8.75 + ox, yh), ms=4.5)
    ax.plot(8.88 + ox, yh, "o", ms=3.5, color=ACCENT)
    ax.text(8.88 + ox, yh - 0.2, "$h$", ha="center", va="top", fontsize=7, color=ACCENT)

    # ---------------- (C) objectives
    arrow(ax, (9.05 + ox, yh), (10.55, yh), ms=4.5)
    ax.text(12.6, hy, "Objective (only this changes)", ha="center", va="top", fontsize=6.8, fontweight="bold",
            color=INK)
    objs = [("SimCLR", icon_contrastive), ("DINO", icon_distill), ("VICReg", icon_covariance),
            ("LeJEPA", icon_gaussian)]
    cw, ch = 1.88, 1.18
    for k, (name, icon) in enumerate(objs):
        cx0 = 10.7 + (k % 2) * (cw + 0.18); cy0 = 1.72 - (k // 2) * (ch + 0.15)
        box(ax, cx0, cy0, cw, ch, fc="#F5F8FB", ec=GRID, lw=0.5, r=0.12)
        icon(ax, cx0 + cw / 2, cy0 + 0.8, rng)
        ax.text(cx0 + cw / 2, cy0 + 0.1, name, ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=INK)

    # ---------------- evaluation ladder
    rows = [("linear probe", "decodable?"), ("kNN", ""), ("GMM, $K$ given", "separable?"),
            ("HDBSCAN, $K$ unknown", "clusterable?")]
    for k, (name, q) in enumerate(rows):
        yy = 2.95 - k * 0.68
        last = k == 3
        box(ax, 15.45, yy, 3.3, 0.5, fc=ACCENT if last else "#F3F3F3", ec="none", r=0.12)
        ax.text(15.65, yy + 0.25, name, ha="left", va="center", fontsize=6.3, color="white" if last else INK,
                fontweight="bold" if last else "normal")
    ax.annotate("", xy=(19.45, 0.95), xytext=(19.45, 3.4),
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color=MUTED, mutation_scale=5))
    ax.text(19.3, 2.2, "closer to sorting", ha="right", va="center", fontsize=5.6, color=MUTED, rotation=90)
    ax.text(15.45, 0.5, "+ spike location at clustering time", ha="left", va="center", fontsize=5.9,
            color=INK)


def icon_contrastive(ax, cx, cy, rng):
    """an anchor pushing every other sample away"""
    ax.plot(cx, cy, "o", ms=2.6, color=ACCENT, zorder=3)
    for a in np.linspace(0, 2 * np.pi, 7)[:-1] + 0.3:
        d = np.array([np.cos(a), np.sin(a) * 0.9])
        ax.annotate("", xy=(cx + 0.3 * d[0], cy + 0.24 * d[1]),
                    xytext=(cx + 0.1 * d[0], cy + 0.08 * d[1]),
                    arrowprops=dict(arrowstyle="-|>", lw=0.45, color=MUTED, mutation_scale=3.5))
        ax.plot(cx + 0.4 * d[0], cy + 0.31 * d[1], "o", ms=1.6, color=INK)


def icon_distill(ax, cx, cy, rng):
    """student matches the teacher's prototype distribution"""
    pt = np.array([0.15, 0.6, 0.25, 0.1]); ps = np.array([0.2, 0.5, 0.2, 0.1])
    for off, p, c in ((-0.42, ps, INK), (0.18, pt, ACCENT)):
        for k, v in enumerate(p):
            ax.add_patch(plt.Rectangle((cx + off + k * 0.07, cy - 0.25), 0.055, 0.7 * v, fc=c, ec="none"))
    ax.annotate("", xy=(cx - 0.1, cy - 0.05), xytext=(cx + 0.14, cy - 0.05),
                arrowprops=dict(arrowstyle="-|>", lw=0.45, color=MUTED, mutation_scale=3.5))


def icon_covariance(ax, cx, cy, rng):
    """unit variance along decorrelated axes"""
    p = rng.normal(0, 1, (40, 2))
    ax.scatter(cx + 0.16 * p[:, 0], cy + 0.1 * p[:, 1], s=0.8, color=INK, lw=0)
    for d in ((1, 0), (0, 1)):
        ax.annotate("", xy=(cx + 0.45 * d[0], cy + 0.3 * d[1]), xytext=(cx - 0.45 * d[0], cy - 0.3 * d[1]),
                    arrowprops=dict(arrowstyle="<|-|>", lw=0.5, color=ACCENT, mutation_scale=3.5))


def icon_gaussian(ax, cx, cy, rng):
    """a random 1-D projection matched to N(0, 1)"""
    edges = np.linspace(-2.4, 2.4, 9)
    hist = np.exp(-((edges[:-1] + edges[1:]) / 2) ** 2 / 2) * (1 + 0.25 * rng.standard_normal(8))
    sx, sy = 0.19, 0.5
    for e0, v in zip(edges[:-1], hist):
        ax.add_patch(plt.Rectangle((cx + sx * e0, cy - 0.25), sx * 0.55, 0.85 * sy * v, fc=INK, ec="none", alpha=0.85))
    t = np.linspace(-2.5, 2.5, 80)
    ax.plot(cx + sx * t + sx * 0.27, cy - 0.25 + 0.85 * sy * np.exp(-t ** 2 / 2), lw=0.6, color=ACCENT)


def brace(ax, x0, x1, xt, y, h, r=0.35):
    """Horizontal curly brace from x0 to x1 with its tip at (xt, y + h), pointing up."""
    m = y + h / 2
    v = [(x0, y), (x0, m), (x0 + r, m), (xt - r, m), (xt, m), (xt, y + h),
         (xt, m), (xt + r, m), (x1 - r, m), (x1, m), (x1, y)]
    c = [MPath.MOVETO, MPath.CURVE3, MPath.CURVE3, MPath.LINETO, MPath.CURVE3, MPath.CURVE3,
         MPath.CURVE3, MPath.CURVE3, MPath.LINETO, MPath.CURVE3, MPath.CURVE3]
    ax.add_patch(PathPatch(MPath(v, c), fc="none", ec=ACCENT, lw=0.6, capstyle="round", joinstyle="round"))


# Units recovered on simulation (accuracy >= 0.8; mean over 3-5 seeds), as in the paper's main results table
# (stageA/analysis/fair_eval.json via scripts/summarise_configs.py): GMM with the true K, HDBSCAN with K unknown.
DUMBBELL = [("SimCLR, $\\tau$ = 0.1", "simclr", 48.8, 2.6), ("SimCLR, $\\tau$ = 0.5", "simclr-tau0.5", 59.3, 32.3),
            ("DINO", "dino", 51.4, 33.0), ("LeJEPA", "lejepa", 59.4, 36.0), ("VICReg", "vicreg", 59.2, 43.4),
            ("VICReg-LV", "vicreg-weak", 59.2, 52.8)]


def panel_dumbbell(ax):
    import json
    lp = json.loads((ROOT / "stageA" / "analysis" / "linear_probe.json").read_text())
    for i, (name, key, gmm, hdb) in enumerate(DUMBBELL):
        acc = np.mean([lp[f"{key}_s{s}"]["raw_random"] for s in range(3)])
        ax.plot([hdb, gmm], [i, i], lw=1.0, color=GRID, zorder=1)
        ax.scatter([gmm], [i], s=16, facecolor="white", edgecolor=INK, lw=0.7, zorder=2)
        ax.scatter([hdb], [i], s=16, color=ACCENT, lw=0, zorder=3)
        ax.text(68, i, f"{acc:.3f}", va="center", ha="left", fontsize=6.3, color=MUTED)
    ax.text(68, len(DUMBBELL) - 0.35, "probe", va="bottom", ha="left", fontsize=6.3, color=MUTED)
    ax.set_yticks(range(len(DUMBBELL)), [d[0] for d in DUMBBELL])
    ax.set_xlim(0, 65); ax.set_ylim(-0.6, len(DUMBBELL) - 0.4)
    ax.set_xlabel("units recovered (of 100)", labelpad=1)
    ax.tick_params(length=2, width=0.5, labelsize=6.3, pad=1.5)
    ax.grid(axis="x", lw=0.3, color="#E6E6E6"); ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.scatter([], [], s=16, facecolor="white", edgecolor=INK, lw=0.7, label="GMM, $K$ given")
    ax.scatter([], [], s=16, color=ACCENT, lw=0, label="HDBSCAN, $K$ unknown")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.22, 1.0), ncol=2, frameon=False, fontsize=6.3,
              handletextpad=0.2, columnspacing=1.0, borderaxespad=0.2)


def main():
    from sklearn.decomposition import PCA  # noqa: F401  (std_pca dependency)
    from sklearn.manifold import TSNE
    H, y, wf = embeddings()
    rng = np.random.default_rng(0)
    units, counts = np.unique(y, return_counts=True)
    hl = rng.choice(units[counts >= 100], 3, replace=False)
    sub = rng.choice(len(y), 6000, replace=False)
    sub = np.unique(np.r_[sub, np.where(np.isin(y, hl))[0]])
    # representative waveform for the icon: a spike of unit A, 4 channels around the peak
    i0 = np.where(y == hl[0])[0][0]
    w0 = np.asarray(wf[i0])
    w0 = w0.reshape(-1, w0.shape[-1]) if w0.ndim > 2 else w0
    if w0.shape[0] < w0.shape[1]:
        w0 = w0.T                                       # -> time x channels
    pk = np.argsort(np.abs(w0).max(0))[::-1][:4]
    wave = w0[:, np.sort(pk)]

    fig = plt.figure(figsize=(7.0, 2.45))
    panel_overview(fig.add_axes([0.0, 0.0, 1.0, 1.0]), wave)
    fig.savefig(ROOT / "figures" / "fig1.pdf")
    fig.savefig(ROOT / "stageA" / "analysis" / "fig1.png", dpi=300)
    plt.close(fig)

    fig = plt.figure(figsize=(3.3, 1.95))
    for j, (name, _) in enumerate(RUNS):
        ax = fig.add_axes([0.02 + j * 0.495, 0.01, 0.47, 0.80])
        e = TSNE(2, init="pca", random_state=0, perplexity=40).fit_transform(H[name][sub])
        ax.scatter(e[:, 0], e[:, 1], s=0.6, color=GRID, lw=0, rasterized=True)
        for c, mk, u in zip(UNIT_COL, UNIT_MK, hl):
            q = y[sub] == u
            ax.scatter(e[q, 0], e[q, 1], s=4, marker=mk, color=c, edgecolor="white", lw=0.2, rasterized=True)
        pr, nu = STATS[name]
        ax.set_title(f"{name}\nlinear probe {pr:.3f} · HDBSCAN {nu} units", fontsize=6.5, pad=2)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    out = ROOT / "figures" / "fig2.pdf"
    fig.savefig(out, dpi=400)
    fig.savefig(ROOT / "stageA" / "analysis" / "fig2.png", dpi=300)
    print("units", hl.tolist(), "->", out)


if __name__ == "__main__":
    main()
