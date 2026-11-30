"""
Concept figures v2 for the arXiv mechanism version (docs/workshop-arxiv-mechanism/figures/), redrawn from the
2026-11-28 sketches (kept unchanged as fig_concept_*.png) after checking them against our results:
  fig_v2_generative   generative model; location as identity AND nuisance; embedding cartoons that follow the
                      measured behaviour (contrastive spreads units, VICReg compact, SIGReg depends on lambda,
                      DINO shares prototypes), with the measured HDBSCAN units (100 simulated units)
  fig_v2_pipeline     encoder -> objectives -> h -> three evaluations; only HDBSCAN (+ location) recovers K
  fig_v2_theory_map   objectives -> geometry -> centroid vs density theory (with the evidence that they
                      diverge) -> what we can claim for unknown-K recovery
Numbers: workshop Table (tab:main), lambda sweep (paper_draft_v1), fair_eval.

  .venv/bin/python scripts/theory/fig_concepts.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "workshop-arxiv-mechanism" / "figures"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42})
UNIT = ["#0072B2", "#E69F00", "#009E73"]          # Okabe-Ito: three units, fixed order
INK, MUTED = "#1f2328", "#57606a"
FILL = dict(id=("#e8f5ec", "#2da44e"), nuis=("#fdf3e7", "#d4760a"), neutral=("#f2f3f5", "#6e7781"),
            obj=("#eef3fd", "#4f7fd9"), theory=("#e9f6f4", "#1a9b8a"), clus=("#fdf5ec", "#d4760a"),
            probe=("#f2f3f5", "#6e7781"), warn=("#fff8e5", "#bf8700"))


def box(ax, x, y, w, h, title=None, lines=(), kind="neutral", fs=9.5, lfs=8.3, bold=True, r=0.012):
    fc, ec = FILL[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=1.2))
    n = len(lines) + (1 if title else 0)
    ys = np.linspace(y + h * (1 - 1 / (n + 1)), y + h / (n + 1), n) if n > 1 else [y + h / 2]
    k = 0
    if title:
        ax.text(x + w / 2, ys[0], title, ha="center", va="center", fontsize=fs, color=INK,
                fontweight="bold" if bold else "normal")
        k = 1
    for ln in lines:
        ax.text(x + w / 2, ys[k], ln, ha="center", va="center", fontsize=lfs, color=MUTED)
        k += 1


def arrow(ax, x0, y0, x1, y1, color=MUTED, style="-|>", lw=1.1, ls="-"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle=style, color=color, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0))


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- 1. generative model
def cartoon(ax, x, y, w, h, kind, rng):
    """Embedding cartoon of three units (fixed colours) inside a panel."""
    cx, cy, s = x + w / 2, y + h / 2 - 0.05, min(w, h) * 0.30
    n = 14
    pts = []
    if kind == "contrastive":                      # units spread over the sphere, interleaved
        for k in range(3):
            a = rng.uniform(0, 2 * np.pi, n)
            r = s * (0.55 + 0.45 * rng.random(n))
            pts.append(np.c_[cx + r * np.cos(a), cy + r * np.sin(a)])
    elif kind in ("vicreg", "sigreg_small"):
        spread = 0.10 if kind == "vicreg" else 0.16
        cents = [(-0.6, 0.35), (0.6, 0.35), (0.0, -0.6)]
        for c in cents:
            pts.append(np.c_[cx + s * (c[0] + spread * rng.standard_normal(n)),
                             cy + s * (c[1] + spread * rng.standard_normal(n))])
    elif kind == "sigreg_large":                   # one isotropic Gaussian, units overlap
        for k in range(3):
            pts.append(np.c_[cx + s * 0.42 * rng.standard_normal(n), cy + s * 0.42 * rng.standard_normal(n)])
    elif kind == "dino":                           # two units share one prototype, one unit split in two
        for k, c in enumerate([(-0.45, 0.3), (-0.3, 0.45)]):
            pts.append(np.c_[cx + s * (c[0] + 0.14 * rng.standard_normal(n)), cy + s * (c[1] + 0.14 * rng.standard_normal(n))])
        half = n // 2
        p = np.r_[np.c_[s * (0.55 + 0.09 * rng.standard_normal(half)), s * (0.05 + 0.09 * rng.standard_normal(half))],
                  np.c_[s * (0.45 + 0.09 * rng.standard_normal(n - half)), s * (-0.65 + 0.09 * rng.standard_normal(n - half))]]
        pts.append(np.c_[cx + p[:, 0], cy + p[:, 1]])
    for k, p in enumerate(pts):
        ax.scatter(p[:, 0], p[:, 1], s=11, color=UNIT[k], edgecolor="white", linewidth=0.4, zorder=3)
    if kind == "dino":                             # prototype outlines
        for (px, py, rr) in [(-0.38, 0.38, 0.45), (0.55, 0.05, 0.28), (0.45, -0.65, 0.28)]:
            ax.add_patch(plt.Circle((cx + s * px, cy + s * py), s * rr, fill=False, ls="--", lw=0.8, ec=MUTED))


def fig_generative():
    W, H = 7.2, 5.2
    fig, ax = canvas(W, H)
    rng = np.random.default_rng(3)
    box(ax, 0.25, 4.05, 3.05, 0.95, "Identity factors", ["unit waveform template", "unit location on the probe"], "id")
    box(ax, 3.9, 4.05, 3.05, 0.95, "Nuisance factors",
        ["noise · amplitude · time jitter", "collisions · drift (moves the location)"], "nuis")
    # location: identity and nuisance
    ax.annotate("", xy=(3.92, 4.22), xytext=(3.28, 4.22),
                arrowprops=dict(arrowstyle="<|-|>", color=FILL["nuis"][1], lw=1.0, ls="--"))
    ax.text(3.6, 3.93, "location: identity (where)\nand nuisance (drift)", ha="center", va="top", fontsize=7.2,
            color=FILL["nuis"][1], style="italic")
    arrow(ax, 1.77, 4.05, 1.77, 3.62); arrow(ax, 5.42, 4.05, 5.42, 3.62)
    ax.plot([1.77, 5.42], [3.62, 3.62], color=MUTED, lw=1.1)
    arrow(ax, 3.6, 3.62, 3.6, 3.42)
    box(ax, 2.35, 2.95, 2.5, 0.47, r"spike  $x = T_k(r)\circ g + \varepsilon$", kind="neutral", fs=9.5, bold=False)
    ax.text(5.0, 3.18, "augmentations\nsample $g$", fontsize=7.2, color=MUTED, va="center")
    arrow(ax, 3.6, 2.95, 3.6, 2.75)
    box(ax, 2.35, 2.3, 2.5, 0.45, "Shared encoder  →  h", kind="neutral", fs=9.5)
    panels = [("Contrastive", r"(InfoNCE, $\tau$ = 0.1)", "contrastive", "2.6"),
              ("VICReg", "", "vicreg", "43.4"),
              ("SIGReg", r"$\lambda$ = 0.05", "sigreg_small", "36.0"),
              ("SIGReg", r"$\lambda$ = 0.5", "sigreg_large", "0.0"),
              ("DINO", "256 prototypes", "dino", "33.0")]
    pw, gap, x0, y0, ph = 1.27, 0.1, 0.25, 0.18, 1.72
    ax.plot([x0 + pw / 2, x0 + 4 * (pw + gap) + pw / 2], [2.12, 2.12], color=MUTED, lw=1.1)
    arrow(ax, 3.6, 2.3, 3.6, 2.12, style="-")
    for i, (t, sub, kind, u) in enumerate(panels):
        x = x0 + i * (pw + gap)
        arrow(ax, x + pw / 2, 2.12, x + pw / 2, y0 + ph)
        ax.add_patch(FancyBboxPatch((x, y0), pw, ph, boxstyle="round,pad=0,rounding_size=0.04",
                                    fc="#fafbfc", ec="#d0d7de", lw=1.0))
        ax.text(x + pw / 2, y0 + ph - 0.15, t, ha="center", fontsize=9, fontweight="bold", color=INK)
        ax.text(x + pw / 2, y0 + ph - 0.32, sub, ha="center", fontsize=7, color=MUTED)
        cartoon(ax, x, y0 + 0.22, pw, ph - 0.55, kind, rng)
        ax.text(x + pw / 2, y0 + 0.1, f"HDBSCAN units: {u}", ha="center", fontsize=7, color=INK)
    ax.text(W - 0.25, 0.02, "units of 100 simulated, K unknown; colours = three units", ha="right", fontsize=6.5,
            color=MUTED)
    save(fig, "fig_v2_generative")


# ---------------------------------------------------------------- 2. pipeline
def fig_pipeline():
    W, H = 6.8, 6.4
    fig, ax = canvas(W, H)
    box(ax, 1.4, 5.75, 4.0, 0.45, "Spike waveform + channel coordinates", kind="neutral")
    arrow(ax, 3.4, 5.75, 3.4, 5.5)
    box(ax, 2.15, 5.05, 2.5, 0.45, "Shared encoder", kind="neutral", bold=False)
    objs = ["Contrastive", "VICReg", "SIGReg", "DINO"]
    ow, og, ox = 1.45, 0.13, 0.35
    ax.plot([ox + ow / 2, ox + 3 * (ow + og) + ow / 2], [4.88, 4.88], color=MUTED, lw=1.1)
    arrow(ax, 3.4, 5.05, 3.4, 4.88, style="-")
    for i, o in enumerate(objs):
        x = ox + i * (ow + og)
        arrow(ax, x + ow / 2, 4.88, x + ow / 2, 4.72)
        box(ax, x, 4.3, ow, 0.42, o, kind="obj", fs=9)
        ax.plot([x + ow / 2, x + ow / 2], [4.3, 4.12], color=MUTED, lw=1.1)
    ax.plot([ox + ow / 2, ox + 3 * (ow + og) + ow / 2], [4.12, 4.12], color=MUTED, lw=1.1)
    arrow(ax, 3.4, 4.12, 3.4, 3.95)
    ax.add_patch(FancyBboxPatch((0.35, 2.95), 6.1, 1.0, boxstyle="round,pad=0,rounding_size=0.03",
                                fc=FILL["theory"][0], ec=FILL["theory"][1], lw=1.2))
    ax.text(3.4, 3.75, "Representation geometry of h", ha="center", fontsize=9.5, fontweight="bold", color=INK)
    for i, t in enumerate(["invariance", "anti-collapse / rank", "within-unit compactness", "density valleys"]):
        x = 0.5 + i * 1.5
        ax.add_patch(FancyBboxPatch((x, 3.07), 1.38, 0.42, boxstyle="round,pad=0,rounding_size=0.02",
                                    fc="#d7eeea", ec="none"))
        ax.text(x + 0.69, 3.28, t, ha="center", va="center", fontsize=7.6, color=INK)
    # three evaluations
    ev = [(0.35, "Linear probe / kNN", ["labels, K given", "decodability: 0.95–0.97"], "probe"),
          (2.45, "GMM / K-means", ["K given", "centroid separation"], "clus"),
          (4.55, "HDBSCAN", ["K unknown", "density valleys"], "clus")]
    ax.plot([1.3, 5.5], [2.78, 2.78], color=MUTED, lw=1.1)
    arrow(ax, 3.4, 2.95, 3.4, 2.78, style="-")
    for x, t, ls, k in ev:
        arrow(ax, x + 0.95, 2.78, x + 0.95, 2.6)
        box(ax, x, 1.85, 1.9, 0.75, t, ls, k, fs=9)
    arrow(ax, 5.5, 1.85, 5.5, 1.62)
    box(ax, 4.55, 1.12, 1.9, 0.5, "+ spike location", ["appended at 5 µm scale"], "warn", fs=8.5, lfs=7.3)
    arrow(ax, 5.5, 1.12, 5.5, 0.9)
    box(ax, 4.3, 0.3, 2.3, 0.6, "Neuron identity and K", ["IBL: 50.7 → 127.3 units with location"], "theory", fs=9,
        lfs=7.3)
    box(ax, 2.6, 0.3, 1.6, 0.6, "Identity given K", ["no K recovery"], "neutral", fs=8.5, lfs=7.3)
    arrow(ax, 3.4, 1.85, 3.4, 0.9)
    box(ax, 0.35, 0.3, 1.9, 0.6, "Diagnostic only", ["ranks objectives almost equally"], "probe", fs=8.5, lfs=7.0)
    arrow(ax, 1.3, 1.85, 1.3, 0.9)
    save(fig, "fig_v2_pipeline")


# ---------------------------------------------------------------- 3. theory map
def fig_theory_map():
    W, H = 7.4, 6.6
    fig, ax = canvas(W, H)
    box(ax, 0.3, 5.75, 6.8, 0.65, "Objectives (T1–T4)",
        ["contrastive: same-unit negatives  ·  VICReg: second moments  ·  SIGReg: every 1-D projection  ·  DINO: balanced prototypes"],
        "obj", lfs=7.4)
    arrow(ax, 3.7, 5.75, 3.7, 5.52)
    box(ax, 0.3, 4.72, 6.8, 0.8, "Representation geometry",
        ["invariance  ·  rank  ·  between-unit share of variance  ·  distribution",
         "rank alone misleads: MoCo v3 rank rises 4.2 → 21.6 while the between-unit share falls 0.91 → 0.67"],
        "theory", lfs=7.4)
    # augmentation graph
    box(ax, 0.3, 3.75, 3.1, 0.72, "Augmentation graph (T1)",
        ["spikes of one unit are linked when their augmented", "views overlap (position augmentation); connected", "→ one dense region per unit (dashed)"], "id", fs=8.8,
        lfs=7.0)
    box(ax, 4.0, 3.75, 3.1, 0.72, "SIGReg penalty (T3)",
        ["set by (K − 1)/d and by how many units", "mix along each direction"], "id", fs=8.8, lfs=7.2)
    arrow(ax, 1.85, 4.72, 1.85, 4.47); arrow(ax, 5.55, 4.72, 5.55, 4.47)
    # two theories
    box(ax, 0.3, 2.0, 3.3, 1.45, "Centroid theory",
        ["separation / compactness:", r"$C = \min_{j\neq k}\|\mu_j-\mu_k\|^2 / (2\max_k \mathrm{tr}\,\Sigma_k)$",
         "→ GMM / K-means (K given)", "LocaLeJEPA 62.7 · VICReg-LV 59.2 units"], "clus", fs=9.5, lfs=7.6)
    box(ax, 3.8, 2.0, 3.3, 1.45, "Density theory",
        ["density valleys between units,", "density-connected interior of each unit",
         "→ HDBSCAN (K unknown)", "LocaLeJEPA 40.0 · VICReg-LV 52.8 units"], "clus", fs=9.5, lfs=7.6)
    arrow(ax, 1.85, 3.75, 1.95, 3.45)
    arrow(ax, 3.4, 3.85, 4.3, 3.45, ls="--")
    arrow(ax, 5.55, 3.75, 5.45, 3.45)
    ax.text(3.7, 1.9, "the two rankings disagree", ha="center", va="top", fontsize=7.2, color=FILL["warn"][1],
            fontweight="bold")
    # claims
    arrow(ax, 3.7, 1.6, 3.7, 1.42)
    ax.plot([1.95, 5.45], [1.72, 1.72], color=MUTED, lw=1.1)
    ax.plot([1.95, 1.95], [2.0, 1.72], color=MUTED, lw=1.1); ax.plot([5.45, 5.45], [2.0, 1.72], color=MUTED, lw=1.1)
    ax.plot([3.7, 3.7], [1.72, 1.6], color=MUTED, lw=1.1)
    box(ax, 0.3, 0.25, 4.3, 1.17, "Unknown-K recovery: what we prove",
        ["sufficient condition: C large + density valley", "(consistency of level-set clustering)",
         "objective → which condition it can violate (T1–T4)"], "theory", fs=9, lfs=7.4)
    box(ax, 4.8, 0.25, 2.3, 1.17, "Unseen units: measured",
        ["scaling over 24–1,517 units", "held-out units on IBL", "(no bound claimed)"], "neutral", fs=9, lfs=7.4)
    save(fig, "fig_v2_theory_map")


if __name__ == "__main__":
    fig_generative()
    fig_pipeline()
    fig_theory_map()
    print("saved to", OUT)
