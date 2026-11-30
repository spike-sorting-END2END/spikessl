"""
Finding 2 (the distributional constraint controls clusterability).

  schematic   Figures/fig5.pdf   single column: a moderate constraint keeps units compact with gaps; a too strong
                                 one makes the nearest (same-unit) spikes repel each other and spreads every unit
  tsne        Figures/fig6.pdf  t-SNE of h (seed 0) for SimCLR tau in {0.05, 0.1, 0.2, 0.5} and LeJEPA lambda in
                                 {0.01, 0.05, 0.1, 0.5}; grey all spikes, colour three units (as Figure 2);
                                 numbers = units recovered by HDBSCAN with K unknown (mean over seeds)

  CUDA_VISIBLE_DEVICES=4 env -u LD_LIBRARY_PATH .venv/bin/python scripts/fig_constraint.py [schematic|tsne|all]
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
FIG = ROOT / "figures"
AN = ROOT / "stageA" / "analysis"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
                     "font.size": 7, "axes.linewidth": 0.5, "pdf.fonttype": 42})
UNIT_COL = ["#E69F00", "#0072B2", "#009E73"]
INK, MUTED, REP = "#222222", "#777777", "#444444"


# ----------------------------------------------------------------------------- schematic
def schematic():
    rng = np.random.default_rng(3)
    fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.75))
    centres = np.array([[0.27, 0.70], [0.72, 0.68], [0.50, 0.27]])
    for ax, strong in zip(axes, (False, True)):
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.axis("off")
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, lw=0.5, ec=MUTED))
        # background spikes of other units
        n_bg = 70
        bg = rng.uniform(0.04, 0.96, (n_bg, 2)) if strong else np.concatenate(
            [rng.normal(c, 0.035, (n_bg // 7, 2)) for c in rng.uniform(0.1, 0.9, (7, 2))])
        ax.scatter(*np.clip(bg, 0.03, 0.97).T, s=2, color="#BDBDBD", lw=0)
        for k, (c, col) in enumerate(zip(centres, UNIT_COL)):
            sd = 0.13 if strong else 0.04
            p = np.clip(rng.normal(c, sd, (14, 2)), 0.04, 0.96)
            ax.scatter(*p.T, s=6, color=col, lw=0, zorder=3)
            if not strong:
                ax.add_patch(plt.Circle(c, 0.11, fill=False, lw=0.5, ls=(0, (2, 1.5)), color=col))
        if strong:                       # repulsion between nearest neighbours of the same unit
            c = centres[0]
            for d in ([-1, 0.3], [1, -0.2], [0.2, 1]):
                d = np.array(d) / np.linalg.norm(d)
                ax.add_patch(FancyArrowPatch(c + 0.02 * d, c + 0.15 * d, arrowstyle="-|>", mutation_scale=5,
                                             lw=0.7, color=REP, zorder=4))
            ax.scatter(*c, s=10, color=UNIT_COL[0], ec=INK, lw=0.4, zorder=5)
            ax.text(c[0] + 0.03, c[1] - 0.14, "same-unit\nrepulsion", fontsize=5.5, color=REP, va="top")
        else:
            ax.annotate("", (0.5, 0.52), (0.5, 0.40), arrowprops=dict(arrowstyle="<->", lw=0.5, color=MUTED))
            ax.text(0.53, 0.46, "gap", fontsize=5.5, color=MUTED, va="center")
        ax.set_title("strong constraint: units spread,\nno gaps (HDBSCAN fails)" if strong else
                     "moderate constraint: compact\nunits, gaps between them", fontsize=6.5, pad=2)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.82, bottom=0.02, wspace=0.08)
    fig.savefig(FIG / "fig5.pdf"); fig.savefig(AN / "fig5.png", dpi=250)
    print("fig5")


# ----------------------------------------------------------------------------- t-SNE series
def tsne():
    import torch
    from sklearn.manifold import TSNE
    from spike_dataset import SpikeCache, EvalSpikeDataset
    from evaluate import collect_views, embed
    from train import load_encoder
    from exp_fair_eval import std_pca, run_dir
    fe = json.load(open(AN / "fair_eval.json"))

    def units(run):
        return np.mean([fe[k]["base"]["summary"]["units_ge80_default"] for k in fe if k.rsplit("_s", 1)[0] == run])

    rows = [("SimCLR", [("τ = 0.05", "simclr-tau0.05"), ("τ = 0.1", "simclr"), ("τ = 0.2", "simclr-tau0.2"),
                        ("τ = 0.5", "simclr-tau0.5")]),
            ("LeJEPA", [("λ = 0.01", "lejepa-lam0.01"), ("λ = 0.05", "lejepa"), ("λ = 0.1", "lejepa-lam0.1"),
                        ("λ = 0.5", "lejepa-lam0.5")])]
    cache = SpikeCache(ROOT / "stageA" / "drifting")
    wf, xy, mask, lab = collect_views(EvalSpikeDataset(cache, origin="com"), max_n=20000)
    y = lab["global_id"]
    keep = np.sort(np.random.default_rng(0).choice(len(y), 10000, replace=False))
    hl = [65, 52, 86]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cache_f = AN / "tsne_sweep.npz"
    if cache_f.exists():
        Zs = dict(np.load(cache_f))
    else:
        Zs = {}
        for obj, cols in rows:
            for lab_, run in cols:
                enc, _ = load_encoder(str(run_dir(run, 0) / "encoder.pt"), dev)
                H = std_pca(np.asarray(embed(enc, wf, xy, mask, dev), np.float64))[keep]
                Zs[run] = TSNE(2, perplexity=30, init="pca", random_state=0, n_jobs=16).fit_transform(H)
                print(obj, lab_, flush=True)
        np.savez(cache_f, **Zs)
    fig, axes = plt.subplots(2, 4, figsize=(3.3, 1.86))
    for r, (obj, cols) in enumerate(rows):
        for c, (lab_, run) in enumerate(cols):
            Z = Zs[run]
            ax = axes[r, c]
            ax.scatter(*Z.T, s=0.08, color="#C8C8C8", lw=0, rasterized=True)
            for u, col in zip(hl, UNIT_COL):
                m = y[keep] == u
                ax.scatter(*Z[m].T, s=0.5, color=col, lw=0, rasterized=True)
            ax.set_xticks([]); ax.set_yticks([]); ax.set_box_aspect(1)
            for sp in ax.spines.values():
                sp.set_linewidth(0.3); sp.set_color("#999999")
            ax.set_title(f"{lab_}, n = {units(run):.1f}", fontsize=5.5, pad=1.5)
        axes[r, 0].set_ylabel(obj, fontsize=6.5, labelpad=2)
    fig.subplots_adjust(left=0.05, right=0.995, top=0.935, bottom=0.005, wspace=0.05, hspace=0.12)
    fig.savefig(FIG / "fig6.pdf", dpi=400); fig.savefig(AN / "fig6.png", dpi=300)
    print("fig6")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("schematic", "all"):
        schematic()
    if what in ("tsne", "all"):
        tsne()
