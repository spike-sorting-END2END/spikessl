# LICENCE: CC BY-NC 4.0 (non-commercial), not MIT: the Epps-Pulley / SIGReg statistic below follows the official
# LeJEPA code (github.com/rbalestr-lab/lejepa, CC BY-NC 4.0). See LICENSE.
"""
Representation analysis and a visual explanation of SIGReg.

  python scripts/representation_analysis.py --root stageA --tag cmp6 --out stageA/analysis/representation

Part A - what SIGReg measures (synthetic data, no training)
  SIGReg projects embeddings on random unit directions and compares the empirical
  characteristic function (ECF) of each 1-D projection with that of N(0, 1) (Epps-Pulley).
  A1  one projection per distribution shape (isotropic, anisotropic, collapsed, few clusters,
      many clusters) and the ECF error that SIGReg integrates
  A2  SIGReg statistic vs number of clusters: does an isotropic-Gaussian target forbid clusters?

Part B - trained representations (Stage A static session, com origin)
  B1  eigenvalue spectrum / effective rank                     (H1: isotropy)
  B2  random 1-D projections vs N(0, 1); global SIGReg statistic
  B3  within-unit Gaussianity (per-unit, scale-free SIGReg)     (H2)
  B4  same-unit vs different-unit cosine similarity; Fisher ratio, silhouette   (H3)
  B5  t-SNE maps with three highlighted units

Embeddings are the ENCODER outputs used for clustering. LeJEPA applies SIGReg to its
projector output, which the checkpoints do not store.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- style: reference categorical palette, slots in fixed order (validated light mode;
# aqua/yellow are below 3:1 contrast -> every series is direct-labelled)
METHODS = ["lejepa", "dino", "vicreg", "simclr"]
COLOR = {"lejepa": "#2a78d6", "dino": "#eb6834", "vicreg": "#1baf7a", "simclr": "#eda100"}
NAME = {"lejepa": "LeJEPA (SIGReg)", "dino": "DINO", "vicreg": "VICReg", "simclr": "SimCLR"}
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0", "#fcfcfb"
OTHER = "#c9c7c1"

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
    "axes.titlesize": 9.5, "axes.titleweight": "bold", "legend.frameon": False,
    "lines.linewidth": 2,
})

# ---- SIGReg / Epps-Pulley (numpy version of models.SIGReg, same quadrature)
T = np.linspace(0, 3, 17)
_W = np.full(17, 2 * 3 / 16)
_W[[0, -1]] = 3 / 16
PHI = np.exp(-T ** 2 / 2)
WEIGHTS = _W * PHI


def directions(d, n, seed=0):
    A = np.random.default_rng(seed).standard_normal((d, n))
    return A / np.linalg.norm(A, axis=0)


def ecf_error(p):
    """p [N, S] projections -> squared ECF error [S, len(T)]"""
    xt = p[..., None] * T
    return (np.cos(xt).mean(0) - PHI) ** 2 + np.sin(xt).mean(0) ** 2


def sigreg_stat(x, n_slices=256, seed=0):
    """Mean Epps-Pulley statistic over random slices (what SIGReg minimises)."""
    p = x @ directions(x.shape[1], n_slices, seed)
    return float(np.mean(ecf_error(p) @ WEIGHTS * len(x)))


def global_scale(h):
    """centre + one global scale (mean per-dim variance = 1): keeps anisotropy."""
    h = h - h.mean(0)
    return h / np.sqrt(h.var(0).mean())


def whiten(h, eps=1e-6):
    """PCA whitening: removes all second-order structure, leaves only shape."""
    h = h - h.mean(0)
    w, V = np.linalg.eigh(np.cov(h.T))
    keep = w > eps * w.max()
    return (h @ V[:, keep]) / np.sqrt(w[keep])


def eff_rank(h):
    s = np.linalg.svd(h - h.mean(0), compute_uv=False)
    p = s / s.sum()
    return float(np.exp(-(p * np.log(p + 1e-12)).sum()))


def label_line_ends(ax, ends, min_gap=0.07):
    """Direct labels at line ends, nudged apart vertically (in axes fraction) with a leader line.
    ends: list of (x, y, text, color)."""
    ax.figure.canvas.draw()
    to_ax = ax.transAxes.inverted()
    pts = [(to_ax.transform(ax.transData.transform((x, y)))[1], x, y, t, c) for x, y, t, c in ends]
    pts.sort(key=lambda p: p[0])
    placed = []
    for fy, *_ in pts:
        placed.append(max(fy, placed[-1] + min_gap) if placed else fy)
    shift = max(0.0, placed[-1] - 0.97)
    placed = [p - shift for p in placed]
    for (fy, x, y, t, c), ly in zip(pts, placed):
        ax.plot([x], [y], "o", ms=5, color=c, mec=SURF, mew=1.5, zorder=4)
        fx = to_ax.transform(ax.transData.transform((x, y)))[0]
        ax.annotate(t, xy=(x, y), xycoords="data", xytext=(fx + 0.025, ly), textcoords="axes fraction",
                    va="center", fontsize=8.5, color=INK, fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7, shrinkA=0, shrinkB=3))


# ==========================================================================
# Part A
# ==========================================================================
def synthetic(kind, n=2048, d=64, seed=0):
    r = np.random.default_rng(seed)
    if kind == "isotropic":
        x = r.standard_normal((n, d))
    elif kind == "anisotropic":
        x = r.standard_normal((n, d)) * np.r_[[4.0, 3.0], np.full(d - 2, 0.5)]
    elif kind == "collapsed":
        x = r.standard_normal((n, 2)) @ r.standard_normal((2, d)) + 0.02 * r.standard_normal((n, d))
    elif kind.startswith("clusters"):
        k = int(kind.split("-")[1])
        centres = r.standard_normal((k, d)) * 1.0
        x = centres[r.integers(k, size=n)] + 0.15 * r.standard_normal((n, d))
    return global_scale(x)


def part_a(out):
    kinds = [("isotropic", "Isotropic Gaussian"), ("anisotropic", "Anisotropic"),
             ("collapsed", "Collapsed (rank 2)"), ("clusters-3", "3 clusters"),
             ("clusters-100", "100 clusters")]
    fig, axes = plt.subplots(2, 5, figsize=(11.5, 4.4), gridspec_kw=dict(height_ratios=[1.25, 1]))
    xs = np.linspace(-4, 4, 200)
    res = {}
    for j, (kind, title) in enumerate(kinds):
        x = synthetic(kind)
        stat = sigreg_stat(x)
        res[kind] = stat
        p = x @ directions(x.shape[1], 1, seed=3)
        ax = axes[0, j]
        ax.hist(p[:, 0], bins=50, range=(-4, 4), density=True, color=COLOR["lejepa"], alpha=0.85,
                edgecolor=SURF, linewidth=0.6)
        ax.plot(xs, np.exp(-xs ** 2 / 2) / np.sqrt(2 * np.pi), color=INK, lw=1.4, ls="--")
        ax.set_title(f"{title}\nSIGReg = {stat:.1f}")
        ax.set_yticks([])
        ax.set_xlim(-4, 4)
        if j == 0:
            ax.set_ylabel("density of one\nrandom projection")
            ax.annotate("N(0, 1)", (1.2, 0.2), xytext=(1.8, 0.33), fontsize=8, color=INK2,
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
        e = ecf_error(x @ directions(x.shape[1], 256, seed=0))
        ax = axes[1, j]
        ax.fill_between(T, 0, e.mean(0) * PHI, color=COLOR["lejepa"], alpha=0.25, lw=0)
        ax.plot(T, e.mean(0) * PHI, color=COLOR["lejepa"])
        ax.set_xlabel("frequency t")
        ax.set_ylim(0, 0.32)
        if j == 0:
            ax.set_ylabel("ECF error × weight\n(mean of 256 slices)")
    fig.suptitle("A1  SIGReg compares random 1-D projections with N(0, 1); the area under the bottom "
                 "curves (× N) is the penalty", x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"A1_sigreg_principle.{ext}", dpi=200)
    plt.close(fig)

    # A2: penalty vs number of clusters, three within-cluster spreads (sequential grey -> ink)
    ks = [1, 2, 3, 4, 8, 16, 32, 64, 128, 256]
    spreads = [(0.6, "#b5b3ad", "spread 0.6"), (0.3, "#7a7873", "spread 0.3"), (0.15, INK, "spread 0.15")]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    a2, ends = {}, []
    for s, c, lab in spreads:
        vals = []
        for k in ks:
            r = np.random.default_rng(k)
            centres = r.standard_normal((k, 64))
            x = centres[r.integers(k, size=4096)] + s * r.standard_normal((4096, 64))
            vals.append(sigreg_stat(global_scale(x)))
        a2[lab] = vals
        ax.plot(ks, vals, color=c, marker="o", ms=4)
        ends.append((ks[-1], vals[-1], lab, c))
    iso = sigreg_stat(global_scale(np.random.default_rng(0).standard_normal((4096, 64))))
    ax.axhline(iso, color=COLOR["lejepa"], lw=1.4, ls="--")
    ax.text(1.1, iso * 1.25, f"isotropic Gaussian ({iso:.1f})", color=INK2, fontsize=8)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.set_xlabel("number of well-separated clusters (64-d, centres ~ N(0, I))")
    ax.set_ylabel("SIGReg statistic")
    ax.set_xlim(0.9, 1400)
    ax.set_title("A2  SIGReg penalises a few clusters strongly, many clusters only mildly", loc="left")
    fig.tight_layout()
    label_line_ends(ax, ends)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"A2_sigreg_vs_clusters.{ext}", dpi=200)
    plt.close(fig)
    return dict(A1=res, A2=dict(k=ks, **a2, isotropic=iso))


# ==========================================================================
# Part B
# ==========================================================================
def load_embeddings(root, tag, seed, max_spikes, device):
    from spike_dataset import SpikeCache, EvalSpikeDataset
    from evaluate import collect_views, embed
    from train import load_encoder
    cache = SpikeCache(Path(root) / "static")
    wf, xy, mask, lab = collect_views(EvalSpikeDataset(cache, origin="com"), max_n=max_spikes, seed=0)
    Z = {}
    for m in METHODS:
        ck = Path(root) / "runs" / f"{m}_com_neuron_s{seed}_{tag}" / "encoder.pt"
        enc, _ = load_encoder(str(ck), device)
        Z[m] = embed(enc, wf, xy, mask, device).astype(np.float64)
    return Z, lab["global_id"], cache.sessions[cache.session_ids[0]], lab["index"]


def unit_gaussianity(h, y, min_n=80, n_slices=64):
    """Per unit: project on random directions, standardise each projection with the unit's own
    mean / std (scale-free), Epps-Pulley statistic normalised by N -> shape-only deviation."""
    A = directions(h.shape[1], n_slices, seed=1)
    out = []
    for u in np.unique(y):
        hu = h[y == u]
        if len(hu) < min_n:
            continue
        p = hu @ A
        p = (p - p.mean(0)) / (p.std(0) + 1e-12)
        out.append(float(np.mean(ecf_error(p) @ WEIGHTS)))
    return np.array(out)


def separation(h, y, rng, n_pairs=20000):
    hn = h / np.linalg.norm(h, axis=1, keepdims=True)
    i = rng.integers(len(h), size=4 * n_pairs)
    j = rng.integers(len(h), size=4 * n_pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    same = y[i] == y[j]
    cos = np.sum(hn[i] * hn[j], 1)
    s_same = cos[same][:n_pairs]
    # draw extra same-unit pairs directly (they are rare among random pairs)
    if len(s_same) < n_pairs:
        units = np.unique(y)
        a, b = [], []
        for _ in range(n_pairs - len(s_same)):
            u = rng.choice(units)
            idx = np.where(y == u)[0]
            if len(idx) > 1:
                p, q = rng.choice(idx, 2, replace=False)
                a.append(p); b.append(q)
        s_same = np.r_[s_same, np.sum(hn[a] * hn[b], 1)]
    s_diff = cos[~same][:n_pairs]
    return s_same, s_diff


def fisher_ratio(h, y):
    hs = global_scale(h)
    mu = hs.mean(0)
    sb = sw = 0.0
    for u in np.unique(y):
        hu = hs[y == u]
        sb += len(hu) * np.sum((hu.mean(0) - mu) ** 2)
        sw += np.sum((hu - hu.mean(0)) ** 2)
    return float(sb / sw)


def part_b(root, tag, seeds, out, device, max_spikes):
    from sklearn.metrics import silhouette_score
    from sklearn.manifold import TSNE
    from sklearn.decomposition import PCA

    metrics = {m: {k: [] for k in ("eff_rank", "top1_share", "sigreg_global", "sigreg_whitened",
                                   "unit_gauss", "fisher", "silhouette", "sep_dprime")} for m in METHODS}
    keep = {}
    for seed in seeds:
        Z, y, sc, idx = load_embeddings(root, tag, seed, max_spikes, device)
        rng = np.random.default_rng(seed)
        sub = rng.choice(len(y), min(5000, len(y)), replace=False)
        for m in METHODS:
            h = Z[m]
            ev = np.sort(np.linalg.eigvalsh(np.cov((h - h.mean(0)).T)))[::-1]
            ev = np.clip(ev, 0, None) / ev.sum()
            s_same, s_diff = separation(h, y, rng)
            M = metrics[m]
            M["eff_rank"].append(eff_rank(h))
            M["top1_share"].append(float(ev[0]))
            M["sigreg_global"].append(sigreg_stat(global_scale(h)))
            M["sigreg_whitened"].append(sigreg_stat(whiten(h)))
            M["unit_gauss"].append(float(np.median(unit_gaussianity(h, y))))
            M["fisher"].append(fisher_ratio(h, y))
            M["silhouette"].append(float(silhouette_score(h[sub], y[sub], metric="cosine")))
            M["sep_dprime"].append(float((s_same.mean() - s_diff.mean()) /
                                         np.sqrt(0.5 * (s_same.var() + s_diff.var()))))
            if seed == seeds[0]:
                keep[m] = dict(ev=ev, s_same=s_same, s_diff=s_diff, h=h)
        if seed == seeds[0]:
            y0 = y

    # clustering results of the same runs (E8), static, emb
    clus = {m: {k: [] for k in ("knn", "hdbscan_acc", "gmm_acc")} for m in METHODS}
    for seed in seeds:
        for m in METHODS:
            r = json.loads((Path(root) / "runs" / f"{m}_com_neuron_s{seed}_{tag}" / "stage_a_results.json").read_text())
            for k in clus[m]:
                clus[m][k].append(r["static"]["emb"][k])

    # ---- B1: eigenvalue spectrum
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ends = []
    for m in METHODS:
        ev = keep[m]["ev"][:64]
        x = np.arange(1, len(ev) + 1)
        ax.plot(x, ev, color=COLOR[m])
        ends.append((x[-1], ev[-1], f"{NAME[m].split(' (')[0]}  ·  rank {np.mean(metrics[m]['eff_rank']):.0f}", COLOR[m]))
    ax.axhline(1 / 128, color=MUTED, lw=1, ls="--")
    ax.text(1.1, 1 / 128 * 1.3, "perfectly isotropic (1/128)", color=INK2, fontsize=8)
    ax.set_yscale("log")
    ax.set_xscale("log")
    ax.set_xlim(0.9, 64 * 9)
    ax.set_xlabel("principal component (labels: effective rank)")
    ax.set_ylabel("fraction of variance")
    ax.set_title("B1  Eigenvalue spectrum of the embedding (static, com origin)", loc="left")
    fig.tight_layout()
    label_line_ends(ax, ends, min_gap=0.075)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"B1_spectrum.{ext}", dpi=200)
    plt.close(fig)

    # ---- B2: random projections vs N(0, 1)
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 2.8), sharey=True)
    xs = np.linspace(-4, 4, 200)
    for ax, m in zip(axes, METHODS):
        hs = global_scale(keep[m]["h"])
        p = hs @ directions(hs.shape[1], 3, seed=5)
        for k in range(3):
            ax.hist(p[:, k], bins=60, range=(-4, 4), density=True, histtype="step",
                    color=COLOR[m], lw=1.6, alpha=[1, 0.7, 0.45][k])
        ax.plot(xs, np.exp(-xs ** 2 / 2) / np.sqrt(2 * np.pi), color=INK, lw=1.3, ls="--")
        ax.set_title(f"{NAME[m]}\nSIGReg = {np.mean(metrics[m]['sigreg_global']):.0f}  "
                     f"(whitened {np.mean(metrics[m]['sigreg_whitened']):.0f})")
        ax.set_xlim(-4, 4)
        ax.set_xlabel("projection value")
    axes[0].set_ylabel("density (3 random directions)")
    fig.suptitle("B2  Random 1-D projections of the embedding vs N(0, 1) (dashed)", x=0.01, ha="left",
                 fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"B2_projections.{ext}", dpi=200)
    plt.close(fig)

    # ---- B3 + B4: similarity distributions per method (same unit = method colour, other = grey)
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 2.8), sharey=True)
    bins = np.linspace(-0.6, 1.0, 65)
    for ax, m in zip(axes, METHODS):
        ax.hist(keep[m]["s_diff"], bins=bins, density=True, color=OTHER, edgecolor=SURF, lw=0.4)
        ax.hist(keep[m]["s_same"], bins=bins, density=True, color=COLOR[m], alpha=0.85, edgecolor=SURF, lw=0.4)
        ax.set_title(f"{NAME[m]}\nd' = {np.mean(metrics[m]['sep_dprime']):.2f}, "
                     f"Fisher = {np.mean(metrics[m]['fisher']):.2f}")
        ax.set_xlabel("cosine similarity of a spike pair")
        ax.set_yticks([])
    axes[0].text(0.62, 0.9, "same unit", transform=axes[0].transAxes, color=INK, fontsize=8, fontweight="bold")
    axes[0].text(0.03, 0.9, "different\nunits", transform=axes[0].transAxes, color=INK2, fontsize=8, va="top")
    fig.suptitle("B4  Same-unit vs different-unit similarity", x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"B4_similarity.{ext}", dpi=200)
    plt.close(fig)

    # ---- B5: t-SNE, three highlighted units (marker + ink shade, colour stays with methods)
    rng = np.random.default_rng(0)
    units, counts = np.unique(y0, return_counts=True)
    big = units[counts >= 100]
    hl = rng.choice(big, 3, replace=False)
    sub = rng.choice(len(y0), min(4000, len(y0)), replace=False)
    sub = np.unique(np.r_[sub, np.where(np.isin(y0, hl))[0]])
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.2))
    marks = [("o", "unit A"), ("^", "unit B"), ("s", "unit C")]
    for ax, m in zip(axes, METHODS):
        e = TSNE(2, init="pca", random_state=0, perplexity=40).fit_transform(
            PCA(30, random_state=0).fit_transform(keep[m]["h"][sub]))
        ax.scatter(e[:, 0], e[:, 1], s=2, color=OTHER, lw=0, rasterized=True)
        for (mk, lab), u in zip(marks, hl):
            q = y0[sub] == u
            ax.scatter(e[q, 0], e[q, 1], s=10, marker=mk, color=COLOR[m], edgecolor=SURF, lw=0.4,
                       label=lab, rasterized=True)
        ax.set_title(NAME[m])
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_visible(False)
    axes[-1].legend(loc="lower right", fontsize=7.5, markerscale=1.4, handletextpad=0.2)
    fig.suptitle("B5  t-SNE of the embedding (grey: all units; markers: three units)", x=0.01, ha="left",
                 fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"B5_tsne.{ext}", dpi=200)
    plt.close(fig)

    summary = {m: {k: float(np.mean(v)) for k, v in {**metrics[m], **clus[m]}.items()} for m in METHODS}
    summary_sd = {m: {k: float(np.std(v)) for k, v in {**metrics[m], **clus[m]}.items()} for m in METHODS}
    return summary, summary_sd


if __name__ == "__main__":
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="stageA")
    ap.add_argument("--tag", default="cmp6")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--out", default="stageA/analysis/representation")
    ap.add_argument("--max-spikes", type=int, default=10000)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    A = part_a(out)
    print("A1 SIGReg statistic by shape:", {k: round(v, 2) for k, v in A["A1"].items()})
    print("A2 SIGReg vs number of clusters:", {k: [round(x, 1) for x in v] if isinstance(v, list) else v
                                             for k, v in A["A2"].items()})
    S, SD = part_b(a.root, a.tag, a.seeds, out, dev, a.max_spikes)
    keys = ["eff_rank", "top1_share", "sigreg_global", "sigreg_whitened", "unit_gauss", "fisher",
            "silhouette", "sep_dprime", "knn", "hdbscan_acc", "gmm_acc"]
    print(f"\n{'method':16s} " + " ".join(f"{k:>15s}" for k in keys))
    for m in METHODS:
        print(f"{NAME[m]:16s} " + " ".join(f"{S[m][k]:9.3f}±{SD[m][k]:<5.3f}" for k in keys))
    (out / "metrics.json").write_text(json.dumps(dict(partA=A, mean=S, sd=SD), indent=2))
