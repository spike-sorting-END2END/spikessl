"""
PCA views of the learned latent spaces (E8 checkpoints, com origin).

  python scripts/representation_pca.py --root stageA --tag cmp6 --seed 0 --out stageA/analysis/representation

D1  PC1 vs PC2 per method: coloured by SNR, and with three highlighted units
D2  what the principal directions encode: |correlation| of PC1-PC6 with SNR, depth, x,
    distance z, waveform width, recording time; plus LeJEPA spikes ordered along PC1 / PC2
D3  drift in latent space: unit centroids per time bin (drifting session) in PC1-PC2, and a
    drift index = between-time-bin / within-bin variance in the FULL embedding, drifting vs
    static (static = noise floor of the index)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from representation_analysis import METHODS, COLOR, NAME, INK, INK2, MUTED, SURF, OTHER
from representation_maps import BLUE_SEQ

PROPS = [("snr", "SNR (log)"), ("y", "depth y"), ("x", "x"), ("z", "distance z"),
         ("width", "waveform width"), ("time", "recording time")]


def load(root, cond, tag, seed, max_spikes, device):
    from spike_dataset import SpikeCache, EvalSpikeDataset
    from evaluate import collect_views, embed
    from train import load_encoder
    cache = SpikeCache(Path(root) / cond)
    sc = cache.sessions[cache.session_ids[0]]
    wf, xy, mask, lab = collect_views(EvalSpikeDataset(cache, origin="com"), max_n=max_spikes, seed=0)
    Z = {}
    for m in METHODS:
        enc, _ = load_encoder(str(Path(root) / "runs" / f"{m}_com_neuron_s{seed}_{tag}" / "encoder.pt"), device)
        Z[m] = embed(enc, wf, xy, mask, device).astype(np.float64)
    idx = lab["index"]
    # waveform on the channel nearest the estimated neuron (origin); width = trough-to-peak (ms)
    ch = np.argmin(np.where(mask, np.linalg.norm(xy, axis=2), np.inf), axis=1)
    w0 = wf[np.arange(len(wf)), :, ch]
    trough = w0.argmin(1)
    peak = np.array([t + np.argmax(w[t:]) for t, w in zip(trough, w0)])
    gt = np.asarray(sc.gt_loc)[idx]
    P = dict(unit=lab["global_id"], time=lab["frame"] / 30000.0, snr=np.log10(np.asarray(sc.amp)[idx]),
             x=gt[:, 0], y=gt[:, 1], z=gt[:, 2], width=(peak - trough) / 30.0)
    return Z, P, w0


def pca(h):
    from sklearn.decomposition import PCA
    p = PCA(10, random_state=0).fit(h - h.mean(0))
    return p.transform(h - h.mean(0)), p.explained_variance_ratio_


def fig_d1(Z, P, out, seed=0):
    rng = np.random.default_rng(seed)
    units, counts = np.unique(P["unit"], return_counts=True)
    hl = rng.choice(units[counts >= 100], 3, replace=False)
    marks = [("o", "unit A"), ("^", "unit B"), ("s", "unit C")]
    fig, axes = plt.subplots(2, 4, figsize=(12.5, 6.2), gridspec_kw=dict(wspace=0.42, hspace=0.38))
    for c, m in enumerate(METHODS):
        e, ev = pca(Z[m])
        order = np.argsort(P["snr"])
        ax = axes[0, c]
        sca = ax.scatter(e[order, 0], e[order, 1], c=P["snr"][order], cmap=BLUE_SEQ, s=2, lw=0, rasterized=True)
        ax.set_title(NAME[m])
        ax = axes[1, c]
        ax.scatter(e[:, 0], e[:, 1], s=2, color=OTHER, lw=0, rasterized=True)
        for (mk, lab), u in zip(marks, hl):
            q = P["unit"] == u
            ax.scatter(e[q, 0], e[q, 1], s=9, marker=mk, color=COLOR[m], edgecolor=SURF, lw=0.4, label=lab,
                       rasterized=True)
        for r in (0, 1):
            axes[r, c].set_xlabel(f"PC1 ({ev[0]:.0%} of variance)")
            axes[r, c].set_ylabel(f"PC2 ({ev[1]:.0%})")
    axes[1, -1].legend(loc="lower right", fontsize=7.5, markerscale=1.5, handletextpad=0.2)
    cb = fig.colorbar(sca, ax=axes[0, :], orientation="vertical", fraction=0.015, pad=0.01)
    cb.set_label("SNR (peak / noise)")
    ticks = [5, 10, 20, 40]
    cb.set_ticks(np.log10(ticks), labels=[str(t) for t in ticks])
    cb.outline.set_visible(False)
    fig.suptitle("D1  PCA of each latent space (static session): top, coloured by SNR; bottom, three units",
                 x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"D1_pca_scatter.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_d2(Z, P, w0, out, n_pc=6):
    corr = {}
    fig = plt.figure(figsize=(11.5, 6.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.05], hspace=0.55, wspace=0.35)
    for c, m in enumerate(METHODS):
        e, ev = pca(Z[m])
        C = np.array([[abs(np.corrcoef(e[:, k], P[p])[0, 1]) for k in range(n_pc)] for p, _ in PROPS])
        corr[m] = C.tolist()
        ax = fig.add_subplot(gs[0, c])
        im = ax.imshow(C, cmap=BLUE_SEQ, vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(n_pc), [f"PC{k + 1}\n{ev[k]:.0%}" for k in range(n_pc)], fontsize=7.5)
        ax.set_yticks(range(len(PROPS)), [l for _, l in PROPS] if c == 0 else [], fontsize=8)
        ax.grid(False)
        for i in range(len(PROPS)):
            for k in range(n_pc):
                if C[i, k] >= 0.3:
                    ax.text(k, i, f"{C[i, k]:.1f}", ha="center", va="center", fontsize=7,
                            color=SURF if C[i, k] > 0.6 else INK)
        ax.set_title(NAME[m])
    cb = fig.colorbar(im, ax=fig.axes[:4], fraction=0.015, pad=0.01)
    cb.set_label("|correlation|")
    cb.outline.set_visible(False)

    # LeJEPA: real spikes ordered along PC1 and PC2 (median of spikes in each quantile bin)
    e, ev = pca(Z["lejepa"])
    t = np.arange(w0.shape[1]) / 30.0
    for j, k in enumerate((0, 1)):
        ax = fig.add_subplot(gs[1, 2 * j:2 * j + 2])
        qs = np.quantile(e[:, k], np.linspace(0, 1, 6))
        shades = ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
        for b in range(5):
            sel = (e[:, k] >= qs[b]) & (e[:, k] <= qs[b + 1])
            ax.plot(t, np.median(w0[sel], 0), color=shades[b], lw=2,
                    label=f"{['lowest', 'low', 'middle', 'high', 'highest'][b]} 20%")
        top = PROPS[int(np.argmax(np.array(corr["lejepa"])[:, k]))][1]
        ax.set_title(f"LeJEPA, spikes ordered along PC{k + 1} ({ev[k]:.0%} of variance) \u2248 {top}",
                     loc="left", fontsize=9)
        ax.set_xlabel("time (ms)")
        ax.set_ylabel("voltage / noise sd")
        if j == 1:
            ax.legend(fontsize=7.5, loc="lower right", title=f"PC value bin", title_fontsize=7.5)
    fig.suptitle("D2  What the principal directions of each latent space encode (static session)",
                 x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"D2_pca_axes.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return corr


def drift_index(h, unit, time, n_bins=8, min_n=120):
    """between-time-bin variance of unit centroids / within-bin variance, full embedding."""
    hs = (h - h.mean(0)) / np.sqrt(h.var(0).mean())
    out = []
    for u in np.unique(unit):
        q = unit == u
        if q.sum() < min_n:
            continue
        hu, tu = hs[q], time[q]
        edges = np.quantile(tu, np.linspace(0, 1, n_bins + 1))
        b = np.clip(np.searchsorted(edges, tu, side="right") - 1, 0, n_bins - 1)
        cents = np.array([hu[b == i].mean(0) for i in range(n_bins)])
        within = np.mean([((hu[b == i] - cents[i]) ** 2).sum(1).mean() for i in range(n_bins)])
        between = ((cents - cents.mean(0)) ** 2).sum(1).mean()
        out.append(between / within)
    return np.array(out)


def fig_d3(Zd, Pd, Zs, Ps, out, seed=0, n_bins=8):
    rng = np.random.default_rng(seed)
    units, counts = np.unique(Pd["unit"], return_counts=True)
    hl = rng.choice(units[counts >= 150], 3, replace=False)
    marks = ["o", "^", "s"]
    fig = plt.figure(figsize=(12.5, 5.8))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.9], hspace=0.5, wspace=0.42)
    DI = {}
    for c, m in enumerate(METHODS):
        e, ev = pca(Zd[m])
        ax = fig.add_subplot(gs[0, c])
        ax.scatter(e[:, 0], e[:, 1], s=1.5, color=OTHER, lw=0, rasterized=True)
        for mk, u in zip(marks, hl):
            q = Pd["unit"] == u
            tu = Pd["time"][q]
            edges = np.quantile(tu, np.linspace(0, 1, n_bins + 1))
            b = np.clip(np.searchsorted(edges, tu, side="right") - 1, 0, n_bins - 1)
            cents = np.array([e[q][b == i, :2].mean(0) for i in range(n_bins)])
            ax.plot(cents[:, 0], cents[:, 1], color=COLOR[m], lw=1.6)
            ax.scatter(cents[:, 0], cents[:, 1], marker=mk, s=22, c=np.arange(n_bins), cmap=BLUE_SEQ,
                       edgecolor=INK, lw=0.5, zorder=3)
        ax.set_title(NAME[m])
        ax.set_xlabel(f"PC1 ({ev[0]:.0%})")
        ax.set_ylabel(f"PC2 ({ev[1]:.0%})")
        DI[m] = dict(drifting=drift_index(Zd[m], Pd["unit"], Pd["time"]),
                     static=drift_index(Zs[m], Ps["unit"], Ps["time"]))
    ax = fig.add_subplot(gs[1, :])
    xs = np.arange(len(METHODS))
    for k, m in enumerate(METHODS):
        s, d = np.median(DI[m]["static"]), np.median(DI[m]["drifting"])
        ax.bar(k - 0.18, s, 0.34, color=OTHER, edgecolor=SURF)
        ax.bar(k + 0.18, d, 0.34, color=COLOR[m], edgecolor=SURF)
        ax.text(k - 0.18, s, f"{s:.3f}", ha="center", va="bottom", fontsize=7.5, color=INK2)
        ax.text(k + 0.18, d, f"{d:.3f}", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(xs, [NAME[m] for m in METHODS])
    ax.set_ylabel("drift index (median over units)")
    ax.grid(axis="x", visible=False)
    ax.text(0.01, 0.92, "grey: static session (noise floor)    colour: drifting session",
            transform=ax.transAxes, fontsize=8, color=INK2)
    fig.suptitle("D3  Drift in latent space: centroids of three units over 8 time bins (light = early, dark = late), "
                 "and between-bin / within-bin variance", x=0.01, ha="left", fontsize=10, fontweight="bold")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"D3_pca_drift.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return {m: {k: float(np.median(v)) for k, v in d.items()} for m, d in DI.items()}


if __name__ == "__main__":
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="stageA")
    ap.add_argument("--tag", default="cmp6")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="stageA/analysis/representation")
    ap.add_argument("--max-spikes", type=int, default=None, help="default: all cached spikes")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Zs, Ps, w0s = load(a.root, "static", a.tag, a.seed, a.max_spikes, dev)
    Zd, Pd, _ = load(a.root, "drifting", a.tag, a.seed, a.max_spikes, dev)
    fig_d1(Zs, Ps, out)
    corr = fig_d2(Zs, Ps, w0s, out)
    di = fig_d3(Zd, Pd, Zs, Ps, out)
    for m in METHODS:
        C = np.array(corr[m])
        print(f"{NAME[m]:16s} PC1 best: {PROPS[int(C[:, 0].argmax())][1]} ({C[:, 0].max():.2f}) | "
              f"PC2 best: {PROPS[int(C[:, 1].argmax())][1]} ({C[:, 1].max():.2f}) | "
              f"drift index static {di[m]['static']:.3f} -> drifting {di[m]['drifting']:.3f}")
    (out / "pca_metrics.json").write_text(json.dumps(dict(corr=corr, props=[p for p, _ in PROPS], drift=di), indent=2))
