"""
What do the learned representations encode? (drifting session, com origin, E8 checkpoints)

  python scripts/representation_maps.py --root stageA --tag cmp6 --seed 0 --out stageA/analysis/representation

C1  t-SNE grid: rows = methods, columns = colour by SNR, GT depth, recording time (drift)
C2  linear probes: how well GT depth / x / distance z / amplitude / recording time can be
    decoded linearly from each representation (held-out R^2); PCA features as grey reference
C3  nearest-neighbour waveforms: for a high- and a low-SNR query spike, the 6 nearest spikes in
    each representation (same unit = method colour, other unit = grey)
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
from matplotlib.colors import LinearSegmentedColormap

from representation_analysis import METHODS, COLOR, NAME, INK, INK2, MUTED, SURF, OTHER

BLUE_SEQ = LinearSegmentedColormap.from_list(
    "blue_seq", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
PCA_GREY = "#8a8984"


def load(root, tag, seed, max_spikes, device):
    from spike_dataset import SpikeCache, EvalSpikeDataset
    from evaluate import collect_views, embed, pca_features
    from train import load_encoder
    cache = SpikeCache(Path(root) / "drifting")
    sc = cache.sessions[cache.session_ids[0]]
    ds = EvalSpikeDataset(cache, origin="com")
    wf, xy, mask, lab = collect_views(ds, max_n=max_spikes, seed=0)
    Z = {}
    for m in METHODS:
        ck = Path(root) / "runs" / f"{m}_com_neuron_s{seed}_{tag}" / "encoder.pt"
        enc, _ = load_encoder(str(ck), device)
        Z[m] = embed(enc, wf, xy, mask, device).astype(np.float64)
    ref = lab["frame"] < np.quantile(lab["frame"], 0.8)
    Z["pca"] = pca_features(sc, lab["index"], ref)
    idx = lab["index"]
    props = dict(
        unit=lab["global_id"], frame=lab["frame"].astype(float) / 30000.0,
        snr=np.asarray(sc.amp)[idx], x=np.asarray(sc.gt_loc)[idx, 0], y=np.asarray(sc.gt_loc)[idx, 1],
        z=np.asarray(sc.gt_loc)[idx, 2])
    return Z, props, (wf, xy, mask)


def tsne_grid(Z, P, out, n=5000, seed=0):
    from sklearn.manifold import TSNE
    from sklearn.decomposition import PCA
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(P["unit"]), min(n, len(P["unit"])), replace=False)
    cols = [("snr", "SNR (peak amplitude / noise)", np.log10, "log10"),
            ("y", "GT depth y (µm)", None, ""),
            ("frame", "recording time (s)", None, "")]
    fig, axes = plt.subplots(len(METHODS), 3, figsize=(10.2, 12.2))
    for i, m in enumerate(METHODS):
        e = TSNE(2, init="pca", random_state=0, perplexity=40).fit_transform(
            PCA(30, random_state=0).fit_transform(Z[m][sub]))
        for j, (key, label, f, _) in enumerate(cols):
            ax = axes[i, j]
            v = P[key][sub]
            v = f(v) if f else v
            order = np.argsort(v)
            sca = ax.scatter(e[order, 0], e[order, 1], c=v[order], cmap=BLUE_SEQ, s=2.2, lw=0, rasterized=True)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title(label + ("\n(log scale)" if f else "\n"), color=INK)
            if j == 0:
                ax.set_ylabel(NAME[m], fontsize=10, fontweight="bold", color=INK)
            if i == len(METHODS) - 1:
                cb = fig.colorbar(sca, ax=axes[:, j], orientation="horizontal", fraction=0.025, pad=0.02, aspect=30)
                cb.outline.set_visible(False)
                if f:
                    ticks = [5, 10, 20, 40]
                    cb.set_ticks(np.log10(ticks), labels=[str(t) for t in ticks])
    fig.suptitle("C1  t-SNE of each representation (drifting session), coloured by what it might encode",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"C1_tsne_grid.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def probes(Z, P, out):
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    targets = [("y", "GT depth y"), ("x", "GT x"), ("z", "GT distance z"),
               ("snr", "amplitude (log)"), ("frame", "recording time")]
    tr = P["frame"] < np.quantile(P["frame"], 0.5)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(tr))
    tr = np.zeros(len(tr), bool)
    tr[perm[: len(tr) // 2]] = True          # random split: probes ask "is it encoded", not drift
    feats = ["pca"] + METHODS
    R2 = {f: [] for f in feats}
    for key, _ in targets:
        yv = np.log10(P[key]) if key == "snr" else P[key]
        for f in feats:
            X = StandardScaler().fit_transform(Z[f])
            mdl = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(X[tr], yv[tr])
            R2[f].append(float(mdl.score(X[~tr], yv[~tr])))
    fig, ax = plt.subplots(figsize=(8.6, 3.5))
    w = 0.16
    xs = np.arange(len(targets))
    for k, f in enumerate(feats):
        c = PCA_GREY if f == "pca" else COLOR[f]
        lab = "PCA (reference)" if f == "pca" else NAME[f]
        ax.bar(xs + (k - 2) * w, R2[f], width=w - 0.025, color=c, label=lab, edgecolor=SURF, lw=0)
    ax.set_xticks(xs, [t for _, t in targets])
    ax.set_ylabel("held-out R²  (linear probe)")
    ax.set_ylim(min(0, min(min(v) for v in R2.values())) - 0.02, 1.0)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.13), fontsize=8, handlelength=1.2)
    ax.set_title("C2  What is linearly decodable from each representation (drifting session)",
                 loc="left", pad=26)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"C2_linear_probes.{ext}", dpi=200)
    plt.close(fig)
    return {f: dict(zip([t for t, _ in targets], R2[f])) for f in feats}


def neighbours(Z, P, views, out, k=6, seed=1):
    wf, xy, mask = views
    snr = P["snr"]
    rng = np.random.default_rng(seed)
    hi = rng.choice(np.where(snr > np.quantile(snr, 0.85))[0])
    lo = rng.choice(np.where((snr > np.quantile(snr, 0.2)) & (snr < np.quantile(snr, 0.35)))[0])
    queries = [(hi, "high-SNR query"), (lo, "low-SNR query")]
    t = np.arange(wf.shape[1]) / 30.0
    fig, axes = plt.subplots(2, len(METHODS), figsize=(11.5, 4.8), sharex=True)
    stats = {}
    for r, (q, qname) in enumerate(queries):
        # channel closest to the origin (= nearest the estimated neuron) of the query
        ch_q = np.argmin(np.where(mask[q], np.linalg.norm(xy[q], axis=1), np.inf))
        pos_q = xy[q, ch_q]
        for c, m in enumerate(METHODS):
            ax = axes[r, c]
            zn = Z[m] / np.linalg.norm(Z[m], axis=1, keepdims=True)
            sim = zn @ zn[q]
            sim[q] = -np.inf
            nn = np.argsort(-sim)[:k]
            same = P["unit"][nn] == P["unit"][q]
            stats[f"{m}/{qname}"] = int(same.sum())
            for i, s in zip(nn, same):
                ch = np.argmin(np.where(mask[i], np.linalg.norm(xy[i] - pos_q, axis=1), np.inf))
                ax.plot(t, wf[i, :, ch], color=COLOR[m] if s else OTHER, lw=1.3,
                        ls="-" if s else "--", zorder=2 if s else 1)
            ax.plot(t, wf[q, :, ch_q], color=INK, lw=1.8, zorder=3)
            ax.set_title(f"{NAME[m]}: {same.sum()}/{k} same unit" if r == 0 else f"{same.sum()}/{k} same unit",
                         fontsize=9)
            if c == 0:
                ax.set_ylabel(f"{qname}\n(SNR {snr[q]:.0f})\nvoltage / noise sd")
            if r == 1:
                ax.set_xlabel("time (ms)")
    axes[0, 0].text(0.98, 0.06, "black: query\ncolour: same unit\ngrey dashed: other unit",
                    transform=axes[0, 0].transAxes, ha="right", fontsize=7.5, color=INK2)
    fig.suptitle(f"C3  The {k} nearest spikes of a query in each representation (channel nearest the neuron)",
                 x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"C3_neighbours.{ext}", dpi=200)
    plt.close(fig)
    return stats


if __name__ == "__main__":
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="stageA")
    ap.add_argument("--tag", default="cmp6")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="stageA/analysis/representation")
    ap.add_argument("--max-spikes", type=int, default=10000)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Z, P, views = load(a.root, a.tag, a.seed, a.max_spikes, dev)
    tsne_grid(Z, P, out)
    R2 = probes(Z, P, out)
    print("C2 held-out R^2:")
    for f, v in R2.items():
        print(f"  {f:8s} " + "  ".join(f"{k} {x:+.2f}" for k, x in v.items()))
    nn = neighbours(Z, P, views, out)
    print("C3 same-unit neighbours:", nn)
    (out / "maps_metrics.json").write_text(json.dumps(dict(probes=R2, neighbours=nn), indent=2))
