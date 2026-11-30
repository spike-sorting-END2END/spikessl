"""
What does the projector buffer, and what does SIGReg want from clusters?

  python scripts/projector_analysis.py --root stageA --out stageA/analysis/projector

Toy (no training data)
  P1  SIGReg penalty for K clusters vs their separation: what SIGReg wants between clusters
  P2  toy LeJEPA in 2-D: free points, an invariance term pulling each point to its cluster
      mean, plus SIGReg; the configuration the loss settles into for K = 2, 8, 64

Trained runs (static session, com origin, seeds 0 and 1)
  lj_proj  LeJEPA, SIGReg on the projector output (paper default)
  lj_emb   LeJEPA, SIGReg on the encoder output
  vr_proj  VICReg (projector-based, for comparison)
  For the encoder output h and the projector output z = proj(h):
    information   kNN / HDBSCAN / GMM on GT units, linear-probe R^2 of SNR, x, distance z
    invariance    cosine similarity of two augmented views of the same spike vs two spikes of
                  the same unit vs different units
    geometry      SIGReg statistic (global scale / whitened), top-PC variance share, eff. rank
  P3  h vs z side by side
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

from representation_analysis import (COLOR, INK, INK2, MUTED, SURF, OTHER, sigreg_stat, global_scale,
                                     whiten, eff_rank, label_line_ends)

RUNS = [("lj_proj", "lejepa", "LeJEPA, SIGReg on projector (default)"),
        ("lj_noproj", "lejepa", "LeJEPA without projector (both terms on encoder output; z = h)"),
        ("lj_emb", "lejepa", "LeJEPA, SIGReg on encoder output, invariance on projector (ill-posed)"),
        ("vr_proj", "vicreg", "VICReg (projector)")]


# ==========================================================================
# Toy
# ==========================================================================
def p1_separation(out):
    seps = [0, 1, 2, 3, 4, 6, 8]
    fig, ax = plt.subplots(figsize=(6.0, 3.5))
    ends, res = [], {}
    for k, c in [(2, INK), (64, "#7a7873")]:
        vals = []
        for s in seps:
            r = np.random.default_rng(0)
            dirs = r.standard_normal((k, 32))
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
            centres = dirs * s / 2 * (1 if k == 2 else 1)
            if k == 2:
                centres = np.stack([dirs[0] * s / 2, -dirs[0] * s / 2])
            x = centres[r.integers(k, size=4096)] + r.standard_normal((4096, 32))
            vals.append(sigreg_stat(global_scale(x)))
        res[k] = vals
        ax.plot(seps, vals, color=c, marker="o", ms=4)
        ends.append((seps[-1], vals[-1], f"{k} clusters", c))
    ax.set_yscale("log")
    ax.set_xlabel("distance between cluster centres (in units of within-cluster sd)")
    ax.set_ylabel("SIGReg statistic")
    ax.set_xlim(-0.3, 10.5)
    ax.set_title("P1  SIGReg penalises the gap between 2 clusters, far less with 64", loc="left")
    fig.tight_layout()
    label_line_ends(ax, ends)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"P1_two_clusters_separation.{ext}", dpi=200)
    plt.close(fig)
    return dict(separation=seps, **{f"K{k}": v for k, v in res.items()})


def p2_toy_lejepa(out, steps=1500, lamb=0.05, n=2048):
    """Points are free parameters. Invariance pulls each point towards its cluster mean
    (stand-in for 'spikes of one unit look alike'); SIGReg acts on the whole cloud."""
    import torch
    from models import SIGReg
    torch.manual_seed(0)
    sig = SIGReg(num_slices=64)
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.8))
    res = {}
    for ax, k in zip(axes, (2, 8, 64)):
        g = torch.Generator().manual_seed(k)
        lab = torch.randint(k, (n,), generator=g)
        centres = torch.randn(k, 2, generator=g) * 3
        x = (centres[lab] + 0.05 * torch.randn(n, 2, generator=g)).requires_grad_(True)
        opt = torch.optim.Adam([x], lr=0.02)
        onehot = torch.nn.functional.one_hot(lab, k).float()
        for _ in range(steps):
            mean = (onehot.t() @ x) / onehot.sum(0)[:, None]
            inv = (x - mean[lab]).square().sum(1).mean()
            loss = (1 - lamb) * inv + lamb * sig(x)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            xf = x.numpy()
            mean = (onehot.t() @ x / onehot.sum(0)[:, None]).numpy()
            within = float(np.mean(np.sum((xf - mean[lab.numpy()]) ** 2, 1)))
            between = float(np.mean(np.sum((mean - xf.mean(0)) ** 2, 1)))
            final_sig = float(sig(x))
        res[k] = dict(within_var=within, between_var=between, sigreg=final_sig)
        if k == 2:
            for j, c in enumerate((COLOR["lejepa"], COLOR["vicreg"])):
                q = lab.numpy() == j
                ax.scatter(xf[q, 0], xf[q, 1], s=3, color=c, lw=0, rasterized=True)
        else:
            ax.scatter(xf[:, 0], xf[:, 1], s=3, color=OTHER, lw=0, rasterized=True)
            for j, c in enumerate((COLOR["lejepa"], COLOR["vicreg"])):
                q = lab.numpy() == j
                ax.scatter(xf[q, 0], xf[q, 1], s=4, color=c, lw=0, rasterized=True)
        th = np.linspace(0, 2 * np.pi, 200)
        ax.plot(2 * np.cos(th), 2 * np.sin(th), color=MUTED, lw=0.8, ls="--")
        ax.set_aspect("equal")
        ax.set_xlim(-3.8, 3.8); ax.set_ylim(-3.8, 3.8)
        ax.set_title(f"K = {k}: within-cluster var {within:.2f}, between {between:.2f}")
    axes[0].text(1.45, -3.4, "dashed: 2 sd of N(0, I)", fontsize=7.5, color=INK2)
    fig.suptitle("P2  Toy LeJEPA: points pulled to their cluster mean (invariance) + SIGReg on the whole cloud. "
                 "Coloured: two clusters", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"P2_toy_lejepa.{ext}", dpi=200)
    plt.close(fig)
    return res


# ==========================================================================
# Trained runs
# ==========================================================================
def embed_both(enc, proj, views, device):
    import torch
    wf, xy, mask = views
    hs, zs = [], []
    with torch.no_grad():
        for s in range(0, len(wf), 1024):
            h = enc(*(torch.from_numpy(a[s:s + 1024]).to(device) for a in (wf, xy, mask)))
            hs.append(h.cpu().numpy())
            zs.append(proj(h).cpu().numpy())
    return np.concatenate(hs).astype(np.float64), np.concatenate(zs).astype(np.float64)


def analyse_space(X, y, props, views_sets, which, enc, proj, device):
    from evaluate import knn_accuracy, clustering_metrics, combine
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    frame = props["frame"]
    ref = frame < np.quantile(frame, 0.8)
    r = dict(knn=float(knn_accuracy(X[ref], y[ref], X[~ref], y[~ref])))
    cm = clustering_metrics(combine(X, max_dims=10), y)
    r.update(hdbscan=float(cm["hdbscan_acc"]), gmm=float(cm["gmm_acc"]))
    rng = np.random.default_rng(0)
    tr = np.zeros(len(y), bool)
    tr[rng.permutation(len(y))[: len(y) // 2]] = True
    Xs = StandardScaler().fit_transform(X)
    for key in ("snr", "x", "z"):
        t = np.log10(props[key]) if key == "snr" else props[key]
        r[f"r2_{key}"] = float(RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(Xs[tr], t[tr]).score(Xs[~tr], t[~tr]))
    ev = np.sort(np.linalg.eigvalsh(np.cov((X - X.mean(0)).T)))[::-1]
    r.update(sigreg_global=sigreg_stat(global_scale(X)), sigreg_whitened=sigreg_stat(whiten(X)),
             top1_share=float(ev[0] / ev.sum()), eff_rank=eff_rank(X), dim=X.shape[1])
    # invariance: two augmented views of the same spike vs other spikes
    E = {}
    for name, v in views_sets.items():
        if name.startswith("_"):
            continue
        h, z = embed_both(enc, proj, v, device)
        e = h if which == "h" else z
        E[name] = e / np.linalg.norm(e, axis=1, keepdims=True)
    yv = views_sets["_y"]
    same_spike = float(np.mean(np.sum(E["g1"] * E["g2"], 1)))
    same_spike_local = float(np.mean(np.sum(E["g1"] * E["l1"], 1)))
    perm = rng.permutation(len(yv))
    sim = np.sum(E["g1"] * E["g2"][perm], 1)
    same_unit = yv == yv[perm]
    # same-unit pairs of different spikes
    pairs_su = []
    for u in np.unique(yv):
        idx = np.where(yv == u)[0]
        if len(idx) > 1:
            pairs_su += list(zip(idx[:-1], idx[1:]))
    a, b = np.array(pairs_su).T
    r.update(view_cos=same_spike, view_cos_local=same_spike_local,
             unit_cos=float(np.mean(np.sum(E["g1"][a] * E["g2"][b], 1))),
             other_cos=float(np.mean(sim[~same_unit])))
    return r


def trained(root, seeds, out, device, n_views=3000, max_spikes=10000):
    import torch
    from spike_dataset import SpikeCache, EvalSpikeDataset, SSLSpikeDataset
    from evaluate import collect_views
    from train import load_encoder, load_projector

    cache = SpikeCache(Path(root) / "static")
    sc = cache.sessions[cache.session_ids[0]]
    wf, xy, mask, lab = collect_views(EvalSpikeDataset(cache, origin="com"), max_n=max_spikes, seed=0)
    y = lab["global_id"]
    idx = lab["index"]
    gt = np.asarray(sc.gt_loc)[idx]
    props = dict(frame=lab["frame"], snr=np.asarray(sc.amp)[idx], x=gt[:, 0], z=gt[:, 2])

    # augmented views (same augmentation as training) for the invariance test
    ssl = SSLSpikeDataset(cache, origin="com", seed=123)
    rng = np.random.default_rng(1)
    pick = rng.choice(len(ssl), n_views, replace=False)
    items = [ssl[int(k)] for k in pick]
    batch = ssl.collate_fn(items)
    to_np = lambda v: tuple(t.numpy() for t in v)
    views_sets = dict(g1=to_np(batch["global_views"][0]), g2=to_np(batch["global_views"][1]),
                      l1=to_np(batch["local_views"][0]), _y=batch["global_id"].numpy())

    results = {}
    for tag, method, label in RUNS:
        per_seed = []
        for s in seeds:
            ck = Path(root) / "runs" / f"{method}_com_neuron_s{s}_{tag}" / "encoder.pt"
            enc, _ = load_encoder(str(ck), device)
            proj = load_projector(str(ck), device) or torch.nn.Identity()
            h, z = embed_both(enc, proj, (wf, xy, mask), device)
            vs = {k: v for k, v in views_sets.items()}
            per_seed.append({sp: analyse_space(X, y, props, vs, sp, enc, proj, device)
                             for sp, X in (("h", h), ("z", z))})
        results[tag] = {sp: {k: float(np.mean([ps[sp][k] for ps in per_seed])) for k in per_seed[0][sp]}
                        for sp in ("h", "z")}
        results[tag]["_sd"] = {sp: {k: float(np.std([ps[sp][k] for ps in per_seed])) for k in per_seed[0][sp]}
                               for sp in ("h", "z")}

    # P3: h vs z, metrics on a 0-1 scale
    metrics = [("knn", "kNN"), ("hdbscan", "HDBSCAN"), ("gmm", "GMM"), ("r2_snr", "R² SNR"),
               ("r2_x", "R² x"), ("r2_z", "R² dist. z"), ("view_cos", "same spike,\n2 views"),
               ("unit_cos", "same unit,\n2 spikes"), ("other_cos", "different\nunits")]
    fig, axes = plt.subplots(len(RUNS), 1, figsize=(10.5, 10.0), sharex=True)
    xs = np.arange(len(metrics))
    for ax, (tag, method, label) in zip(axes, RUNS):
        for k, sp in enumerate(("h", "z")):
            vals = [results[tag][sp][m] for m, _ in metrics]
            ax.bar(xs + (k - 0.5) * 0.38, vals, 0.36, color=COLOR[method] if sp == "h" else SURF,
                   edgecolor=COLOR[method], lw=1.2, hatch=None if sp == "h" else "////",
                   label="encoder output h (used for clustering)" if sp == "h" else "projector output z")
        ax.axvline(5.5, color=MUTED, lw=0.8, ls=":")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("value")
        ax.set_title(label, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.42), fontsize=8)
    axes[0].text(2.5, 1.12, "information kept", ha="center", fontsize=8, color=INK2, transform=axes[0].transData)
    axes[0].text(7.0, 1.12, "cosine similarity (invariance)", ha="center", fontsize=8, color=INK2,
                 transform=axes[0].transData)
    axes[-1].set_xticks(xs, [l for _, l in metrics], fontsize=8)
    fig.suptitle("P3  Encoder output h vs projector output z (static session, mean of 2 seeds)",
                 x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"P3_encoder_vs_projector.{ext}", dpi=200)
    plt.close(fig)
    return results


if __name__ == "__main__":
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="stageA")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--out", default="stageA/analysis/projector")
    ap.add_argument("--toy-only", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = dict(P1=p1_separation(out), P2=p2_toy_lejepa(out))
    print("P1:", res["P1"])
    print("P2:", res["P2"])
    if not a.toy_only:
        res["trained"] = trained(a.root, a.seeds, out, dev)
        keys = ["knn", "hdbscan", "gmm", "r2_snr", "r2_x", "r2_z", "view_cos", "view_cos_local", "unit_cos",
                "other_cos", "sigreg_global", "sigreg_whitened", "top1_share", "eff_rank", "dim"]
        for tag, _, label in RUNS:
            print(f"\n{label}")
            for sp in ("h", "z"):
                print(f"  {sp}: " + "  ".join(f"{k} {res['trained'][tag][sp][k]:.3f}" for k in keys))
    (out / "projector_metrics.json").write_text(json.dumps(res, indent=2, default=float))
