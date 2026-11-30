"""
Training dynamics and SIGReg-weight dose-response (paper §3.3), computed post hoc from the per-epoch
checkpoints that train.py already keeps (encoder_ep###.pt holds the encoder, the projector and, for
DINO, the prototype head), so nothing is retrained.

Evaluation spikes: the 20 000 un-augmented spikes of exp_fair_eval (simulated drifting session, com origin).
Per checkpoint:
  h space (encoder output, the clustered representation)
    eff_rank_h      exp(entropy of normalised singular values), all spikes (Roy & Vetterli 2007)
    align_view_h    E ||h1 - h2||^2 of two augmented global views of the same held-out spike, L2-normalised h
                    (Wang & Isola 2020 alignment; 2048 spikes from the last 20% of the recording)
    align_unit_h    same, for two different spikes of the same unit (what sorting needs)
    dist_other_h    same, for spikes of different units (ratio align_unit / dist_other: < 1 = units compact)
    unif_h          log E exp(-2 ||h_i - h_j||^2), normalised h, 5000 spikes (lower = more uniform)
  z space (projector output, where the loss acts; not for DINO)
    unif_z, share_same@0.1, share_same@0.5, share_same@own   InfoNCE repulsion on same-unit negatives in
                    random batches of 256 (exp_false_negative_weight.batch_stats); own = run's own tau (SimCLR)
    sigreg_z        SIGReg statistic of z (batch of 2048, fixed slices; models.SIGReg)
  clustering space X = std_pca(h) (what HDBSCAN sees)
    hdb_units / hdb_ari / hdb_ncl / hdb_cov   HDBSCAN(min_cluster_size=20): units with accuracy >= 0.8,
                    ARI over all spikes, number of clusters, coverage (one setting; exp_fair_eval sweeps 18)
    dbcv            DBCV of the ground-truth partition (Moulavi et al. 2014), 30 spikes per unit
    dip_frac / dip_mean   for every unit and its nearest unit (centroid distance in X): spikes of the pair
                    projected on the line joining the centroids, Hartigan dip test; fraction of pairs with
                    p < 0.05 (bimodal = a density gap) and the mean dip statistic

  OPENBLAS_NUM_THREADS=16 env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=6 .venv/bin/python scripts/exp_train_dynamics.py [--only NAME]
Output: stageA/analysis/train_dynamics.json   {run: {seed: {epoch: metrics}}}
"""
from __future__ import annotations

import argparse
import fcntl
import json
import sys
from pathlib import Path

import diptest
import numpy as np
import torch
import torch.nn.functional as F
from hdbscan.validity import validity_index
from joblib import Parallel, delayed
from sklearn.cluster import HDBSCAN
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    sys.path.insert(0, str(p))
from evaluate import collect_views, embed, unit_accuracy  # noqa: E402
from exp_fair_eval import std_pca  # noqa: E402
from exp_false_negative_weight import batch_stats  # noqa: E402
from models import SIGReg, effective_rank  # noqa: E402
from spike_dataset import SpikeCache, EvalSpikeDataset, SSLSpikeDataset  # noqa: E402
from train import load_encoder, load_projector  # noqa: E402

OUT = ROOT / "stageA" / "analysis" / "train_dynamics.json"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
DYN_EPOCHS = [1, 2, 3, 5, 7, 10, 15, 20, 25, 30]
RUNS = {  # name -> (run-folder prefix, tag, epochs)
    "vicreg": ("vicreg", "cmp6", DYN_EPOCHS),
    "lejepa": ("lejepa", "cmp6", DYN_EPOCHS),            # lambda 0.05
    "dino": ("dino", "cmp6", DYN_EPOCHS),
    "simclr-tau0.1": ("simclr", "cmp6", DYN_EPOCHS),
    "simclr-tau0.5": ("simclr", "cmp6tau05", DYN_EPOCHS),
    "simclr-tau0.05": ("simclr", "cmp6tau005", [10, 30]),
    "simclr-tau0.2": ("simclr", "cmp6tau02", [10, 30]),
}
for _l in ("0.01", "0.02", "0.1", "0.2", "0.5", "1.0"):
    RUNS[f"lejepa-lam{_l}"] = ("lejepa", "cmp6lam" + _l.replace(".", ""), [10, 30])
SEEDS = (0, 1, 2)


def run_dir(prefix, tag, s):
    return ROOT / "stageA" / "runs" / f"{prefix}_com_neuron_s{s}_{tag}"


# ---------------------------------------------------------------- geometry
def sq_dist_normed(a, b):
    a, b = F.normalize(torch.as_tensor(a), dim=-1), F.normalize(torch.as_tensor(b), dim=-1)
    return float((a - b).square().sum(-1).mean())


def uniformity(x, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    xt = F.normalize(torch.as_tensor(x[rng.choice(len(x), n, replace=False)], device=DEV).float(), dim=-1)
    d2 = torch.pdist(xt).square()
    return float(torch.log(torch.exp(-2 * d2).mean()))


def pair_index(y, rng, n=20000):
    """Random same-unit and different-unit pairs of distinct spikes."""
    groups = {u: np.flatnonzero(y == u) for u in np.unique(y)}
    us = rng.choice(list(groups), n)
    same = np.array([rng.choice(groups[u], 2, replace=False) for u in us])
    diff = rng.choice(len(y), (n, 2))
    diff = diff[y[diff[:, 0]] != y[diff[:, 1]]]
    return same, diff


# ---------------------------------------------------------------- clustering space
def hdb(X, y):
    lab = HDBSCAN(min_cluster_size=20).fit_predict(X)
    m = lab >= 0
    acc = unit_accuracy(y, lab)
    return dict(hdb_units=int((acc >= 0.8).sum()), hdb_ari=float(adjusted_rand_score(y, lab)),
                hdb_ncl=int(len(np.unique(lab[m]))), hdb_cov=float(m.mean()))


def dbcv(X, y, idx):
    try:
        return float(validity_index(X[idx].astype(np.float64), y[idx]))
    except Exception:                                   # degenerate geometry (e.g. collapse)
        return float("nan")


def dip(X, y, cap=300, seed=0):
    rng = np.random.default_rng(seed)
    us = np.unique(y)
    mu = np.stack([X[y == u].mean(0) for u in us])
    D = ((mu[:, None] - mu[None]) ** 2).sum(-1)
    np.fill_diagonal(D, np.inf)
    stats, pv = [], []
    for a, b in {tuple(sorted((i, int(D[i].argmin())))) for i in range(len(us))}:
        ia, ib = np.flatnonzero(y == us[a]), np.flatnonzero(y == us[b])
        ia = rng.choice(ia, min(cap, len(ia)), replace=False)
        ib = rng.choice(ib, min(cap, len(ib)), replace=False)
        v = mu[b] - mu[a]
        t = X[np.concatenate([ia, ib])] @ (v / (np.linalg.norm(v) + 1e-12))
        d, p = diptest.diptest(t)
        stats.append(d); pv.append(p)
    return dict(dip_frac=float(np.mean(np.array(pv) < 0.05)), dip_mean=float(np.mean(stats)))


def cluster_metrics(h, y, sub):
    X = std_pca(h)
    out = hdb(X, y)
    out["dbcv"] = dbcv(X, y, sub)
    out.update(dip(X, y))
    return out


# ---------------------------------------------------------------- per checkpoint (GPU part)
@torch.no_grad()
def gpu_metrics(ck, ev, views, y, pairs, own_tau):
    enc, _ = load_encoder(str(ck), DEV)
    h = embed(enc, *ev, DEV)
    h1 = embed(enc, *views[0], DEV)
    h2 = embed(enc, *views[1], DEV)
    same, diff = pairs
    r = dict(eff_rank_h=effective_rank(torch.as_tensor(h[:8192], device=DEV)),
             align_view_h=sq_dist_normed(h1, h2),
             align_unit_h=sq_dist_normed(h[same[:, 0]], h[same[:, 1]]),
             dist_other_h=sq_dist_normed(h[diff[:, 0]], h[diff[:, 1]]),
             unif_h=uniformity(h))
    proj = load_projector(str(ck), DEV)
    if proj is not None:
        z = torch.cat([proj(torch.as_tensor(h[k:k + 4096], device=DEV)) for k in range(0, len(h), 4096)])
        torch.manual_seed(0)
        r["sigreg_z"] = float(SIGReg().to(DEV)(z[torch.randperm(len(z), device=DEV)[:2048]]))
        zn = F.normalize(z, dim=-1).cpu().numpy()
        r["unif_z"] = uniformity(zn)
        for name, tau in (("0.1", 0.1), ("0.5", 0.5), ("own", own_tau)):
            if tau is not None:
                r[f"share_same@{name}"] = batch_stats(zn, y, tau, n_batches=30)["share_same"]
    return h, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help="subset of RUNS")
    ap.add_argument("--n-jobs", type=int, default=12, help="CPU processes for the clustering metrics")
    a = ap.parse_args()

    cache = SpikeCache(ROOT / "stageA" / "drifting")
    wf, xy, mask, lab = collect_views(EvalSpikeDataset(cache, origin="com"), max_n=20000)
    y = np.asarray(lab["global_id"])
    rng = np.random.default_rng(0)
    pairs = pair_index(y, rng)
    sub = np.concatenate([rng.choice(np.flatnonzero(y == u), min(30, int((y == u).sum())), replace=False)
                          for u in np.unique(y)])        # DBCV: 30 spikes per unit (needs >= 2 per unit)

    # two augmented global views of 2048 held-out spikes (default cmp6 augmentations, fixed seed)
    ssl = SSLSpikeDataset(cache, time_range=(0.8, 1.0), origin="com", n_local=0, seed=0)
    batch = ssl.collate_fn([ssl[int(k)] for k in np.random.default_rng(1).choice(len(ssl), 2048, replace=False)])
    views = [tuple(t.numpy() for t in batch["global_views"][g]) for g in (0, 1)]

    names = a.only or list(RUNS)
    todo = []                                           # (name, seed, epoch, ckpt, tau)
    for name in names:
        prefix, tag, epochs = RUNS[name]
        for s in SEEDS:
            d = run_dir(prefix, tag, s)
            if not (d / "config.json").exists():
                print("missing", d.name, flush=True)
                continue
            tau = json.loads((d / "config.json").read_text())["model_kwargs"].get("tau") if prefix == "simclr" else None
            for ep in epochs:
                ck = d / f"encoder_ep{ep:03d}.pt"
                if ck.exists():
                    todo.append((name, s, ep, ck, tau))

    done = json.loads(OUT.read_text()) if OUT.exists() else {}
    todo = [t for t in todo if str(t[2]) not in done.get(t[0], {}).get(str(t[1]), {})]
    print(f"{len(todo)} checkpoints to evaluate", flush=True)

    # GPU metrics sequentially, clustering metrics in a CPU pool, in chunks (results saved per chunk)
    chunk = a.n_jobs * 2
    for c in range(0, len(todo), chunk):
        part = todo[c:c + chunk]
        hs, rs = [], []
        for name, s, ep, ck, tau in part:
            h, r = gpu_metrics(ck, (wf, xy, mask), views, y, pairs, tau)
            hs.append(h); rs.append(r)
        cms = Parallel(n_jobs=a.n_jobs)(delayed(cluster_metrics)(h, y, sub) for h in hs)
        with open(OUT.with_suffix(".lock"), "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            done = json.loads(OUT.read_text()) if OUT.exists() else {}
            for (name, s, ep, _, _), r, cm in zip(part, rs, cms):
                r.update(cm)
                done.setdefault(name, {}).setdefault(str(s), {})[str(ep)] = r
                print(name, s, ep, {k: round(v, 3) for k, v in r.items()}, flush=True)
            OUT.write_text(json.dumps(done, indent=1))


if __name__ == "__main__":
    main()
