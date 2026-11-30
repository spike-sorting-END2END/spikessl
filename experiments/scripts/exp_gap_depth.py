"""
Does SIGReg fill the gaps between units? (arXiv Part I, Sections 5-6: "SIGReg shapes, VICReg only scales")

SIGReg matches every 1-D projection of z to N(0, 1), i.e. it pulls the whole distribution towards an isotropic
Gaussian, which has no low-density gaps; VICReg only bounds the variance of each dimension and decorrelates them.
This script measures, on the encoder output h of trained models (no training here), how deep the density gaps
between neighbouring units are and how Gaussian h is.

Data: the 20 000 evaluation spikes of the simulated test recording (as exp_fair_eval), h -> std -> PCA-10 -> std
(the clustering space).
  gap depth   for every unit, its nearest unit by distance between unit means; density at a point is estimated
              from the distance to its k-th nearest spike (k = 10), rho ~ r_k^-d. Depth ratio = density at the
              midpoint of the two means / geometric mean of the densities at the two means (1 = no gap, smaller
              = deeper gap). Reported: median log10 ratio over pairs, and the share of pairs whose midpoint
              density exceeds half of the centre density ("filled gaps", ratio > 0.5).
  Gaussianity mean Epps-Pulley statistic of 256 random 1-D projections of whitened h (what SIGReg minimises;
              representation_analysis.sigreg_stat), lower = closer to an isotropic Gaussian.
  within share, spread CV as in tab:cluster (for reference).

  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=16 .venv/bin/python scripts/exp_gap_depth.py
Output: stageA/analysis/gap_depth.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    sys.path.insert(0, str(p))
OUT = ROOT / "stageA" / "analysis" / "gap_depth.json"
METHODS = ["vicreg-weak", "lejepa-weak", "vicreg", "lejepa", "vicreg-e270", "lejepa-e270", "vicreg-weak-e270"]
K = 10


def gap_depth(X, y):
    units = np.unique(y)
    mu = np.stack([X[y == u].mean(0) for u in units])
    d = np.linalg.norm(mu[:, None] - mu[None], axis=2)
    np.fill_diagonal(d, np.inf)
    nn_unit = d.argmin(1)
    pairs = {tuple(sorted((i, int(j)))) for i, j in enumerate(nn_unit)}
    knn = NearestNeighbors(n_neighbors=K).fit(X)
    dim = X.shape[1]

    def log_rho(P):
        r = knn.kneighbors(P)[0][:, -1]
        return -dim * np.log10(r)

    a = np.array([p[0] for p in pairs]); b = np.array([p[1] for p in pairs])
    lr_mid = log_rho((mu[a] + mu[b]) / 2)
    lr_c = (log_rho(mu[a]) + log_rho(mu[b])) / 2
    ratio = lr_mid - lr_c                                   # log10 density ratio, midpoint vs centres
    return dict(n_pairs=int(len(pairs)), median_log10_ratio=float(np.median(ratio)),
                filled_share=float(np.mean(ratio > np.log10(0.5))))


def geometry(X, y):
    units = np.unique(y)
    w = np.array([X[y == u].var(0).sum() for u in units])
    return dict(within_share=float(np.mean([((X[y == u] - X[y == u].mean(0)) ** 2).sum(1).mean() for u in units])
                                   / ((X - X.mean(0)) ** 2).sum(1).mean()),
                spread_cv=float(w.std() / w.mean()))


def main():
    from evaluate import collect_views, embed
    from exp_fair_eval import std_pca, run_dir, seeds_of
    from representation_analysis import sigreg_stat, whiten
    from spike_dataset import SpikeCache, EvalSpikeDataset
    from train import load_encoder
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    wf, xy, mask, lab = collect_views(EvalSpikeDataset(SpikeCache(ROOT / "stageA" / "drifting"), origin="com"),
                                      max_n=20000)
    y = np.asarray(lab["global_id"])
    for m in METHODS:
        for s in seeds_of(m):
            key = f"{m}_s{s}"
            if key in res:
                continue
            enc, _ = load_encoder(str(run_dir(m, s) / "encoder.pt"), "cpu")
            h = np.asarray(embed(enc, wf, xy, mask, "cpu"), np.float64)
            X = std_pca(h)
            r = dict(**gap_depth(X, y), **geometry(X, y), gaussianity=sigreg_stat(whiten(h)[:10000]))
            res[key] = r
            print(key, {k: round(v, 3) for k, v in r.items()}, flush=True)
            OUT.write_text(json.dumps(res, indent=1))
    for m in METHODS:
        rs = [v for k, v in res.items() if k.rsplit("_s", 1)[0] == m]
        if rs:
            print(f"{m:12s} n={len(rs)} " + " ".join(f"{k} {np.mean([r[k] for r in rs]):.3f}" for k in rs[0]))


if __name__ == "__main__":
    main()
