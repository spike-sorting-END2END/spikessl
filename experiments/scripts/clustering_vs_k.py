"""
Does density clustering of contrastive embeddings only work when few units are present?

  python scripts/clustering_vs_k.py --root stageA --tag cmp6 --out stageA/analysis/clustering_vs_k

CEED / HuiduRep evaluate on random subsets of 10-15 units. Here: draw K random GT units
(K = 5 ... 100, 20 draws per K; K = 100 is all units), cluster their spikes with HDBSCAN
(K unknown) and GMM (K given), report ARI and per-unit accuracy. Same features pipeline as
evaluate.py (embedding -> PCA(10) -> standardise).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

METHODS = ["simclr", "dcl", "dino", "vicreg", "lejepa"]
KS = [5, 10, 15, 20, 30, 50, 100]


def cluster_subset(X, y, k_true, seed):
    from sklearn.cluster import HDBSCAN
    from sklearn.mixture import GaussianMixture
    from sklearn.metrics import adjusted_rand_score
    from evaluate import combine, unit_accuracy
    Xc = combine(X, max_dims=10)
    lab_h = HDBSCAN(min_cluster_size=20).fit_predict(Xc)
    lab_g = GaussianMixture(k_true, covariance_type="full", random_state=seed, reg_covar=1e-4).fit_predict(Xc)
    return dict(hdbscan_ari=adjusted_rand_score(y, lab_h), hdbscan_acc=float(unit_accuracy(y, lab_h).mean()),
                gmm_ari=adjusted_rand_score(y, lab_g), gmm_acc=float(unit_accuracy(y, lab_g).mean()),
                hdbscan_nclusters=int(lab_h.max() + 1), hdbscan_noise=float((lab_h < 0).mean()))


def main(a):
    import torch
    from spike_dataset import SpikeCache, EvalSpikeDataset
    from evaluate import collect_views, embed, pca_features
    from train import load_encoder
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for cond in a.conditions:
        cache = SpikeCache(Path(a.root) / cond)
        sc = cache.sessions[cache.session_ids[0]]
        wf, xy, mask, lab = collect_views(EvalSpikeDataset(cache, origin="com"), max_n=a.max_spikes, seed=0)
        y = lab["global_id"]
        feats = {"pca": {0: pca_features(sc, lab["index"], lab["frame"] < np.quantile(lab["frame"], 0.8))}}
        for m in METHODS:
            feats[m] = {}
            for s in a.seeds:
                enc, _ = load_encoder(str(Path(a.root) / "runs" / f"{m}_com_neuron_s{s}_{a.tag}" / "encoder.pt"), dev)
                feats[m][s] = embed(enc, wf, xy, mask, dev)
        units = np.unique(y)
        for name, per_seed in feats.items():
            for s, X in per_seed.items():
                for k in KS:
                    draws = 1 if k >= len(units) else a.draws
                    rng = np.random.default_rng(1000 * k + s)
                    rows = []
                    for d in range(draws):
                        sub = units if k >= len(units) else rng.choice(units, k, replace=False)
                        q = np.isin(y, sub)
                        rows.append(cluster_subset(X[q], y[q], len(sub), seed=d))
                    key = f"{cond}/{name}/s{s}/K{k}"
                    results[key] = {m: float(np.mean([r[m] for r in rows])) for m in rows[0]}
                    print(key, " ".join(f"{m} {v:.3f}" for m, v in results[key].items()), flush=True)
        (out / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="stageA")
    ap.add_argument("--tag", default="cmp6")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--conditions", nargs="+", default=["drifting", "static"])
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--max-spikes", type=int, default=20000)
    ap.add_argument("--out", default="stageA/analysis/clustering_vs_k")
    main(ap.parse_args())
