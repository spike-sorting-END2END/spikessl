"""
IBL test split (session_02, 400 units x 200 spikes): has a representation LOST neuron identity, or does
it keep it in a geometry that density clustering (HDBSCAN, K unknown) cannot use?

Spikes of every unit are split at random into halves A (probe/metric fitting) and B (evaluation).
Labels are used only for diagnosis.

INFORMATION (geometry-agnostic; high => identity is decodable)
  knn_raw      10-NN classifier, cosine, raw 128-d embedding, fit A -> accuracy on B
  lin_raw      multinomial logistic regression on standardised raw embedding, A -> B
  lin_pca10    same on std -> PCA-10 -> std (the clustering input of P4; does PCA-10 drop identity?)
CLUSTERING on B (units with Hungarian accuracy >= 0.8, out of 400; default / best of 18 HDBSCAN settings)
  hdb_pca10    = P4 protocol restricted to half B
  hdb_pca32    more PCs (is 10 dims the bottleneck?)
  km_pca10     K-means with K = 400 given (is "K unknown / density" the bottleneck?)
  hdb_lda10    LDA fitted on A (labels), 10 dims, applied to B: same dimension as P4 but label-chosen
               axes and within-unit-whitened metric. Success here => the identity is there and a LINEAR
               re-shaping makes it density-clusterable.
GEOMETRY on B, PCA-10: sep (median d(centre, nearest centre) / (r_u + r_nn)), width_cv (CV of unit radii)

  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/arcface/diag_ibl_identity.py NAME ...
  NAME: a run in stageA/ibl_runs, or ceed / huidurep (stageA/ibl/emb_<name>.npy)
Output: stageA/analysis/diag_ibl_identity/<NAME>.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import collect_views, embed, unit_accuracy  # noqa: E402
from exp_fair_eval import std_pca, evaluate_features  # noqa: E402
from spike_dataset import SpikeCache, EvalSpikeDataset  # noqa: E402
from train import load_encoder  # noqa: E402

torch.set_num_threads(32)
CACHE, RUNS = ROOT / "stageA" / "ibl", ROOT / "stageA" / "ibl_runs"
OUT = ROOT / "stageA" / "analysis" / "diag_ibl_identity"


def split(y, seed=0):
    rng = np.random.default_rng(seed)
    A = np.zeros(len(y), bool)
    for u in np.unique(y):
        i = np.where(y == u)[0]
        A[rng.choice(i, len(i) // 2, replace=False)] = True
    return A, ~A


def geometry(E, y):
    us = np.unique(y)
    mu = np.stack([E[y == u].mean(0) for u in us])
    r = np.array([np.sqrt(((E[y == u] - mu[i]) ** 2).sum(1).mean()) for i, u in enumerate(us)])
    d = np.linalg.norm(mu[:, None] - mu[None], axis=2); np.fill_diagonal(d, np.inf)
    j = d.argmin(1)
    return dict(sep=float(np.median(d[np.arange(len(us)), j] / (r + r[j]))), width_cv=float(r.std() / r.mean()))


def hdb(X, y):
    s = evaluate_features(X, y)["summary"]
    return dict(default=s["units_ge80_default"], best=s["units_ge80_best"], ari_nn=s["ari_nonnoise_default"])


def run(name, E, y):
    E = np.asarray(E, np.float64)
    A, B = split(y)
    res = {}
    Hn = E / np.linalg.norm(E, axis=1, keepdims=True)
    res["knn_raw"] = KNeighborsClassifier(10, metric="cosine", n_jobs=32).fit(Hn[A], y[A]).score(Hn[B], y[B])
    S = StandardScaler().fit(E[A]).transform(E)
    lr = lambda X: LogisticRegression(max_iter=500, C=1.0).fit(X[A], y[A]).score(X[B], y[B])
    res["lin_raw"] = lr(S)
    P10 = std_pca(E)                                     # P4 input (unsupervised, all spikes)
    res["lin_pca10"] = lr(P10)
    yB = y[B]
    res["hdb_pca10"] = hdb(P10[B], yB)
    res["hdb_pca32"] = hdb(std_pca(E, 32)[B], yB)
    km = KMeans(400, n_init=3, random_state=0).fit_predict(P10[B])
    res["km_pca10"] = dict(units=int((unit_accuracy(yB, km) >= 0.8).sum()), ari=adjusted_rand_score(yB, km))
    lda = LinearDiscriminantAnalysis(n_components=min(10, E.shape[1])).fit(S[A], y[A])
    res["hdb_lda10"] = hdb(StandardScaler().fit_transform(lda.transform(S[B])), yB)
    res["geom_pca10"] = geometry(P10[B], yB)
    print(name, json.dumps(res, default=float), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=1, default=float))


def main():
    sc = SpikeCache(CACHE, sessions=[2])
    y = np.asarray(sc.sessions[2].global_id)
    views = None
    for n in sys.argv[1:]:
        f = CACHE / f"emb_{n}.npy"
        if f.exists():
            E = np.load(f)
        else:
            if views is None:
                views = collect_views(EvalSpikeDataset(sc, origin="com"))
            enc, _ = load_encoder(str(RUNS / n / "encoder.pt"))
            E = embed(enc, *views[:3])
        assert len(E) == len(y)
        run(n, E, y)


if __name__ == "__main__":
    main()
