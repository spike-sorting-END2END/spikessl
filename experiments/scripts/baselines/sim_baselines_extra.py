"""
Missing simulation entries of the main table (arXiv Part I, tab:main) for the published representations:
linear probe and GMM (K given) for CEED and HuiduRep retrained on our simulation (embeddings already in
stageA/raw/emb_{ceedsim,huidurepsim}_s<seed>.npy), and every column for SimSort, whose released identifier
(supervised on BBP tetrode simulations) is applied zero-shot, as on IBL (scripts/ibl/embed_simsort_ibl.py).

SimSort input: the 20 000 evaluation spikes in CEED format (stageA/raw/eval_spikes.npz: 21 channels, 121 samples,
peak at 42), samples 20:70, 4 channels around the peak, per-batch rank-8 SVD reconstruction over batches of 256
spikes that mix units (as in SimSort's sorting pipeline). Two input scales: as cached (noise-normalised) and
rescaled to the median peak-channel amplitude of the IBL test set (as emb_ceed_scaled).

Metrics, as in the main table:
  probe  logistic regression on standardised h, random half of every unit's spikes (exp_linear_probe, raw_random)
  gmm    full-covariance GMM with the true K on std -> PCA-10 -> std (evaluate.clustering_metrics via combine)
  kmeans k-means with the true K on the same features (n_init 10; as exp_kmeans_eval)
  hdb    HDBSCAN default and best of 18 settings on std_pca (exp_fair_eval.evaluate_features)
  loc5   HDBSCAN default on [E / knn_scale(E), (L - mean L) / 5 um], L = drift-registered COM (loc_fixed_scale)

  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=6 OMP_NUM_THREADS=8 .venv/bin/python scripts/baselines/sim_baselines_extra.py
Output: stageA/raw/emb_simsortsim{,_scaled}.npy, stageA/analysis/sim_baselines.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from joblib import Parallel, delayed
from sklearn.cluster import HDBSCAN
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts", ROOT / "scripts" / "ibl"):
    sys.path.insert(0, str(p))
RAW = ROOT / "stageA" / "raw"
OUT = ROOT / "stageA" / "analysis" / "sim_baselines.json"


def embed_simsort():
    from embed_simsort_ibl import GRU, CKPT, reconstruct
    X0 = np.load(RAW / "eval_spikes.npz")["snippets"].astype(np.float32)
    ibl = np.asarray(np.load(ROOT / "external" / "CEED-data" / "IBL_400neuron_200spike_dataset" / "spikes_test.npy",
                             mmap_mode="r")[:5000])
    scale = float(np.median(np.ptp(ibl[:, 10], -1)) / np.median(np.ptp(X0[:, 10], -1)))
    model = GRU(input_size=4, hidden_size=512, num_layers=1).to("cuda")
    model.load_state_dict(torch.load(CKPT, map_location="cuda", weights_only=True)["model_state_dict"])
    model.eval()
    order = np.random.default_rng(0).permutation(len(X0))
    for name, s in (("simsortsim", 1.0), ("simsortsim_scaled", scale)):
        X = np.ascontiguousarray((X0 * s)[:, 8:12, 20:70].transpose(0, 2, 1))       # (N, 50, 4), peak at index 10
        E = np.zeros((len(X), 512), np.float32)
        with torch.no_grad():
            for i in range(0, len(X), 256):
                j = order[i:i + 256]
                E[j] = model(reconstruct(torch.from_numpy(X[j]).cuda(), k=8)).cpu().numpy()
        np.save(RAW / f"emb_{name}.npy", E)
        print(name, "scale", round(s, 3), E.shape, "finite", bool(np.isfinite(E).all()), flush=True)


def metrics(E, y, rand, L):
    from evaluate import clustering_metrics, combine, unit_accuracy
    from exp_fair_eval import std_pca, evaluate_features, knn_scale
    E = np.asarray(E, np.float64)
    Xs = StandardScaler().fit_transform(E)
    probe = float(LogisticRegression(max_iter=3000).fit(Xs[rand], y[rand]).score(Xs[~rand], y[~rand]))
    gmm = clustering_metrics(combine(E, max_dims=10), y)["gmm_units_ge80"]
    Ep = std_pca(E)
    sm = evaluate_features(Ep, y)["summary"]
    Xl = np.concatenate([Ep / knn_scale(Ep), (L - L.mean(0)) / 5.0], 1)
    loc5 = int((unit_accuracy(y, HDBSCAN(min_cluster_size=20).fit_predict(Xl)) >= 0.8).sum())
    from sklearn.cluster import KMeans                  # as exp_kmeans_eval (K given, PCA-10, n_init 10)
    km = int((unit_accuracy(y, KMeans(len(np.unique(y)), n_init=10, random_state=0).fit_predict(Ep)) >= 0.8).sum())
    return dict(probe=probe, gmm=gmm, kmeans=km, hdb=sm["units_ge80_default"], hdb_best=sm["units_ge80_best"], loc5=loc5)


def main():
    from exp_loc_features import estimate_drift
    from spike_dataset import SpikeCache
    if not (RAW / "emb_simsortsim.npy").exists():
        embed_simsort()
    z = np.load(RAW / "eval_spikes.npz")
    y, idx = np.asarray(z["unit"]), np.asarray(z["index"])
    rng = np.random.default_rng(0)                       # random half of every unit -> train (exp_linear_probe)
    rand = np.zeros(len(y), bool)
    for u in np.unique(y):
        i = np.flatnonzero(y == u)
        rand[rng.permutation(i)[: len(i) // 2]] = True
    sc = SpikeCache(ROOT / "stageA" / "drifting").sessions[0]
    com = np.asarray(sc.loc_com).copy()
    com[:, 1] -= estimate_drift(com[:, 1], np.asarray(sc.amp), np.asarray(sc.frame))
    L = com[idx]
    names = [f"{m}_s{s}" for m in ("ceedsim", "huidurepsim") for s in range(5)] + ["simsortsim", "simsortsim_scaled"]
    names = [n for n in names if (RAW / f"emb_{n}.npy").exists()]
    res = Parallel(n_jobs=6)(delayed(metrics)(np.load(RAW / f"emb_{n}.npy"), y, rand, L) for n in names)
    out = dict(zip(names, res))
    OUT.write_text(json.dumps(out, indent=1))
    for m in ("ceedsim", "huidurepsim", "simsortsim", "simsortsim_scaled"):
        rs = [v for k, v in out.items() if k == m or k.startswith(m + "_s")]
        print(f"{m:20s} n={len(rs)} " + " ".join(f"{k} {np.mean([r[k] for r in rs]):.3f}" for k in rs[0]))


if __name__ == "__main__":
    main()
