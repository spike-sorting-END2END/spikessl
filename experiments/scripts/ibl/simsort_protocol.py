"""
SimSort's own IBL identification protocol (model/compare_with_ceed.py of SimSort-Tetrode), applied to
several representations of our IBL test split, to check that our SimSort embedding reproduces their number
(reported ARI 0.49 +- 0.09 zero-shot; CEED 0.46, CEED + UMAP 0.47) and to compare under their protocol.

  per seed 0..99: np.random.seed(seed); 10 units drawn from the test labels; 100 waveforms per unit
  features: raw embedding ("raw") and UMAP(default) of the embedding ("umap"; SimSort is reported with UMAP)
  GMM(n_components=10, default settings) fitted 20 times, mean ARI; mean +- sd over seeds
Note: their file is CEED's 11-channel IBL dataset of another session; ours is CEED's 400-unit benchmark.

  env -u LD_LIBRARY_PATH .venv/bin/python scripts/ibl/simsort_protocol.py
Output: stageA/analysis/simsort_protocol.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "stageA" / "analysis" / "simsort_protocol.json"
CACHE = ROOT / "stageA" / "ibl"


def one(E, y, seed):
    import umap
    np.random.seed(seed)
    units = np.random.choice(np.unique(y), 10, replace=False)
    idx = np.concatenate([np.random.choice(np.flatnonzero(y == u), 100, replace=False) for u in units])
    X, yy = E[idx], y[idx]
    r = {}
    for name, F in (("raw", X), ("umap", umap.UMAP().fit_transform(X))):
        def fit(F):
            try:
                return GaussianMixture(n_components=10).fit_predict(F)
            except ValueError:  # collapsed points: retry with more regularisation
                return GaussianMixture(n_components=10, reg_covar=1e-3).fit_predict(F)
        r[name] = float(np.mean([adjusted_rand_score(yy, fit(F)) for _ in range(20)]))
    return r


def ours(name):
    import torch
    from evaluate import collect_views, embed
    from spike_dataset import SpikeCache, EvalSpikeDataset
    from train import load_encoder
    wf, xy, mask, _ = collect_views(EvalSpikeDataset(SpikeCache(CACHE, sessions=[2]), origin="com"))
    enc, _ = load_encoder(str(ROOT / "stageA" / "ibl_runs" / name / "encoder.pt"), "cuda" if torch.cuda.is_available() else "cpu")
    return embed(enc, wf, xy, mask, "cuda" if torch.cuda.is_available() else "cpu")


def main():
    from spike_dataset import SpikeCache
    y = np.asarray(SpikeCache(CACHE, sessions=[2]).sessions[2].global_id)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    reps = {n: (lambda n=n: np.load(CACHE / f"emb_{n}.npy")) for n in ("simsort", "simsort_k5", "simsort_grouped", "ceed", "huidurep")}
    reps.update({f"vicreg_weak_s{s}": (lambda s=s: ours(f"vicreg_weak_s{s}")) for s in range(3)})
    for n, get in reps.items():
        if n in res:
            continue
        E = np.asarray(get(), np.float64)
        rs = Parallel(n_jobs=25)(delayed(one)(E, y, s) for s in range(100))
        res[n] = {k: [float(np.mean([r[k] for r in rs])), float(np.std([r[k] for r in rs]))] for k in ("raw", "umap")}
        OUT.write_text(json.dumps(res, indent=1))
        print(n, res[n], flush=True)


if __name__ == "__main__":
    main()
