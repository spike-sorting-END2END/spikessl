"""
Does clustering need the PCA-10 reduction? HDBSCAN (default setting) and the location block (fixed scale 5 um) on
the encoder output h reduced to n = 10, 20, 32 principal components or kept at all 128 dimensions (standardised),
for the main-table objectives on the simulation (existing models, no training).

  features  pca<n>   std -> PCA-n -> std of h (std_pca, as everywhere; n = 10 is the paper's setting)
            raw      std of h (128-d)
            +loc     [E / knn_scale(E), (L - mean L) / 5 um], L = drift-registered COM (loc_fixed_scale)
  metric    units with accuracy >= 0.8 (HDBSCAN min_cluster_size 20)

  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 .venv/bin/python scripts/exp_pca_dims.py
Output: stageA/analysis/pca_dims.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.cluster import HDBSCAN
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    sys.path.insert(0, str(p))
OUT = ROOT / "stageA" / "analysis" / "pca_dims.json"
METHODS = ["simclr", "simclr-tau0.5", "mocov3", "dino", "lejepa", "vicreg", "vicreg-weak"]
DIMS = [10, 20, 32]


def units(X, y):
    from evaluate import unit_accuracy
    return int((unit_accuracy(y, HDBSCAN(min_cluster_size=20).fit_predict(X)) >= 0.8).sum())


def main():
    from evaluate import collect_views, embed
    from exp_fair_eval import std_pca, knn_scale, run_dir, seeds_of
    from exp_loc_features import estimate_drift
    from spike_dataset import SpikeCache, EvalSpikeDataset
    from train import load_encoder
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    cache = SpikeCache(ROOT / "stageA" / "drifting")
    sc = cache.sessions[cache.session_ids[0]]
    wf, xy, mask, lab = collect_views(EvalSpikeDataset(cache, origin="com"), max_n=20000)
    y = np.asarray(lab["global_id"])
    com = np.asarray(sc.loc_com).copy()
    com[:, 1] -= estimate_drift(com[:, 1], np.asarray(sc.amp), np.asarray(sc.frame))
    L = com[lab["index"]]
    Lc = (L - L.mean(0)) / 5.0
    for m in METHODS:
        for s in seeds_of(m)[:3]:
            key = f"{m}_s{s}"
            if key in res:
                continue
            enc, _ = load_encoder(str(run_dir(m, s) / "encoder.pt"), "cpu")
            h = np.asarray(embed(enc, wf, xy, mask, "cpu"), np.float64)
            feats = {f"pca{n}": std_pca(h, n) for n in DIMS}
            feats["raw"] = StandardScaler().fit_transform(h)
            for k in list(feats):
                E = feats[k]
                feats[k + "+loc"] = np.concatenate([E / knn_scale(E), Lc], 1)
            vals = Parallel(n_jobs=len(feats))(delayed(units)(X, y) for X in feats.values())
            res[key] = dict(zip(feats, vals))
            print(key, res[key], flush=True)
            OUT.write_text(json.dumps(res, indent=1))
    cols = [f"pca{n}" for n in DIMS] + ["raw"]
    print(f"\n{'method':16s} " + " ".join(f"{c:>8s}" for c in cols) + " | " + " ".join(f"{c + '+loc':>10s}" for c in cols))
    for m in METHODS:
        rs = [v for k, v in res.items() if k.rsplit("_s", 1)[0] == m]
        if rs:
            print(f"{m:16s} " + " ".join(f"{np.mean([r[c] for r in rs]):8.1f}" for c in cols) + " | " +
                  " ".join(f"{np.mean([r[c + '+loc'] for r in rs]):10.1f}" for c in cols))


if __name__ == "__main__":
    main()
