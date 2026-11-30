"""
Can the embedding separate units that the location block cannot (spatial neighbours)?

The location block separates units far apart on the probe; what is left for the embedding is
pairs of units with nearby centres. For every pair of units whose mean loc_com differ by < R um,
5-fold logistic-regression accuracy (balanced classes) of unit identity from the clustering space
(std -> PCA-10 for our models, raw 5-d for CEED). Session_02, 20k random spikes (as the footprint probe).

  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/ibl/near_pair_test.py
Output: stageA/analysis/near_pair_test.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts"):
    sys.path.insert(0, str(p))
from evaluate import collect_views, embed  # noqa: E402
from exp_fair_eval import std_pca  # noqa: E402
from spike_dataset import SpikeCache, EvalSpikeDataset  # noqa: E402
from train import load_encoder  # noqa: E402

torch.set_num_threads(32)
CACHE, RUNS = ROOT / "stageA" / "ibl", ROOT / "stageA" / "ibl_runs"
OUT = ROOT / "stageA" / "analysis" / "near_pair_test.json"
MODELS = (["ceed"] + [f"vicreg_weak_s{s}" for s in range(3)] + ["joint_supcon_l1_s0"]
          + [f"vicreg_weak_nocoords_s{s}" for s in range(3)])
BANDS = [(0, 15), (15, 30), (30, 60)]


def main():
    ds = EvalSpikeDataset(SpikeCache(CACHE, sessions=[2]), origin="com")
    wf, xy, mask, lab = collect_views(ds, max_n=20000)
    y, idx = lab["global_id"], lab["index"]
    L = np.asarray(ds.cache.sessions[2].loc_com, np.float64)[idx]
    us = np.unique(y)
    C = np.array([L[y == u].mean(0) for u in us])
    D = np.linalg.norm(C[:, None] - C[None], axis=-1)
    pairs = {b: [(i, j) for i in range(len(us)) for j in range(i + 1, len(us)) if b[0] <= D[i, j] < b[1]]
             for b in BANDS}
    rng = np.random.default_rng(0)
    pairs = {b: [p for p in rng.permutation(np.array(v))[:300]] for b, v in pairs.items()}
    print({f"{b}": len(v) for b, v in pairs.items()}, flush=True)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for m in (sys.argv[1:] or MODELS):
        if m in res:
            continue
        if m == "ceed":
            X = np.load(CACHE / "emb_ceed.npy")[idx].astype(np.float64)
        else:
            enc, _ = load_encoder(str(RUNS / m / "encoder.pt"))
            X = std_pca(np.asarray(embed(enc, wf, xy, mask), np.float64))
        X = StandardScaler().fit_transform(X)
        r = {}
        for b, ps in pairs.items():
            acc = []
            for i, j in ps:
                s = np.isin(y, [us[i], us[j]])
                acc.append(cross_val_score(LogisticRegression(max_iter=500, class_weight="balanced"),
                                           X[s], y[s] == us[i], cv=5, scoring="balanced_accuracy").mean())
            acc = np.array(acc)
            r[f"{b[0]}-{b[1]}um"] = {"mean_acc": float(acc.mean()), "frac_ge95": float((acc >= 0.95).mean()),
                                     "n_pairs": len(acc)}
        res[m] = r
        print(m, json.dumps(r), flush=True)
        OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
