"""
Why does CEED gain so much from the location block on IBL P4? Two checks, CPU only.

1. Location-block weight: our P4 + location (iter3) with the embedding at PCA-10 (as in eval_ibl.py),
   at PCA-5 (CEED is 5-d, so the 2-d location block has a larger share of the distance), and at PCA-10
   with the location block up-weighted by sqrt(10/5) (same per-dimension share as CEED, more embedding dims).
2. How much absolute location h already encodes: 5-fold ridge R^2 of loc_com (x, y) from the embedding.

  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/ibl/loc_weight_test.py
Output: stageA/analysis/loc_weight_test.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import HDBSCAN
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts"):
    sys.path.insert(0, str(p))
from evaluate import collect_views, embed  # noqa: E402
from exp_fair_eval import std_pca, evaluate_features, DEFAULT  # noqa: E402
from exp_loc_features import within_std  # noqa: E402
from spike_dataset import SpikeCache, EvalSpikeDataset  # noqa: E402
from train import load_encoder  # noqa: E402

torch.set_num_threads(32)
CACHE, RUNS = ROOT / "stageA" / "ibl", ROOT / "stageA" / "ibl_runs"
OUT = ROOT / "stageA" / "analysis" / "loc_weight_test.json"
MODELS = ["ceed"] + [f"{g}_s{s}" for g in ("vicreg_weak", "joint_supcon_l1") for s in range(3)]
VARIANTS = {"pca10_w1": (10, 1.0), "pca5_w1": (5, 1.0), "pca10_w1.41": (10, 2 ** 0.5)}


def iter3(E, L, w):
    Lc = L - L.mean(0)
    X = np.concatenate([E, StandardScaler().fit_transform(L)], 1)
    for _ in range(3):
        lab = HDBSCAN(min_cluster_size=20).fit_predict(X)
        X = np.concatenate([E / within_std(E, lab), w * Lc / within_std(Lc, lab)], 1)
    return X


def units(X, y):
    rows = evaluate_features(X, y)["sweep"]
    d = [r for r in rows if (r["mcs"], r["ms"]) == DEFAULT][0]
    return {"default": d["units_ge80"], "best": max(r["units_ge80"] for r in rows),
            "n_clusters_default": d["n_clusters"], "coverage_default": d["coverage"]}


def main():
    sc = SpikeCache(CACHE, sessions=[2]).sessions[2]
    y = np.asarray(sc.global_id)
    L = np.asarray(sc.loc_com, np.float64)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    views = None
    for m in (sys.argv[1:] or MODELS):
        if m in res:
            continue
        f = CACHE / f"emb_{m}.npy"
        if f.exists():
            E = np.load(f)
        else:
            if views is None:
                views = collect_views(EvalSpikeDataset(SpikeCache(CACHE, sessions=[2]), origin="com"))
            enc, _ = load_encoder(str(RUNS / m / "encoder.pt"))
            E = embed(enc, *views[:3])
        E = np.asarray(E, np.float64)
        r = {"loc_r2": float(np.mean(cross_val_score(RidgeCV(alphas=np.logspace(-3, 3, 7)),
                                                     StandardScaler().fit_transform(E), L, cv=5, scoring="r2")))}
        for v, (n, w) in VARIANTS.items():
            r[v] = units(iter3(std_pca(E, n), L, w), y)
        res[m] = r
        print(m, json.dumps(r), flush=True)
        OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
