"""
Is the failure of contrastive representations specific to DENSITY clustering?
Unknown-K alternative: full-covariance GMM with K chosen by BIC over a grid.

Same 20 000 evaluation spikes and the same features as exp_fair_eval.py ("base" = embedding PCA-10,
"loc_within" = + aligned, drift-registered COM location). Seeds 0-2 per method.
Reported: chosen K, ARI (every spike is assigned, so no noise issue), units with accuracy >= 0.8.

  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/exp_gmm_bic.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import collect_views, embed, pca_features, unit_accuracy  # noqa: E402
from exp_fair_eval import build, std_pca, run_dir, seeds_of, estimate_drift  # noqa: E402
from spike_dataset import SpikeCache, EvalSpikeDataset  # noqa: E402
from train import load_encoder  # noqa: E402

K_GRID = (40, 60, 80, 100, 120, 150)
METHODS = ["pca", "vicreg", "lejepa", "dino-sk", "dino", "simclr", "dcl", "mocov3", "simclr-oracle"]
OUT = ROOT / "stageA" / "analysis" / "gmm_bic.json"


def fit(X, k):
    g = GaussianMixture(k, covariance_type="full", random_state=0, reg_covar=1e-4, max_iter=200).fit(X)
    return k, g.bic(X), g.predict(X)


def score(X, y):
    res = Parallel(n_jobs=len(K_GRID))(delayed(fit)(X, k) for k in K_GRID)
    k, bic, lab = min(res, key=lambda r: r[1])
    acc = unit_accuracy(y, lab)
    return dict(k_bic=int(k), bic_curve={int(r[0]): float(r[1]) for r in res},
                ari=float(adjusted_rand_score(y, lab)), units_ge80=int((acc >= 0.8).sum()),
                n_units=int(len(np.unique(y))))


def main():
    cache = SpikeCache(ROOT / "stageA" / "drifting")
    sc = cache.sessions[cache.session_ids[0]]
    wf, xy, mask, lab = collect_views(EvalSpikeDataset(cache, origin="com"), max_n=20000)
    idx, y, frame = lab["index"], lab["global_id"], lab["frame"]
    com = np.asarray(sc.loc_com).copy()
    com[:, 1] -= estimate_drift(com[:, 1], np.asarray(sc.amp), np.asarray(sc.frame))
    L = com[idx]
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    for meth in METHODS:
        seeds = [None] if meth == "pca" else [s for s in seeds_of(meth) if s < 3]
        for s in seeds:
            key = meth if s is None else f"{meth}_s{s}"
            if key in out:
                continue
            if meth == "pca":
                E = std_pca(pca_features(sc, idx, frame < np.quantile(frame, 0.8)))
            else:
                enc, _ = load_encoder(str(run_dir(meth, s) / "encoder.pt"), "cuda")
                E = std_pca(embed(enc, wf, xy, mask, "cuda"))
            out[key] = {how: score(build(E, L, how), y) for how in ("base", "loc_within")}
            print(key, {h: (r["k_bic"], round(r["ari"], 3), r["units_ge80"]) for h, r in out[key].items()}, flush=True)
            OUT.write_text(json.dumps(out, indent=1))
    print("\nmethod          features    K(BIC)   ARI     units>=0.8")
    for meth in METHODS:
        ks = [k for k in out if k == meth or k.startswith(meth + "_s")]
        for how in ("base", "loc_within"):
            if ks:
                r = [out[k][how] for k in ks]
                print(f"{meth:15s} {how:11s} {np.mean([x['k_bic'] for x in r]):6.0f}  "
                      f"{np.mean([x['ari'] for x in r]):.3f}  {np.mean([x['units_ge80'] for x in r]):6.1f}")


if __name__ == "__main__":
    main()
