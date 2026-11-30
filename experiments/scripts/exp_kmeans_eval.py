"""
k-means (K given) on the trained encoders: the k-means columns of the paper (Tables 3 and 9).

Same 20 000 evaluation spikes as scripts/exp_fair_eval.py (drifting session, com origin, cmp6 runs).
Features
  pca10   h -> standardise -> PCA-10 -> standardise (the workshop pipeline)
  raw     h -> standardise (all 128 dims)
Clustering (K = number of GT units = 100)
  kmeans  sklearn KMeans, n_init = 10                        (pca10 and raw)
  gmm     full-covariance GMM, as evaluate.clustering_metrics (pca10 only, for direct comparison)
Metrics
  units_ge80   GT units with Hungarian accuracy >= 0.8; ARI
  within_share within-unit variance / total variance (pca10, GT labels; compactness)
  size_cv      coefficient of variation over units of the within-unit variance (k-means assumes 0)
  aniso        median over units of top-eigenvalue / mean-eigenvalue of the unit covariance (1 = isotropic)

  env -u LD_LIBRARY_PATH OMP_NUM_THREADS=32 .venv/bin/python scripts/exp_kmeans_eval.py
Output: stageA/analysis/kmeans_eval.json (one entry per run; re-running skips done runs)
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from evaluate import collect_views, embed, unit_accuracy  # noqa: E402
from exp_fair_eval import RUN, run_dir, seeds_of, std_pca  # noqa: E402
from spike_dataset import SpikeCache, EvalSpikeDataset  # noqa: E402
from train import load_encoder  # noqa: E402

METHODS = ["vicreg", "vicreg-weak", "lejepa", "localejepa-K1", "localejepa-K4", "localejepa-K16",
           "simclr", "simclr-tau0.5", "simclr-oracle", "dino", "mocov3", "dcl",
           "lejepa-lam0.01", "lejepa-lam0.02", "lejepa-lam0.1", "lejepa-lam0.2", "lejepa-lam0.5", "lejepa-lam1.0",
           "lejepa-weak", "localejepa-K4-weak", "localejepa-K16-weak",
           "vicreg-noproj", "vicreg-regh", "vicreg-invh", "lejepa-noproj", "lejepa-regh", "lejepa-invh"]
# LV augmentation (stage_a --aug-weak) for the LeJEPA family: same augmentation as vicreg-weak
RUN["lejepa-weak"] = ("lejepa", "cmp6weak")
RUN["localejepa-K4-weak"] = ("localejepa", "cmp6locaK4weak")
RUN["localejepa-K16-weak"] = ("localejepa", "cmp6locaK16weak")
OUT = ROOT / "stageA" / "analysis" / "kmeans_eval.json"


def score(y, lab):
    acc = unit_accuracy(y, lab)
    return dict(units_ge80=int((acc >= 0.8).sum()), acc_mean=float(acc.mean()),
                ari=float(adjusted_rand_score(y, lab)))


def geometry(X, y):
    units = np.unique(y)
    tot = X.var(0).sum()
    wv, an = [], []
    for u in units:
        Xu = X[y == u]
        ev = np.linalg.eigvalsh(np.cov(Xu.T))
        wv.append(ev.sum() / X.shape[1])
        an.append(ev[-1] / ev.mean())
    wv = np.array(wv)
    n = np.array([(y == u).sum() for u in units])
    return dict(within_share=float((wv * n).sum() * X.shape[1] / len(y) / tot),
                size_cv=float(wv.std() / wv.mean()), aniso=float(np.median(an)))


def main():
    torch.set_num_threads(32)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    cache = SpikeCache(ROOT / "stageA" / "drifting")
    ds = EvalSpikeDataset(cache, origin="com")
    wf, xy, mask, lab = collect_views(ds, max_n=20000)
    y = lab["global_id"]
    K = len(np.unique(y))
    for meth in METHODS:
        for s in seeds_of(meth):
            key = f"{meth}_s{s}"
            if key in out:
                continue
            enc, _ = load_encoder(str(run_dir(meth, s) / "encoder.pt"), "cpu")
            H = embed(enc, wf, xy, mask, "cpu")
            X10, Xraw = std_pca(H), StandardScaler().fit_transform(H)
            r = dict(geometry=geometry(X10, y))
            r["kmeans_pca10"] = score(y, KMeans(K, n_init=10, random_state=s).fit_predict(X10))
            r["kmeans_raw"] = score(y, KMeans(K, n_init=10, random_state=s).fit_predict(Xraw))
            r["gmm_pca10"] = score(y, GaussianMixture(K, covariance_type="full", random_state=s,
                                                      reg_covar=1e-4).fit_predict(X10))
            out[key] = r
            OUT.write_text(json.dumps(out, indent=1))
            print(key, {k: v.get("units_ge80", v) for k, v in r.items()}, flush=True)

    print(f"\n{'method':16s} {'n':>2s} {'km-pca10':>12s} {'km-raw':>12s} {'gmm-pca10':>12s} "
          f"{'ARI km10':>9s} {'within':>7s} {'size_cv':>7s} {'aniso':>6s}")
    for meth in METHODS:
        ks = [f"{meth}_s{s}" for s in seeds_of(meth) if f"{meth}_s{s}" in out]
        if not ks:
            continue
        g = lambda a, b: np.array([out[k][a][b] for k in ks])   # noqa: E731
        f = lambda v: f"{v.mean():5.1f}±{v.std():4.1f}"           # noqa: E731
        print(f"{meth:16s} {len(ks):2d} {f(g('kmeans_pca10', 'units_ge80')):>12s} "
              f"{f(g('kmeans_raw', 'units_ge80')):>12s} {f(g('gmm_pca10', 'units_ge80')):>12s} "
              f"{g('kmeans_pca10', 'ari').mean():9.3f} {g('geometry', 'within_share').mean():7.3f} "
              f"{g('geometry', 'size_cv').mean():7.3f} {g('geometry', 'aniso').mean():6.2f}")


if __name__ == "__main__":
    main()
