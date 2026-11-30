"""
As-published reproduction of CEED (Vishnubhotla et al., NeurIPS 2023) on the IBL test set,
plus HDBSCAN and a number-of-units sweep.

  external/ceed-venv/bin/python scripts/baselines/ceed_repro.py

Uses the authors' code (external/CEED, MIT) and released checkpoint
model_ckpts/400neur_11c_200s_new (400 units, 200 spikes/unit, 11 channels, MLP encoder, 5-d) on
the Box dataset IBL_400neuron_200spike_dataset. Protocol from notebooks/paper_experiments.ipynb:
  test_units = [11, 13, 16, 69, 84, 89, 277, 267, 332, 343]; GMM(10, full) with random_state
  0..99 on the test-split representations; ARI.
  (Paper Table 1, 1200-spike model: 400-unit train set -> 10-unit ID test, ARI .79 +- .09; the
  notebook states the released 200-spike model gives very similar results.)
Additions: HDBSCAN (min_cluster_size=20, min_samples=20 as in analysis/cluster.py) on the same
10 units; random subsets of K units (K = 10 ... 400) with GMM(K) and HDBSCAN.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CEED_DIR = ROOT / "external" / "CEED"
DATA = ROOT / "external" / "CEED-data" / "IBL_400neuron_200spike_dataset"
CKPT = ROOT / "external" / "CEED-data" / "model_ckpts" / "400neur_11c_200s_new"
sys.path.insert(0, str(CEED_DIR))

from ceed.models.ceed import CEED                  # noqa: E402  (authors' code)

TEST_UNITS = [11, 13, 16, 69, 84, 89, 277, 267, 332, 343]
KS = [10, 15, 20, 30, 50, 100, 200, 400]


def scores(X, y, k, n_gmm, seed0=0):
    from sklearn.cluster import HDBSCAN
    from sklearn.metrics import adjusted_rand_score
    from sklearn.mixture import GaussianMixture
    gmm = [adjusted_rand_score(y, GaussianMixture(k, random_state=seed0 + i, covariance_type="full")
                               .fit(X).predict(X)) for i in range(n_gmm)]
    lab = HDBSCAN(min_cluster_size=20, min_samples=20).fit_predict(X)
    return dict(gmm_ari=float(np.mean(gmm)), gmm_ari_std=float(np.std(gmm)),
                hdbscan_ari=float(adjusted_rand_score(y, lab)), hdbscan_nclusters=int(lab.max() + 1),
                hdbscan_noise=float((lab < 0).mean()))


def main():
    ceed = CEED(num_extra_chans=5)
    ceed.load(str(CKPT))
    out = {}

    # 1-2. paper protocol on the 10 test units (+ HDBSCAN)
    reps, labels = ceed.load_and_transform(str(DATA), units_list=TEST_UNITS, file_split="test")
    reps, labels = np.asarray(reps), np.asarray(labels)
    print(f"10-unit test set: reps {reps.shape}, units {np.unique(labels)}", flush=True)
    out["paper_10_units"] = scores(reps, labels, 10, n_gmm=100)
    r = out["paper_10_units"]
    print(f"paper protocol: GMM ARI {r['gmm_ari']:.3f} +- {r['gmm_ari_std']:.3f}  (paper .79 +- .09) | "
          f"HDBSCAN ARI {r['hdbscan_ari']:.3f} ({r['hdbscan_nclusters']} clusters, noise {r['hdbscan_noise']:.2f})",
          flush=True)

    # 3. number of units sweep on all 400 units
    reps_all, labels_all = ceed.load_and_transform(str(DATA), units_list=None, file_split="test")
    reps_all, labels_all = np.asarray(reps_all), np.asarray(labels_all)
    units = np.unique(labels_all)
    print(f"all units: reps {reps_all.shape}, {len(units)} units", flush=True)
    for k in KS:
        draws = 1 if k >= len(units) else (20 if k <= 50 else 5)
        rng = np.random.default_rng(k)
        rows = []
        for d in range(draws):
            sub = units if k >= len(units) else rng.choice(units, k, replace=False)
            q = np.isin(labels_all, sub)
            rows.append(scores(reps_all[q], labels_all[q], len(sub), n_gmm=5 if k >= 100 else 10, seed0=d))
        out[f"K{k}"] = {m: float(np.mean([r[m] for r in rows])) for m in rows[0]}
        r = out[f"K{k}"]
        print(f"K={k:3d} ({draws} draws): GMM ARI {r['gmm_ari']:.3f} | HDBSCAN ARI {r['hdbscan_ari']:.3f} "
              f"({r['hdbscan_nclusters']:.0f} clusters, noise {r['hdbscan_noise']:.2f})", flush=True)
    path = ROOT / "stageA" / "baselines" / "ceed_repro.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
