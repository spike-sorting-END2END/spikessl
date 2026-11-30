"""
As-published reproduction of HuiduRep on the IBL test set (Table 3 of arXiv:2507.17224).

  python scripts/baselines/huidurep_repro.py --units 10 15

Uses the authors' code and released weights from external/HuiduRep (AGPL-3.0, not copied
into this repository) and the CEED IBL dataset (external/CEED-data). Protocol, following
validate.ipynb (cell "run test for 100 times with different seed"):
  for seed i in 0..99: random.seed(i); draw `units` units (generate_testset logic);
  gmm_monitor(model, None, None, test_data, test_units, labels, use_iso=False, max_iter=100,
              covariance_type='full', epochs=50)  -> mean ARI over 50 GMM fits
  report mean +- SEM over the 100 draws (paper: 10 units 71.9 +- 1.3, 15 units 66.9 +- 0.8).
Addition (not in the paper): HDBSCAN (number of units unknown) on the same embeddings.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
HUIDU = ROOT / "external" / "HuiduRep"
DATA = ROOT / "external" / "CEED-data" / "IBL_400neuron_200spike_dataset"
sys.path.insert(0, str(HUIDU))

from model.CMAES import CMAES                    # noqa: E402  (authors' code)
from utils.CMAES_utils import load_model         # noqa: E402
from utils.monitor_utils import gmm_monitor      # noqa: E402


def generate_testset(test_data, test_labels, num_units=10):
    """Same logic as utils/test_utils.generate_testset (that module imports umap)."""
    labels = np.unique(test_labels)
    samples = random.sample([i for i in range(len(labels))], num_units)
    labels = labels[samples]
    mask = torch.isin(torch.tensor(test_labels), torch.tensor(labels))
    indices = torch.nonzero(mask, as_tuple=False).squeeze(dim=1)
    return test_data[indices], test_labels[indices], labels


def main(a):
    from sklearn.cluster import HDBSCAN
    from sklearn.metrics import adjusted_rand_score
    torch.manual_seed(42)
    np.random.seed(42)
    model = CMAES(T=0.2, mask_ratio=0.0, use_embedding=True, n_heads=4, m=0.99, use_avg_pool=True, K=4096,
                  embedding_dim=64, ff_dim=128, num_layers=4, dropout=0.1, moco_v3=True).to("cuda")
    model = load_model(model, str(HUIDU / "resources" / "checkpoint" / "HuiduRep.pt")).to("cuda")
    test = torch.tensor(np.load(DATA / "spikes_test.npy"), dtype=torch.float).permute(0, 2, 1)
    labels_all = np.load(DATA / "labels_test.npy")
    print(f"test set {tuple(test.shape)}, {len(np.unique(labels_all))} units", flush=True)

    out = {}
    for nu in a.units:
        ari, hdb = [], []
        for i in range(a.draws):
            random.seed(i)
            x, y, labels = generate_testset(test, labels_all, num_units=nu)
            res, _, emb = gmm_monitor(model, None, None, x, y, labels, verbose=False, use_iso=False, score=True,
                                      max_iter=100, covariance_type="full", device="cuda", epochs=50)
            ari.append(float(np.mean(res)))
            hl = HDBSCAN(min_cluster_size=20).fit_predict(np.asarray(emb))
            hdb.append(float(adjusted_rand_score(y, hl)))
            if i % 10 == 0:
                print(f"  {nu} units, draw {i}: GMM ARI {ari[-1]:.3f}  HDBSCAN ARI {hdb[-1]:.3f}", flush=True)
        sem = lambda v: float(np.std(v, ddof=1) / np.sqrt(len(v)))
        out[nu] = dict(gmm_ari_mean=float(np.mean(ari)) * 100, gmm_ari_sem=sem(ari) * 100,
                       gmm_ari_max=float(np.max(ari)) * 100, gmm_ari_min=float(np.min(ari)) * 100,
                       hdbscan_ari_mean=float(np.mean(hdb)) * 100, hdbscan_ari_sem=sem(hdb) * 100)
        print(f"{nu} units: GMM ARI {out[nu]['gmm_ari_mean']:.1f} +- {out[nu]['gmm_ari_sem']:.1f} (SEM)  "
              f"[max {out[nu]['gmm_ari_max']:.1f}, min {out[nu]['gmm_ari_min']:.1f}]  |  "
              f"HDBSCAN ARI {out[nu]['hdbscan_ari_mean']:.1f} +- {out[nu]['hdbscan_ari_sem']:.1f}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", nargs="+", type=int, default=[10, 15])
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--out", default=str(ROOT / "stageA" / "baselines" / "huidurep_repro.json"))
    main(ap.parse_args())
