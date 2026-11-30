"""
Clustering diagnostics for the 7 SSL methods (drifting session, com origin, neuron frame, cmp6, 5 seeds).

Answers three questions about the HDBSCAN / GMM numbers:
  1. noise handling : HDBSCAN noise (-1) is one extra class in the reported ARI. Also report
                      ARI on the points HDBSCAN did NOT call noise, and the noise fraction.
  2. dimensionality : clustering runs on PCA-10 of the standardised embedding (same as evaluate.py).
  3. variance       : mean +- std over 5 seeds.
And: are the remaining errors mostly MERGES or SPLITS?
  homogeneity  (each cluster contains one unit)    low -> merges
  completeness (each unit lies in one cluster)     low -> splits
  n_merged_clusters : clusters whose 2nd-largest unit holds >= 20 % of the cluster
  n_split_units     : units whose 2nd-largest cluster holds >= 20 % of the unit

Usage:  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/exp_cluster_diagnostics.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.cluster import HDBSCAN
from sklearn.metrics import adjusted_rand_score, homogeneity_completeness_v_measure
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import collect_views, embed, combine  # noqa: E402
from spike_dataset import SpikeCache, EvalSpikeDataset  # noqa: E402
from train import load_encoder  # noqa: E402

METHODS = ["vicreg", "lejepa", "dino-sk", "dino", "simclr", "dcl", "dinov2"]


def contingency(y, lab):
    m = lab >= 0
    u, yi = np.unique(y[m], return_inverse=True)
    c, li = np.unique(lab[m], return_inverse=True)
    C = np.zeros((len(u), len(c)), int)
    np.add.at(C, (yi, li), 1)
    return C


def merge_split(y, lab, frac=0.2):
    C = contingency(y, lab)
    if C.size == 0:
        return 0, 0
    col = np.sort(C, 0)[::-1]                      # per cluster, unit counts descending
    row = np.sort(C, 1)[:, ::-1]                   # per unit, cluster counts descending
    n_merge = int((col[1] >= frac * C.sum(0)).sum()) if C.shape[0] > 1 else 0
    n_split = int((row[:, 1] >= frac * C.sum(1)).sum()) if C.shape[1] > 1 else 0
    return n_merge, n_split


def diag(y, lab):
    m = lab >= 0
    h, c, _ = homogeneity_completeness_v_measure(y[m], lab[m]) if m.any() else (0, 0, 0)
    nm, ns = merge_split(y, lab)
    return dict(ari=adjusted_rand_score(y, lab),
                ari_nonnoise=adjusted_rand_score(y[m], lab[m]) if m.any() else 0.0,
                noise=float((~m).mean()), n_clusters=int(len(np.unique(lab[m]))),
                homogeneity=h, completeness=c, n_merged_clusters=nm, n_split_units=ns)


def main():
    cache = SpikeCache(ROOT / "stageA" / "drifting")
    ds = EvalSpikeDataset(cache, origin="com")
    wf, xy, mask, lab = collect_views(ds, max_n=20000)
    y = lab["global_id"]
    K = len(np.unique(y))
    out_path = ROOT / "stageA" / "analysis" / "cluster_diagnostics.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    for meth in METHODS:
        for s in range(5):
            key = f"{meth}_s{s}"
            if key in out:
                continue
            run = ROOT / "stageA" / "runs" / f"{meth}_com_neuron_s{s}_cmp6"
            enc, _ = load_encoder(str(run / "encoder.pt"), "cuda")
            X = StandardScaler().fit_transform(combine(embed(enc, wf, xy, mask, "cuda"), max_dims=10))
            hl = HDBSCAN(min_cluster_size=20).fit_predict(X)
            gl = GaussianMixture(K, covariance_type="full", random_state=0, reg_covar=1e-4).fit_predict(X)
            out[key] = dict(hdbscan=diag(y, hl), gmm=diag(y, gl))
            print(key, {k: {m: round(v, 3) for m, v in d.items()} for k, d in out[key].items()}, flush=True)
            out_path.write_text(json.dumps(out, indent=2, default=float))

    print(f"\n{'method':8s} | HDBSCAN: ARI  ARI_non-noise  noise  ncl  homog  compl  merged  split"
          f" | GMM: ARI  homog  compl  merged  split")
    for meth in METHODS:
        rs = [out[f"{meth}_s{s}"] for s in range(5)]
        f = lambda a, m: f"{np.mean([r[a][m] for r in rs]):.3f}±{np.std([r[a][m] for r in rs]):.3f}"
        g = lambda a, m: f"{np.mean([r[a][m] for r in rs]):5.1f}"
        print(f"{meth:8s} | {f('hdbscan','ari')} {f('hdbscan','ari_nonnoise')} {f('hdbscan','noise')} "
              f"{g('hdbscan','n_clusters')} {f('hdbscan','homogeneity')} {f('hdbscan','completeness')} "
              f"{g('hdbscan','n_merged_clusters')} {g('hdbscan','n_split_units')} | "
              f"{f('gmm','ari')} {f('gmm','homogeneity')} {f('gmm','completeness')} "
              f"{g('gmm','n_merged_clusters')} {g('gmm','n_split_units')}")


if __name__ == "__main__":
    main()
