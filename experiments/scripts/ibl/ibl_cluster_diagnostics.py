"""
IBL test split (session_02, 400 units): WHAT kind of errors does K-unknown clustering (P4) make, and what
does the embedding geometry look like? CPU only, labels used only for diagnosis.

Clustering = P4 at its default setting (std -> PCA-10 -> std, HDBSCAN min_cluster_size 20), on the embedding
alone ("base") and with the location block ("loc_iter3", as in scripts/ibl/eval_ibl.py).
  noise              fraction of spikes HDBSCAN calls noise (-1)
  n_clusters         number of non-noise clusters (400 GT units)
  homogeneity        each cluster holds one unit      (low -> MERGES)       non-noise spikes
  completeness       each unit lies in one cluster    (low -> SPLITS)       non-noise spikes
  purity             spike-weighted share of the dominant unit in its cluster   (non-noise)
  recall             per unit, share of its spikes in its best cluster (noise counts as missed), mean
  n_merged_clusters  clusters whose 2nd-largest unit holds >= 20 % of the cluster
  n_split_units      units whose 2nd-largest cluster holds >= 20 % of the unit
  units_ge80         units with Hungarian unit accuracy >= 0.8 (= P4 "default" number)
  ari / ari_nonnoise
Geometry of h (scripts/arcface/diag_within.metrics): ang_in, ang_nn (deg), wf_pca, sep_pca, knn_pca, knn_cos,
wf_raw, wf_l2, radial, norm_cv.

  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/ibl/ibl_cluster_diagnostics.py NAME ...
  NAME: a run in stageA/ibl_runs, or ceed / huidurep (stageA/ibl/emb_<name>.npy)
Output: stageA/analysis/ibl_cluster_diagnostics/<NAME>.json
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import HDBSCAN

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts", ROOT / "scripts" / "arcface"):
    sys.path.insert(0, str(p))
from evaluate import collect_views, embed, unit_accuracy  # noqa: E402
from exp_cluster_diagnostics import contingency, diag  # noqa: E402
from exp_fair_eval import DEFAULT, build, std_pca  # noqa: E402
from diag_within import metrics as geometry  # noqa: E402
from spike_dataset import SpikeCache, EvalSpikeDataset  # noqa: E402
from train import load_encoder  # noqa: E402

torch.set_num_threads(32)
CACHE, RUNS = ROOT / "stageA" / "ibl", ROOT / "stageA" / "ibl_runs"
OUT = ROOT / "stageA" / "analysis" / "ibl_cluster_diagnostics"


def errors(y, lab):
    r = diag(y, lab)
    m = lab >= 0
    C = contingency(y, lab)
    r["purity"] = float(C.max(0).sum() / C.sum()) if C.size else 0.0
    units = np.unique(y)
    best = np.zeros(len(units))
    if C.size:                                   # contingency rows = units present among non-noise spikes
        u_nn = np.unique(y[m])
        best[np.searchsorted(units, u_nn)] = C.max(1)
    r["recall"] = float(np.mean(best / np.array([(y == u).sum() for u in units])))
    r["units_ge80"] = int((unit_accuracy(y, lab) >= 0.8).sum())
    return {k: float(v) for k, v in r.items()}


def run(name, E, y, L):
    E = np.asarray(E, np.float64)
    res = {"geometry_h": {k: float(v) for k, v in geometry(E, y).items()}}
    Ep = std_pca(E)
    for how in ("base", "loc_iter3"):
        X = build(Ep, L, how)
        lab = HDBSCAN(min_cluster_size=DEFAULT[0]).fit_predict(X)
        res[how] = errors(y, lab)
    print(name, json.dumps(res), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=1))


def main():
    sc = SpikeCache(CACHE, sessions=[2]).sessions[2]
    y = np.asarray(sc.global_id)
    L = np.asarray(sc.loc_com, np.float32)
    views = None
    for n in sys.argv[1:]:
        f = CACHE / f"emb_{n}.npy"
        if f.exists():
            E = np.load(f)
        else:
            if views is None:
                views = collect_views(EvalSpikeDataset(SpikeCache(CACHE, sessions=[2]), origin="com"))
            enc, _ = load_encoder(str(RUNS / n / "encoder.pt"))
            E = embed(enc, *views[:3])
        assert len(E) == len(y)
        run(n, E, y, L)


if __name__ == "__main__":
    main()
