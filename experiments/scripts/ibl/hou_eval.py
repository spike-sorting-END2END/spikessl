"""
HOU (held-out units) evaluation on the IBL test split (session_02).

Models trained with --hou-split <split> saw only group A units (stageA/ibl_hou/splits.json) in the IBL
branch; group B units are unseen. Reference: the transductive models (stageA/ibl_runs, trained on all
400 units) evaluated on the same groups.

Per model and group g in {A, B} (spikes of that group only, 200 units, clustered on their own):
  p4_base / p4_loc_iter3 / p4_loc_oracle   units >= 0.8 at the default and best of the 18-setting sweep
      (oracle: embedding and location blocks scaled by their GT within-unit std; an upper bound for
      the location weighting, uses labels)
  p2_10    P2 protocol restricted to the group: 100 draws of 10 units, GMM ARI
All 400 units clustered together (as in deployment): units >= 0.8 at the default, counted per group,
embedding alone and + location iter3.

  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/ibl/hou_eval.py <split> [models ...]
  model names: runs in stageA/ibl_runs_hou (hou_<split>_...) or stageA/ibl_runs (reference)
Output: stageA/analysis/hou_eval.json  {split: {model: {...}}} (existing entries kept)
"""
import fcntl
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import HDBSCAN

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts", ROOT / "scripts" / "ibl"):
    sys.path.insert(0, str(p))
from evaluate import collect_views, embed  # noqa: E402
from exp_fair_eval import std_pca, evaluate_features, build, unit_accuracy, DEFAULT  # noqa: E402
from exp_loc_features import within_std  # noqa: E402
from eval_ibl import p2  # noqa: E402
from spike_dataset import SpikeCache, EvalSpikeDataset  # noqa: E402
from train import load_encoder  # noqa: E402

torch.set_num_threads(16)
CACHE = ROOT / "stageA" / "ibl"
OUT = ROOT / "stageA" / "analysis" / "hou_eval.json"
SPLITS = json.loads((ROOT / "stageA" / "ibl_hou" / "splits.json").read_text())


def run_dir(m):
    d = ROOT / "stageA" / "ibl_runs_hou" / m
    return d if d.exists() else ROOT / "stageA" / "ibl_runs" / m


def oracle(E, L, y):
    Lc = L - L.mean(0)
    return np.concatenate([E / within_std(E, y), Lc / within_std(Lc, y)], 1)


def p4(E, L, y):
    Ep = std_pca(E)
    out = {}
    for how, X in (("base", Ep), ("loc_iter3", build(Ep, L, "loc_iter3")), ("loc_oracle", oracle(Ep, L, y))):
        s = evaluate_features(X, y)["summary"]
        out[f"p4_{how}"] = {k: s[k] for k in ("units_ge80_default", "units_ge80_best", "n_clusters_default",
                                               "coverage_default")}
    return out


def evaluate(E, L, y, split):
    r = {}
    for g in ("A", "B"):
        i = np.isin(y, SPLITS[split][g])
        r[g] = p4(E[i], L[i], y[i])
        r[g]["p2_10"] = p2(E[i], y[i], 10)["gmm_ari"]
    Ep = std_pca(E)
    for how in ("base", "loc_iter3"):
        lab = HDBSCAN(min_cluster_size=DEFAULT[0]).fit_predict(build(Ep, L, how))
        acc = dict(zip(np.unique(y), unit_accuracy(y, lab)))
        r[f"all400_{how}"] = {g: int(sum(acc[u] >= 0.8 for u in SPLITS[split][g])) for g in ("A", "B")}
    return r


def main():
    split, models = sys.argv[1], sys.argv[2:]
    sc = SpikeCache(CACHE, sessions=[2]).sessions[2]
    y = np.asarray(sc.global_id)
    L = np.asarray(sc.loc_com, np.float64)
    views = collect_views(EvalSpikeDataset(SpikeCache(CACHE, sessions=[2]), origin="com"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for m in models:
        enc, _ = load_encoder(str(run_dir(m) / "encoder.pt"))
        E = np.asarray(embed(enc, *views[:3], dev), np.float64)
        r = evaluate(E, L, y, split)
        with open(OUT.with_suffix(".lock"), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            res = json.loads(OUT.read_text()) if OUT.exists() else {}
            res.setdefault(split, {})[m] = r
            OUT.write_text(json.dumps(res, indent=1))
        f = lambda g, h: f"{r[g][h]['units_ge80_default']}/{r[g][h]['units_ge80_best']}"
        print(f"{split} {m}: B base {f('B', 'p4_base')} iter3 {f('B', 'p4_loc_iter3')} oracle "
              f"{f('B', 'p4_loc_oracle')} p2 {r['B']['p2_10']:.3f} | A base {f('A', 'p4_base')} iter3 "
              f"{f('A', 'p4_loc_iter3')} oracle {f('A', 'p4_loc_oracle')} p2 {r['A']['p2_10']:.3f} | "
              f"all400 base {r['all400_base']} iter3 {r['all400_loc_iter3']}", flush=True)


if __name__ == "__main__":
    main()
