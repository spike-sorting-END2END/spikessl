"""
Our full method on units never seen in training: the HOU (held-out units) models of hou_eval.py with the
fixed-scale location block of loc_fixed_scale.py (s_L = 5 um, chosen on simulation; no labels).

Per split (rand, depth) and model, on the IBL test split (session_02):
  group A (units seen in the IBL branch) and group B (unseen), each clustered on its own:
    base    std-PCA-10 of h
    fixed5  [E / s_E, (L - mean L) / 5 um], s_E = knn_scale(E)   (loc_fixed_scale.features)
    -> units >= 0.8 at the default HDBSCAN setting and best of the 18-setting sweep (exp_fair_eval)
  all 400 units clustered together (deployment), default setting, units >= 0.8 counted per group
Reference models (stageA/ibl_runs, trained on all 400 units) are evaluated on the same groups.

  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=6 .venv/bin/python scripts/ibl/hou_fixed_scale.py [split shard n_shards]
  (no arguments: print the summary of what is in the output file)
Output: stageA/analysis/hou_fixed_scale.json  {split: {model: {...}}}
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
from exp_fair_eval import std_pca, evaluate_features, knn_scale, unit_accuracy, DEFAULT  # noqa: E402
from spike_dataset import SpikeCache, EvalSpikeDataset  # noqa: E402
from train import load_encoder  # noqa: E402

torch.set_num_threads(16)
OUT = ROOT / "stageA" / "analysis" / "hou_fixed_scale.json"
SPLITS = json.loads((ROOT / "stageA" / "ibl_hou" / "splits.json").read_text())
S_L = 5.0
FAMILIES = ("vicreg_weak", "joint_supcon_l1", "joint_supcon_l1_simv2")


def run_dir(m):
    d = ROOT / "stageA" / "ibl_runs_hou" / m
    return d if d.exists() else ROOT / "stageA" / "ibl_runs" / m


def fixed(E, L):
    return np.concatenate([E / knn_scale(E), (L - L.mean(0)) / S_L], 1)


def summ(X, y):
    s = evaluate_features(X, y)["summary"]
    return [s["units_ge80_default"], s["units_ge80_best"]]


def main():
    ic = SpikeCache(ROOT / "stageA" / "ibl", sessions=[2])
    sc = ic.sessions[2]
    y, L = np.asarray(sc.global_id), np.asarray(sc.loc_com, np.float64)
    views = collect_views(EvalSpikeDataset(ic, origin="com"))
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    if len(sys.argv) == 4:
        split, k, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
        models = ([f"hou_{split}_{f}_s{s}" for f in FAMILIES for s in range(3)] +
                  [f"{f}_s{s}" for f in FAMILIES[:2] for s in range(3)])[k::n]
        for m in models:
            if m in res.get(split, {}) or not (run_dir(m) / "encoder.pt").exists():
                continue
            enc, _ = load_encoder(str(run_dir(m) / "encoder.pt"), "cuda")
            E = std_pca(np.asarray(embed(enc, *views[:3], "cuda"), np.float64))
            r = {}
            for g in ("A", "B"):
                i = np.isin(y, SPLITS[split][g])
                r[g] = {"base": summ(E[i], y[i]), "fixed5": summ(fixed(E[i], L[i]), y[i])}
            for how, X in (("base", E), ("fixed5", fixed(E, L))):
                acc = dict(zip(np.unique(y), unit_accuracy(y, HDBSCAN(min_cluster_size=DEFAULT[0]).fit_predict(X))))
                r[f"all400_{how}"] = {g: int(sum(acc[u] >= 0.8 for u in SPLITS[split][g])) for g in ("A", "B")}
            with open(OUT.with_suffix(".lock"), "w") as lk:
                fcntl.flock(lk, fcntl.LOCK_EX)
                res = json.loads(OUT.read_text()) if OUT.exists() else {}
                res.setdefault(split, {})[m] = r
                OUT.write_text(json.dumps(res, indent=1))
            print(split, m, r, flush=True)
        return

    print("\nmean over 3 seeds; per group: base default/best, fixed5 default/best; all400 default (A, B)")
    for split in ("rand", "depth"):
        for label, fam in [(f"HOU {f}", f"hou_{split}_{f}") for f in FAMILIES] + [(f"ref {f}", f) for f in FAMILIES[:2]]:
            rs = [res[split][f"{fam}_s{s}"] for s in range(3) if f"{fam}_s{s}" in res.get(split, {})]
            if not rs:
                continue
            m = lambda f: np.mean([f(r) for r in rs], 0)
            cell = lambda g, h: "{:.1f}/{:.1f}".format(*m(lambda r: r[g][h]))
            print(f"{split:5s} {label:28s} A base {cell('A', 'base')} fixed5 {cell('A', 'fixed5')} | "
                  f"B base {cell('B', 'base')} fixed5 {cell('B', 'fixed5')} | all400 base "
                  f"{m(lambda r: [r['all400_base']['A'], r['all400_base']['B']])} fixed5 "
                  f"{m(lambda r: [r['all400_fixed5']['A'], r['all400_fixed5']['B']])}")


if __name__ == "__main__":
    main()
