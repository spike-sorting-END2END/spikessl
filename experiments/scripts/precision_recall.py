"""
Precision and recall alongside accuracy (SpikeForest definitions, Magland et al. 2020), for the configurations
of paper Tables 3 (simulation) and 4 (IBL). No training; HDBSCAN at the default setting (min_cluster_size 20).

Per ground-truth unit, after Hungarian matching of units to clusters (evaluate.unit_accuracy):
  n2 = matched spikes, n1 = n_gt - n2 (missed: other clusters or HDBSCAN noise), n3 = n_cl - n2 (false)
  accuracy  = n2 / (n1 + n2 + n3)      (what we report as "units with accuracy >= 0.8")
  precision = n2 / (n2 + n3)           (low = merged with other units)
  recall    = n2 / (n1 + n2)           (low = split or rejected as noise)
  unmatched units score 0 on all three. Reported: mean over units, and units with accuracy >= 0.8.
  split units (>= 20% of a unit's spikes in each of >= 2 clusters), merged clusters (a cluster holding >= 20% of
  the spikes of each of >= 2 units), and per-unit accuracy (for the SNR breakdown, scripts/compare_dimensions.py).
Unlike SpikeForest, spike times are given (no detection), so these measure representation + clustering only.

Features, as in the tables:
  base    std -> PCA-10 -> std of h
  loc5    [E / knn_scale(E), (L - mean L) / 5 um] (loc_fixed_scale.py; L = drift-registered COM on simulation,
          COM on IBL)

  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=6 .venv/bin/python scripts/precision_recall.py [sim|ibl]
Output: stageA/analysis/precision_recall.json  {data: {config: {seed: {feature: metrics}}}}
"""
import fcntl
import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import HDBSCAN

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    sys.path.insert(0, str(p))
OUT = ROOT / "stageA" / "analysis" / "precision_recall.json"

SIM = ["vicreg", "vicreg-weak", "lejepa", "dino", "simclr", "simclr-tau0.5", "mocov3", "dcl", "simclr-oracle",
       "vicreg-ncaugceed", "vicreg-augnopos", "ceedsim", "huidurepsim",
       "vicreg-e90", "vicreg-weak-e90", "lejepa-e90", "dino-e90", "simclr-e90", "simclr-tau0.5-e90", "mocov3-e90", "dcl-e90"]
IBL = ["ceed", "huidurep", "simsort", "simvicreg", "simarcfaceproj", "simclr_default", "simclr_weak_tau05",
       "vicreg_default", "vicreg_weak", "vicreg_weak_nocoords", "localejepa_weak", "joint_arcproj_l1",
       "joint_supcon_l1", "joint_supcon_l1_simv2"]


def scores(y, lab):
    gt = np.unique(y)
    out = {k: np.zeros(len(gt)) for k in ("acc", "prec", "rec")}
    cl = np.unique(lab[lab >= 0])
    if len(cl):
        gi = {g: i for i, g in enumerate(gt)}
        ci = {c: j for j, c in enumerate(cl)}
        C = np.zeros((len(gt), len(cl)))
        np.add.at(C, (np.array([gi[t] for t in y[lab >= 0]]), np.array([ci[p] for p in lab[lab >= 0]])), 1)
        n_gt = np.array([(y == g).sum() for g in gt])
        n_cl = np.array([(lab == c).sum() for c in cl])
        r, c = linear_sum_assignment(-C)
        n2 = C[r, c]
        out["acc"][r] = n2 / (n_gt[r] + n_cl[c] - n2)
        out["prec"][r] = n2 / n_cl[c]
        out["rec"][r] = n2 / n_gt[r]
    # split: a unit with >= 20% of its spikes in each of >= 2 clusters; merged: a cluster holding >= 20% of the
    # spikes of each of >= 2 units (both from the unit x cluster count matrix, noise excluded)
    n_split = n_merged = 0
    if len(cl):
        frac = C / n_gt[:, None]
        n_split = int(((frac >= 0.2).sum(1) >= 2).sum())
        n_merged = int(((frac >= 0.2).sum(0) >= 2).sum())
    return dict(units=int((out["acc"] >= 0.8).sum()), acc=float(out["acc"].mean()),
                precision=float(out["prec"].mean()), recall=float(out["rec"].mean()),
                noise=float((lab < 0).mean()), n_clusters=int(len(cl)), n_split=n_split, n_merged=n_merged,
                unit_acc={str(int(g)): float(a) for g, a in zip(gt, out["acc"])})


def cluster(X, y):
    return scores(y, HDBSCAN(min_cluster_size=20).fit_predict(X))


def feats(E, L):
    from exp_fair_eval import std_pca, knn_scale
    Ep = std_pca(np.asarray(E, np.float64))
    return {"base": Ep, "loc5": np.concatenate([Ep / knn_scale(Ep), (L - L.mean(0)) / 5.0], 1)}


def sim_jobs():
    from evaluate import collect_views, embed
    from exp_fair_eval import run_dir, seeds_of
    from exp_loc_features import estimate_drift
    from spike_dataset import SpikeCache, EvalSpikeDataset
    from train import load_encoder
    cache = SpikeCache(ROOT / "stageA" / "drifting")
    sc = cache.sessions[cache.session_ids[0]]
    wf, xy, mask, lab = collect_views(EvalSpikeDataset(cache, origin="com"), max_n=20000)
    y = np.asarray(lab["global_id"])
    com = np.asarray(sc.loc_com).copy()
    com[:, 1] -= estimate_drift(com[:, 1], np.asarray(sc.amp), np.asarray(sc.frame))
    L = com[lab["index"]]
    for m in SIM:
        if m in ("ceedsim", "huidurepsim"):
            for s in range(5):
                f = ROOT / "stageA" / "raw" / f"emb_{m}_s{s}.npy"
                if f.exists():
                    yield m, s, np.load(f), L, y
            continue
        for s in seeds_of(m):
            enc, _ = load_encoder(str(run_dir(m, s) / "encoder.pt"), "cuda")
            yield m, s, embed(enc, wf, xy, mask, "cuda"), L, y


def ibl_jobs():
    from evaluate import collect_views, embed
    from spike_dataset import SpikeCache, EvalSpikeDataset
    from train import load_encoder
    ic = SpikeCache(ROOT / "stageA" / "ibl", sessions=[2])
    sc = ic.sessions[2]
    y, L = np.asarray(sc.global_id), np.asarray(sc.loc_com, np.float64)
    views = None
    for m in IBL:
        f = ROOT / "stageA" / "ibl" / f"emb_{m}.npy"
        if f.exists():
            yield m, 0, np.load(f), L, y
            continue
        for s in range(3):
            d = ROOT / "stageA" / "ibl_runs" / f"{m}_s{s}"
            if not (d / "encoder.pt").exists():
                continue
            if views is None:
                views = collect_views(EvalSpikeDataset(ic, origin="com"))
            enc, _ = load_encoder(str(d / "encoder.pt"), "cuda")
            yield m, s, embed(enc, *views[:3], "cuda"), L, y


def main():
    which = sys.argv[1:] or ["sim", "ibl"]
    for data in which:
        done = json.loads(OUT.read_text()).get(data, {}) if OUT.exists() else {}
        gen = sim_jobs() if data == "sim" else ibl_jobs()
        batch = []
        for m, s, E, L, y in gen:
            if str(s) in done.get(m, {}):
                continue
            for name, X in feats(E, L).items():
                batch.append((m, s, name, X, y))
        res = Parallel(n_jobs=16)(delayed(cluster)(X, y) for _, _, _, X, y in batch)
        with open(OUT.with_suffix(".lock"), "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            allr = json.loads(OUT.read_text()) if OUT.exists() else {}
            for (m, s, name, _, _), r in zip(batch, res):
                allr.setdefault(data, {}).setdefault(m, {}).setdefault(str(s), {})[name] = r
            OUT.write_text(json.dumps(allr, indent=1))
        allr = json.loads(OUT.read_text())
        print(f"\n== {data}: mean over seeds; per feature: units / accuracy / precision / recall / noise")
        for m, seeds in allr.get(data, {}).items():
            row = []
            for name in ("base", "loc5"):
                rs = [v[name] for v in seeds.values() if name in v]
                row.append(" ".join(f"{np.mean([r[k] for r in rs]):.3f}" if k != "units" else
                                    f"{np.mean([r[k] for r in rs]):5.1f}" for k in ("units", "acc", "precision", "recall", "noise")))
            print(f"{m:24s} n={len(seeds)} | base {row[0]} | loc5 {row[1]}")


if __name__ == "__main__":
    main()
