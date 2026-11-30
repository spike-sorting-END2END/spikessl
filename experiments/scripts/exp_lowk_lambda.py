"""
Low-K SIGReg dose-response (paper §3.3, Proposition 2): is the lambda slope steeper with few units?

Proposition 2: the SIGReg penalty of a K-cluster mixture shrinks as K grows (418.9 at K = 3, 11.8 at
K = 100 on synthetic 64-d data), so with K = 10 clusterability should fall at a smaller lambda than with
K = 100 (where it halves at lambda = 0.1 and vanishes at 0.5).

One job = (subset s, lambda):
  units    10 units drawn at random (seed s) among the 100 of the drifting recording; LeJEPA trained
           only on their spikes (first 80% of the recording), training seed s
  steps    matched to the K = 100 runs (30 epochs x 122 steps = 3660 steps): epochs = 3660 / steps_per_epoch
  eval     the evaluation spikes of exp_fair_eval (last part of the recording) restricted to these units;
           h -> std -> PCA-10 -> std; HDBSCAN(min_cluster_size=20): units with accuracy >= 0.8 (of 10),
           ARI over all spikes; DBCV of the true units; same-unit / other-unit distance ratio of
           normalised h; dip test on nearest-unit pairs (exp_train_dynamics)

  CUDA_VISIBLE_DEVICES=6 env -u LD_LIBRARY_PATH .venv/bin/python scripts/exp_lowk_lambda.py --subset 0 --lam 0.05
  .venv/bin/python scripts/exp_lowk_lambda.py --summary
Output: stageA/runs/lejepa_lowk_s{s}_lam{lam}/, stageA/analysis/lowk_lambda.json
"""
import argparse
import fcntl
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    sys.path.insert(0, str(p))

OUT = ROOT / "stageA" / "analysis" / "lowk_lambda.json"
K_SUB, STEPS = 10, 3660
LAMS = (0.01, 0.05, 0.1, 0.2, 0.5)
K100 = {0.01: "lejepa-lam0.01", 0.02: "lejepa-lam0.02", 0.05: "lejepa", 0.1: "lejepa-lam0.1",
        0.2: "lejepa-lam0.2", 0.5: "lejepa-lam0.5", 1.0: "lejepa-lam1.0"}


def subset_units(s, all_units):
    return np.sort(np.random.default_rng(1000 + s).choice(all_units, K_SUB, replace=False))


def run(s, lam, workers):
    import torch
    from evaluate import collect_views, embed
    from exp_fair_eval import std_pca
    from exp_train_dynamics import hdb, dbcv, dip, sq_dist_normed, pair_index
    from spike_dataset import SpikeCache, EvalSpikeDataset, SSLSpikeDataset
    from train import train, load_encoder

    cache = SpikeCache(ROOT / "stageA" / "drifting")
    sc = cache.sessions[cache.session_ids[0]]
    units = subset_units(s, np.unique(np.asarray(sc.global_id)))
    n_train = len(SSLSpikeDataset(cache, time_range=(0.0, 0.8), origin="com", n_local=0, units=units))
    epochs = max(1, round(STEPS / (n_train // 256)))
    out = ROOT / "stageA" / "runs" / f"lejepa_lowk_s{s}_lam{lam}"
    if not (out / "encoder.pt").exists():
        train(ROOT / "stageA" / "drifting", out, method="lejepa", origin="com", epochs=epochs, lamb=lam,
              num_workers=workers, seed=s, units=units, keep_every=0)
    enc, _ = load_encoder(str(out / "encoder.pt"), "cuda")

    wf, xy, mask, lab = collect_views(EvalSpikeDataset(cache, origin="com"), max_n=20000)
    keep = np.isin(lab["global_id"], units)
    y = np.asarray(lab["global_id"])[keep]
    h = embed(enc, wf[keep], xy[keep], mask[keep], "cuda")
    X = std_pca(h)
    rng = np.random.default_rng(0)
    same, diff = pair_index(y, rng, n=5000)
    sub = np.concatenate([rng.choice(np.flatnonzero(y == u), min(30, int((y == u).sum())), replace=False)
                          for u in np.unique(y)])
    r = dict(subset=s, lam=lam, units=units.tolist(), n_train=n_train, epochs=epochs, n_eval=int(keep.sum()),
             dist_ratio=sq_dist_normed(h[same[:, 0]], h[same[:, 1]]) / sq_dist_normed(h[diff[:, 0]], h[diff[:, 1]]),
             dbcv=dbcv(X, y, sub), **hdb(X, y), **dip(X, y))
    r["frac_units"] = r["hdb_units"] / K_SUB
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT.with_suffix(".lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        res = json.loads(OUT.read_text()) if OUT.exists() else {}
        res[f"s{s}_lam{lam}"] = r
        OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(r), flush=True)


def summary():
    res = json.loads(OUT.read_text())
    fe = json.loads((ROOT / "stageA" / "analysis" / "fair_eval.json").read_text())
    dy = json.loads((ROOT / "stageA" / "analysis" / "train_dynamics.json").read_text())
    print("K = 10 (3 subsets)                         | K = 100 (3 seeds)")
    print("lam    frac_units   ARI    DBCV  dist_ratio dip  | frac_units  DBCV  dist_ratio dip")
    for lam in LAMS:
        rs = [v for v in res.values() if v["lam"] == lam]
        m = lambda k: np.mean([v[k] for v in rs]) if rs else np.nan
        name = K100[lam]
        f100 = np.mean([fe[f"{name}_s{s}"]["base"]["summary"]["units_ge80_default"] for s in range(3)]) / 100
        d = [dy[name][str(s)]["30"] for s in range(3) if name in dy and "30" in dy[name].get(str(s), {})]
        g = lambda k: np.mean([x[k] for x in d]) if d else np.nan
        r100 = np.mean([x["align_unit_h"] / x["dist_other_h"] for x in d]) if d else np.nan
        print(f"{lam:<5} {m('frac_units'):8.2f} ({len(rs)}) {m('hdb_ari'):6.3f} {m('dbcv'):7.3f} {m('dist_ratio'):8.3f} "
              f"{m('dip_frac'):6.2f} | {f100:8.2f} {g('dbcv'):7.3f} {r100:8.3f} {g('dip_frac'):6.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", type=int)
    ap.add_argument("--lam", type=float)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    summary() if a.summary else run(a.subset, a.lam, a.workers)
