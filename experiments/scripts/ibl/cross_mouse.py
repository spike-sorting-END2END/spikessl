"""
Cross-mouse transfer on the CEED IBL benchmark (docs/notes/2026-11-22_plan.md, experiment II pre-test).

The 400 units are two Neuropixels recordings concatenated by CEED's combine_datasets: labels 0-199 (block A,
presumably DY_009) and 200-399 (block B, presumably DY_016). Each block is split into two halves of 100 units
by a fixed random permutation (rng 0): A1, A2, B1, B2. Training uses the IBL train split (session_00) of the
chosen units only, no labels; VICReg with the weak/large views of stageA/ibl_runs/vicreg_weak, the same number
of steps as that reference (30 epochs x 312 = 9360 steps), so smaller training sets run more epochs.
  train sets: A, B (200 units, 60 epochs), A1, A2, B1, B2 (100 units, 120 epochs); 3 seeds
  references: all400 = stageA/ibl_runs/vicreg_weak_s<seed>; sim = stageA/arcface_runs/vicreg_s<seed> (no IBL)
Evaluation: every model on the test spikes (session_02) of each quarter A1, A2, B1, B2 separately (100 units,
20 000 spikes): h -> std -> PCA-10 -> std; HDBSCAN units >= 0.8 at the default / best of 18 settings; + location
at the fixed scale 5 um (loc_fixed_scale 'fixed5', default setting); 10-NN accuracy (even spikes fit, odd test).

  CUDA_VISIBLE_DEVICES=6 env -u LD_LIBRARY_PATH .venv/bin/python scripts/ibl/cross_mouse.py train <set> <seed>
  CUDA_VISIBLE_DEVICES=6 env -u LD_LIBRARY_PATH .venv/bin/python scripts/ibl/cross_mouse.py eval <model> <seed>
  .venv/bin/python scripts/ibl/cross_mouse.py summary
Output: stageA/ibl_runs_xmouse/<set>_s<seed>/, stageA/analysis/ibl_cross_mouse.json
"""
import fcntl
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts", ROOT / "scripts" / "ibl"):
    sys.path.insert(0, str(p))
RUNS = ROOT / "stageA" / "ibl_runs_xmouse"
OUT = ROOT / "stageA" / "analysis" / "ibl_cross_mouse.json"
WEAK = dict(R_local=70.0, C_local=16, strong=dict(drift=15.0, origin_noise=4.0))
STEPS = 30 * 312


def quarters():
    q = {}
    for name, lo in (("A", 0), ("B", 200)):
        perm = lo + np.random.default_rng(0).permutation(200)
        q[name + "1"], q[name + "2"] = np.sort(perm[:100]), np.sort(perm[100:])
    return q


def train_units(s):
    q = quarters()
    return np.concatenate([q[s + "1"], q[s + "2"]]) if s in ("A", "B") else q[s]


def ckpt(model, seed):
    if model == "all400":
        return ROOT / "stageA" / "ibl_runs" / f"vicreg_weak_s{seed}" / "encoder.pt"
    if model == "sim":
        return ROOT / "stageA" / "arcface_runs" / f"vicreg_s{seed}" / "encoder.pt"
    return RUNS / f"{model}_s{seed}" / "encoder.pt"


def train_run(s, seed):
    from train import train
    out = RUNS / f"{s}_s{seed}"
    if (out / "encoder.pt").exists():
        print(out.name, "exists"); return
    units = train_units(s)
    n = 200 * len(units)                                     # 200 training spikes per unit
    train(ROOT / "stageA" / "ibl", out, method="vicreg", origin="com", epochs=round(STEPS / (n // 256)),
          batch_size=256, num_workers=4, seed=seed, sessions=[0], time_range=None, view_kwargs=WEAK,
          units=units, keep_every=0)


def evaluate(model, seed):
    import torch
    from sklearn.neighbors import KNeighborsClassifier
    from evaluate import collect_views, embed
    from exp_fair_eval import std_pca, evaluate_features
    from spike_dataset import SpikeCache, EvalSpikeDataset
    from train import load_encoder
    from loc_fixed_scale import features, units
    sc = SpikeCache(ROOT / "stageA" / "ibl", sessions=[2])
    s2 = sc.sessions[2]
    y, L = np.asarray(s2.global_id), np.asarray(s2.loc_com, np.float64)
    wf, xy, mask, _ = collect_views(EvalSpikeDataset(sc, origin="com"))
    enc, _ = load_encoder(str(ckpt(model, seed)), "cuda")
    E = np.asarray(embed(enc, wf, xy, mask, "cuda"), np.float64)
    del enc; torch.cuda.empty_cache()
    r = {}
    for qn, qu in quarters().items():
        m = np.isin(y, qu)
        Eq, yq, Lq = E[m], y[m], L[m]
        Ep = std_pca(Eq)
        s = evaluate_features(Ep, yq)["summary"]
        knn = KNeighborsClassifier(10).fit(Ep[::2], yq[::2]).score(Ep[1::2], yq[1::2])
        r[qn] = dict(hdb_default=s["units_ge80_default"], hdb_best=s["units_ge80_best"],
                     loc5=units(features(Ep, Lq, yq)["fixed5"], yq), knn=float(knn))
        print(model, seed, qn, r[qn], flush=True)
    save(f"{model}_s{seed}", r)


def save(name, r):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT.with_suffix(".lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        res = json.loads(OUT.read_text()) if OUT.exists() else {}
        res[name] = r
        OUT.write_text(json.dumps(res, indent=1))


def summary():
    res = json.loads(OUT.read_text())
    K = ("hdb_default", "hdb_best", "loc5", "knn")
    print(f"{'model':8s} {'test':4s} " + " ".join(f"{k:>12s}" for k in K))
    for model in ("all400", "A", "B", "A1", "A2", "B1", "B2", "sim"):
        rs = [v for k, v in res.items() if k.rsplit("_s", 1)[0] == model]
        if not rs:
            continue
        for qn in ("A1", "A2", "B1", "B2"):
            vals = {k: [r[qn][k] for r in rs] for k in K}
            print(f"{model:8s} {qn:4s} " + " ".join(f"{np.mean(v):7.3f}±{np.std(v):4.2f}" if k == "knn"
                                                  else f"{np.mean(v):7.1f}±{np.std(v):4.1f}" for k, v in vals.items())
                  + f"  (n={len(rs)})")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "train":
        train_run(sys.argv[2], int(sys.argv[3]))
    elif cmd == "eval":
        evaluate(sys.argv[2], int(sys.argv[3]))
    else:
        summary()
