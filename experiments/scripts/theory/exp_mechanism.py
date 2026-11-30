"""
X2-X4 of docs/workshop-arxiv-mechanism/arxiv_v2_content_plan.md: spike-level tests of the predictions of T1-T4.
All runs: the workshop setting (stage_a defaults: com origin, default views with 4 local views, batch 256,
lr 5e-4), exactly 3660 steps (= 30 epochs of stageA/drifting), warm-up 244 steps, 2 seeds. Evaluation as
exp_fair_eval (20 000 spikes of stageA/drifting, h -> std -> PCA-10 -> std): HDBSCAN units >= 0.8 at the default
and best of 18 settings, ARI, DBCV, dip test on nearest-unit pairs (exp_train_dynamics).

  X2 sigreg   LeJEPA, SIGReg weight lambda x projector width d_z in {16, 256} (d_z = 64 exists: lejepa-lam*)
              and no projector (SIGReg and invariance on h, d = 128; lambda = 0.05 exists: lejepa-noproj).
              Predictions P6 (the harm of lambda falls with d) and P7 (h is hurt more than z).
  X3 pk       P units x 256/P spikes per batch, P in {8, 32, 128}: SimCLR tau 0.1 / 0.2, VICReg (projector) and
              VICReg without projector (on h, d = 128). Random batches exist (simclr, simclr-tau0.2, vicreg,
              vicreg-noproj). Predictions P3 (contrastive gets worse as the same-unit fraction 1/P grows; VICReg
              with a projector does not) and P8 (VICReg on h loosens units once d > P - 1).
  X4 dino     prototypes K in {16, 64, 256, 1024} x training cache: stageA/drifting (<= 500 spikes per unit,
              near balanced) or stageA/drifting_full (all spikes, firing rates 0.1-8.2 Hz); same units, same
              evaluation spikes. Control fullsub: stageA/drifting_full_sub, a random subsample of drifting_full
              to 39 351 spikes (as drifting), so the same steps are ~30 passes and the imbalance is kept.
              Prediction P9 (imbalance and K far from the number of units split / merge units);
              per-unit analysis by firing rate with dino_by_rate.analyse.

  CUDA_VISIBLE_DEVICES=6 env -u LD_LIBRARY_PATH .venv/bin/python scripts/theory/exp_mechanism.py <job ...>
      job: x2_<dz|h>_<lam>_s<seed> | x3_<simclr0.1|simclr0.2|vicreg|vicregh>_P<P>_s<seed> | x4_<drifting|full|fullsub>_K<K>_s<seed>
  .venv/bin/python scripts/theory/exp_mechanism.py summary
Output stageA/runs_mech/<job>/, stageA/analysis/mechanism.json
"""
from __future__ import annotations

import fcntl
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts", ROOT / "scripts" / "theory"):
    sys.path.insert(0, str(p))
RUNS = ROOT / "stageA" / "runs_mech"
OUT = ROOT / "stageA" / "analysis" / "mechanism.json"
STEPS, WARM = 3660, 244
STAGE_A = dict(origin="com", batch_size=256, num_workers=8, tau_t=0.04, center_momentum=0.9, tau_plus=0.01,
               tau_moco=0.2, loca_k=4)


def spec(job):
    """job name -> (training cache, train kwargs, metadata)."""
    p = job.split("_")
    cache = ROOT / "stageA" / "drifting"
    if p[0] == "x2":
        lam = float(p[2])
        kw = dict(method="lejepa", lamb=lam)
        if p[1] == "h":
            kw["no_projector"] = True
        else:
            kw["proj_dim"] = int(p[1])
        meta = dict(exp="x2", place="h" if p[1] == "h" else "z", d=128 if p[1] == "h" else int(p[1]), lam=lam)
    elif p[0] == "x3":
        P = int(p[2][1:])
        kw = dict(pk=(P, 256 // P))
        if p[1].startswith("simclr"):
            kw.update(method="simclr", tau=float(p[1][6:]))
        else:
            kw.update(method="vicreg", no_projector=p[1] == "vicregh")
        meta = dict(exp="x3", obj=p[1], P=P)
    elif p[0] == "x4":
        if p[1] == "full":
            cache = ROOT / "stageA" / "drifting_full"
        elif p[1] == "fullsub":   # control: random subsample of drifting_full to the size of drifting (imbalance kept)
            cache = ROOT / "stageA" / "drifting_full_sub"
        kw = dict(method="dino", K=int(p[2][1:]))
        meta = dict(exp="x4", cache=p[1], K=int(p[2][1:]))
    seed = int(p[-1][1:])
    return cache, kw, dict(meta, seed=seed)


def evaluate(ckpt):
    from evaluate import collect_views, embed
    from exp_fair_eval import std_pca, evaluate_features
    from exp_train_dynamics import dbcv, dip
    from spike_dataset import EvalSpikeDataset, SpikeCache
    from train import load_encoder
    c = SpikeCache(ROOT / "stageA" / "drifting")
    wf, xy, mask, lab = collect_views(EvalSpikeDataset(c, origin="com"), max_n=20000)
    y = np.asarray(lab["global_id"])
    enc, _ = load_encoder(str(ckpt), "cuda")
    H = embed(enc, wf, xy, mask, "cuda")
    X = std_pca(H)
    s = evaluate_features(X, y)["summary"]
    sub = np.random.default_rng(0).choice(len(y), 5000, replace=False)
    r = dict(units_default=s["units_ge80_default"], units_best=s["units_ge80_best"], ari=s["ari_all_default"],
             dbcv=dbcv(X, y, sub))
    r.update(dip(X, y))
    # same-unit / other-unit distance ratio of normalised h (exp_lowk_lambda's dist_ratio)
    Hn = H / np.linalg.norm(H, axis=1, keepdims=True)
    g = np.random.default_rng(1)
    i, j = g.integers(len(y), size=40000), g.integers(len(y), size=40000)
    same = y[i] == y[j]
    d = ((Hn[i] - Hn[j]) ** 2).sum(1)
    r["dist_ratio"] = float(d[same & (i != j)].mean() / d[~same].mean())
    return r


def save(key, r):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT.with_suffix(".lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        res = json.loads(OUT.read_text()) if OUT.exists() else {}
        res[key] = r
        OUT.write_text(json.dumps(res, default=float))
    print(key, {k: v for k, v in r.items() if not isinstance(v, (list, dict))}, flush=True)


def run(job):
    from spike_dataset import SpikeCache, SSLSpikeDataset
    from train import train
    if OUT.exists() and job in json.loads(OUT.read_text()):
        print(job, "done"); return
    cache, kw, meta = spec(job)
    out = RUNS / job
    t0 = time.time()
    if not (out / "fit.json").exists():
        n = len(SSLSpikeDataset(SpikeCache(cache), time_range=(0.0, 0.8), origin="com", n_local=0, seed=0))
        spe = n // 256
        train(cache, out, epochs=30, max_steps=STEPS, warmup_epochs=WARM / spe, seed=meta["seed"], keep_every=0,
              **STAGE_A, **kw)
        (out / "fit.json").write_text(json.dumps(dict(n_train=n, train_s=time.time() - t0)))
    r = dict(meta, **evaluate(out / "encoder.pt"))
    if meta["exp"] == "x4":
        from dino_by_rate import analyse, rates
        a = analyse(out, ROOT / "stageA" / "drifting", rates())
        r.update(protos_used=a["protos_used"], by_tercile=a["by_tercile"], spearman_rate=a["spearman_rate"])
    save(job, r)


def summary():
    res = json.loads(OUT.read_text())
    groups = {}
    for k, r in res.items():
        g = {kk: v for kk, v in r.items() if kk in ("exp", "place", "d", "lam", "obj", "P", "cache", "K")}
        groups.setdefault(json.dumps(g, sort_keys=True), []).append(r)
    for g, rs in sorted(groups.items()):
        print(g, f"n={len(rs)}", " ".join(f"{m} {np.nanmean([r[m] for r in rs]):.3f}"
                                         for m in ("units_default", "units_best", "ari", "dbcv", "dist_ratio")))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "summary":
        summary()
    else:
        for j in a:
            run(j)
