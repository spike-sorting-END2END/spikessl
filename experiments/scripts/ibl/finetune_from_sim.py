"""
How much IBL training does simulation pretraining save? (docs/notes/2026-11-22_plan.md, (c) I)

Start: the simulation-pretrained VICReg-LV encoders stageA/arcface_runs/vicreg_s<seed> (8 simulated recordings,
no labels; weak views 70 um / 16 ch, drift 15, origin noise 4 -- the configuration of the paper's method).
Arms, all trained on the IBL train split (session_00, all 400 units, labels never used), VICReg with the same
views and learning rate as stageA/ibl_runs/vicreg_weak_s<seed>, each budget its own cosine schedule
(warm-up min(2, 0.1 x epochs) epochs):
  ft_p1   fine-tune encoder + simulated projector      epochs in {1, 3, 10, 30}
  ft_p0   fine-tune encoder, projector re-initialised   epochs in {1, 3, 10, 30}
  scratch from random initialisation                    epochs in {1, 3, 10}   (30 = stageA/ibl_runs/vicreg_weak)
  zero    the simulation encoder itself (no IBL training)
Evaluation on the IBL test split (session_02): P1 (CEED's 10 units, GMM K = 10), P4 all 400 units with K unknown
(HDBSCAN default / best of 18 settings, embedding alone) and + location at the fixed scale s_L = 5 um
(loc_fixed_scale.features 'fixed5', default setting); training seconds from history.json.

  CUDA_VISIBLE_DEVICES=6 env -u LD_LIBRARY_PATH .venv/bin/python scripts/ibl/finetune_from_sim.py train <arm> <epochs> <seed>
  CUDA_VISIBLE_DEVICES=6 env -u LD_LIBRARY_PATH .venv/bin/python scripts/ibl/finetune_from_sim.py eval [names ...]
  .venv/bin/python scripts/ibl/finetune_from_sim.py summary
Output: stageA/ibl_runs_ft/<arm>_e<epochs>_s<seed>/, stageA/analysis/ibl_finetune.json
"""
import fcntl
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts", ROOT / "scripts" / "ibl"):
    sys.path.insert(0, str(p))
RUNS = ROOT / "stageA" / "ibl_runs_ft"
OUT = ROOT / "stageA" / "analysis" / "ibl_finetune.json"
WEAK = dict(R_local=70.0, C_local=16, strong=dict(drift=15.0, origin_noise=4.0))


def pre(seed):
    return ROOT / "stageA" / "arcface_runs" / f"vicreg_s{seed}" / "encoder.pt"


def ckpt(name):
    """encoder checkpoint of a run name (arm_e<epochs>_s<seed>)."""
    arm, e, s = name.rsplit("_", 2)
    seed = int(s[1:])
    if arm == "zero":
        return pre(seed)
    if arm == "scratch" and e == "e30":
        return ROOT / "stageA" / "ibl_runs" / f"vicreg_weak_s{seed}" / "encoder.pt"
    return RUNS / name / "encoder.pt"


def train_run(arm, epochs, seed):
    from train import train
    name = f"{arm}_e{epochs}_s{seed}"
    out = RUNS / name
    if (out / "history.json").exists():
        print(name, "exists"); return
    kw = dict(init=str(pre(seed)), init_proj=arm == "ft_p1") if arm.startswith("ft") else {}
    train(ROOT / "stageA" / "ibl", out, method="vicreg", origin="com", epochs=epochs, batch_size=256,
          num_workers=4, seed=seed, sessions=[0], time_range=None, view_kwargs=WEAK,
          warmup_epochs=min(2.0, 0.1 * epochs), keep_every=0, **kw)


def hou_run(split, init, seed):
    """(c) I optional: fine-tune on group A of the HOU split only (stageA/ibl_hou/splits.json), test on the
    unseen group B with scripts/ibl/hou_eval.py. Same schedule as the from-scratch HOU reference
    stageA/ibl_runs_hou/hou_<split>_vicreg_weak (60 epochs over half the spikes = the steps of 30 epochs).
      init  ftsim  stageA/arcface_runs/vicreg_s<seed> (simulation, as ft_p1)
            ftM2   stageA/exp2_runs/M2_all_s<seed> (all real IBL insertions except the two targets)"""
    from train import train
    out = ROOT / "stageA" / "ibl_runs_hou" / f"hou_{split}_{init}_s{seed}"
    if (out / "encoder.pt").exists():
        print(out.name, "exists"); return
    units = json.loads((ROOT / "stageA" / "ibl_hou" / "splits.json").read_text())[split]["A"]
    ck = pre(seed) if init == "ftsim" else ROOT / "stageA" / "exp2_runs" / f"M2_all_s{seed}" / "encoder.pt"
    train(ROOT / "stageA" / "ibl", out, method="vicreg", origin="com", epochs=60, batch_size=256,
          num_workers=4, seed=seed, sessions=[0], time_range=None, view_kwargs=WEAK, units=units,
          warmup_epochs=2.0, keep_every=0, init=str(ck), init_proj=True)


def seconds(name):
    arm, e, s = name.rsplit("_", 2)
    h = ckpt(name).parent / "history.json"
    return 0.0 if arm == "zero" else float(sum(r["seconds"] for r in json.loads(h.read_text())))


def evaluate(names):
    import torch
    from evaluate import collect_views, embed
    from exp_fair_eval import std_pca, evaluate_features
    from spike_dataset import SpikeCache, EvalSpikeDataset
    from train import load_encoder
    from eval_ibl import p1
    from loc_fixed_scale import features, units
    sc = SpikeCache(ROOT / "stageA" / "ibl", sessions=[2])
    s2 = sc.sessions[2]
    y, L = np.asarray(s2.global_id), np.asarray(s2.loc_com, np.float64)
    wf, xy, mask, _ = collect_views(EvalSpikeDataset(sc, origin="com"))
    for n in names:
        if not ckpt(n).exists():
            print("missing", n); continue
        enc, _ = load_encoder(str(ckpt(n)), "cuda")
        E = np.asarray(embed(enc, wf, xy, mask, "cuda"), np.float64)
        Ep = std_pca(E)
        s = evaluate_features(Ep, y)["summary"]
        r = dict(p1=p1(E, y)["gmm_ari"], hdb_default=s["units_ge80_default"], hdb_best=s["units_ge80_best"],
                 loc5=units(features(Ep, L, y)["fixed5"], y), seconds=seconds(n))
        save(n, r)
        del enc; torch.cuda.empty_cache()


def save(name, r):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT.with_suffix(".lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        res = json.loads(OUT.read_text()) if OUT.exists() else {}
        res[name] = r
        OUT.write_text(json.dumps(res, indent=1))
    print(name, r, flush=True)


def summary():
    res = json.loads(OUT.read_text())
    groups = {}
    for k, v in res.items():
        groups.setdefault(k.rsplit("_", 1)[0], []).append(v)
    print(f"{'arm':16s} {'n':>2s} {'P1':>6s} {'HDB':>11s} {'best':>11s} {'+loc5':>11s} {'min':>6s}")
    for g in sorted(groups, key=lambda g: (g.split("_e")[0], int(g.rsplit("_e", 1)[1]))):
        v = groups[g]
        m = lambda k: (np.mean([x[k] for x in v]), np.std([x[k] for x in v]))
        print(f"{g:16s} {len(v):2d} {m('p1')[0]:6.3f} {m('hdb_default')[0]:6.1f}±{m('hdb_default')[1]:3.1f} "
              f"{m('hdb_best')[0]:6.1f}±{m('hdb_best')[1]:3.1f} {m('loc5')[0]:6.1f}±{m('loc5')[1]:3.1f} "
              f"{m('seconds')[0] / 60:6.1f}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "hou":
        hou_run(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif cmd == "train":
        train_run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif cmd == "eval":
        names = sys.argv[2:] or ([f"zero_e0_s{s}" for s in range(3)] +
                                 [f"{a}_e{e}_s{s}" for a in ("ft_p1", "ft_p0") for e in (1, 3, 10, 30) for s in range(3)] +
                                 [f"scratch_e{e}_s{s}" for e in (1, 3, 10, 30) for s in range(3)])
        done = json.loads(OUT.read_text()) if OUT.exists() else {}
        evaluate([n for n in names if n not in done])
    else:
        summary()
