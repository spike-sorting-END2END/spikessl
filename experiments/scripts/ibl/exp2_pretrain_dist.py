"""
Experiment II (docs/notes/2026-11-22_plan.md, (c) II): which pretraining distribution helps the IBL benchmark?

Sources (SpikeCache folders; one session per recording / insertion):
  S1  sim v1                      stageA/sim_train            8 recordings
  S2  sim v2 (IBL-matched)        stageA/sim_train_v2         8 recordings
  S3  IBL, same mice other days   stageA/ibl_pool/S3          DY_009 x 8 + DY_016 x 8 other days (other sites)
  S4  IBL, same mouse same day,   stageA/ibl_pool/S4          DY_016 2020-09-12 probe01 (target is probe00)
      other probe
  S5  IBL, other mice same site   stageA/ibl_pool/S5          repeated site, 10 mice / labs
  S6  IBL, other mice other sites stageA/ibl_pool/S6          Brain Wide Map, 10 mice / labs
  V*  sim variants (not IBL-tuned) stageA/sim_var_{noise,dense,drift,shape}
Groups: S1..S6 alone; M1 = S1 + V (all simulations never matched to IBL); M2 = S3 + S4 + S5 + S6 (all real);
M3 = M1 + M2. The two target insertions (CEED's DY_009 2020-02-27 probe00, DY_016 2020-09-12 probe00) are in
no source.
Two modes per group:
  equal  N_EQ units in total (equal share per source in a mixture), seeded random units, 200 spikes per unit;
         10840 steps
  all    every unit of every source, at most 200 spikes per unit; 32520 steps (B2: more data needs more steps)
Pools are written as subsampled copies (stageA/exp2_pools/<group>_<mode>/) with unique global ids.
Pretraining: VICReg, weak/large views (the paper's method), d = 128, 3 seeds.
Fine-tuning on the IBL train split (all 400 units, no labels) for 1, 3, 10, 30 epochs, encoder + projector
initialised from the pretrained model (as finetune_from_sim ft_p1); evaluation of the pretrained model itself
(0 epochs) and every fine-tuned one on the IBL test split as finetune_from_sim.evaluate (P1, HDBSCAN default /
best, + location 5 um).

  env -u LD_LIBRARY_PATH .venv/bin/python scripts/ibl/exp2_pretrain_dist.py pool <group> <mode>
  CUDA_VISIBLE_DEVICES=6 env -u LD_LIBRARY_PATH .venv/bin/python scripts/ibl/exp2_pretrain_dist.py pretrain <group> <mode> <seed>
  CUDA_VISIBLE_DEVICES=6 env -u LD_LIBRARY_PATH .venv/bin/python scripts/ibl/exp2_pretrain_dist.py ft <group> <mode> <seed> <epochs>
  CUDA_VISIBLE_DEVICES=6 env -u LD_LIBRARY_PATH .venv/bin/python scripts/ibl/exp2_pretrain_dist.py eval <group> <mode> <seed> <epochs>
  .venv/bin/python scripts/ibl/exp2_pretrain_dist.py summary
Output: stageA/exp2_runs/<group>_<mode>_s<seed>[/ft_e<epochs>], stageA/analysis/exp2_pretrain_dist.json
"""
from __future__ import annotations

import fcntl
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts", ROOT / "scripts" / "ibl"):
    sys.path.insert(0, str(p))
SA = ROOT / "stageA"
POOLS, RUNS = SA / "exp2_pools", SA / "exp2_runs"
OUT = SA / "analysis" / "exp2_pretrain_dist.json"
WEAK = dict(R_local=70.0, C_local=16, strong=dict(drift=15.0, origin_noise=4.0))
SOURCES = dict(S1=SA / "sim_train", S2=SA / "sim_train_v2", S3=SA / "ibl_pool" / "S3", S4=SA / "ibl_pool" / "S4",
               S5=SA / "ibl_pool" / "S5", S6=SA / "ibl_pool" / "S6",
               Vnoise=SA / "sim_var_noise", Vdense=SA / "sim_var_dense", Vdrift=SA / "sim_var_drift",
               Vshape=SA / "sim_var_shape")
GROUPS = dict(S1=["S1"], S2=["S2"], S3=["S3"], S4=["S4"], S5=["S5"], S6=["S6"],
              M1=["S1", "Vnoise", "Vdense", "Vdrift", "Vshape"], M2=["S3", "S4", "S5", "S6"])
GROUPS["M3"] = GROUPS["M1"] + GROUPS["M2"]
N_EQ, SPU = 400, 200
STEPS = dict(equal=10840, all=32520)
PER_SPIKE = ("wf", "xy", "chan_idx", "n_ch", "peak_ch", "peak_y", "amp", "global_id", "frame", "gt_loc",
             "loc_com", "loc_mono")


def sessions_of(folder):
    return [json.loads((f / "info.json").read_text())["session"] for f in sorted(folder.glob("session_*"))]


def build_pool(group, mode):
    out = POOLS / f"{group}_{mode}"
    if (out / "index.json").exists():
        print(out.name, "exists"); return
    rng = np.random.default_rng(0)
    srcs = GROUPS[group]
    # all units of each source: (source, session, local global_id)
    units = {s: [(k, u) for k in sessions_of(SOURCES[s])
                 for u in np.unique(np.load(SOURCES[s] / f"session_{k:02d}" / "global_id.npy"))] for s in srcs}
    if mode == "equal":
        share = [N_EQ // len(srcs) + (i < N_EQ % len(srcs)) for i in range(len(srcs))]
        chosen = {s: set(map(tuple, np.array(units[s], dtype=object)[rng.choice(len(units[s]), n, replace=False)].tolist()))
                  for s, n in zip(srcs, share)}
    else:
        chosen = {s: set(units[s]) for s in srcs}
    infos, j, gid0 = [], 0, 0
    for s in srcs:
        for k in sessions_of(SOURCES[s]):
            src = SOURCES[s] / f"session_{k:02d}"
            g = np.load(src / "global_id.npy")
            keep_u = np.array(sorted(u for (kk, u) in chosen[s] if kk == k))
            if len(keep_u) == 0:
                continue
            idx = []
            for u in keep_u:
                ii = np.where(g == u)[0]
                idx.append(np.sort(rng.choice(ii, min(SPU, len(ii)), replace=False)))
            idx = np.concatenate(idx)
            dst = out / f"session_{j:02d}"
            dst.mkdir(parents=True, exist_ok=True)
            for name in PER_SPIKE:
                a = np.load(src / f"{name}.npy", mmap_mode="r")
                v = np.asarray(a[idx])
                if name == "global_id":
                    _, inv = np.unique(v, return_inverse=True)
                    v = (inv + gid0).astype(np.int32)
                np.save(dst / f"{name}.npy", v)
            for f in src.iterdir():
                if f.suffix == ".npy" and f.stem not in PER_SPIKE:
                    shutil.copy(f, dst / f.name)
            info = json.loads((src / "info.json").read_text())
            info.update(session=j, day=0.0, source=s, source_session=k, n_spikes=int(len(idx)),
                        n_units=int(len(keep_u)))
            (dst / "info.json").write_text(json.dumps(info, indent=2, default=float))
            infos.append(info)
            gid0 += len(keep_u); j += 1
    table = np.zeros((len(infos), gid0), np.int8)
    for i in range(len(infos)):
        table[i, np.unique(np.load(out / f"session_{i:02d}" / "global_id.npy"))] = 1
    np.save(out / "identity_table.npy", table)
    (out / "index.json").write_text(json.dumps(dict(sessions=infos), indent=2, default=float))
    print(f"{out.name}: {len(infos)} sessions, {gid0} units, {sum(i['n_spikes'] for i in infos)} spikes "
          + str({s: len(chosen[s]) for s in srcs}), flush=True)


def run_dir(group, mode, seed):
    return RUNS / f"{group}_{mode}_s{seed}"


def pretrain(group, mode, seed):
    from train import train
    out = run_dir(group, mode, seed)
    if (out / "encoder.pt").exists():
        print(out.name, "exists"); return
    folder = POOLS / f"{group}_{mode}"
    n = sum(i["n_spikes"] for i in json.loads((folder / "index.json").read_text())["sessions"])
    epochs = max(1, round(STEPS[mode] / (n // 256)))
    train(folder, out, method="vicreg", origin="com", epochs=epochs, batch_size=256, lr=5e-4, seed=seed,
          time_range=None, view_kwargs=WEAK, warmup_epochs=min(2.0, 0.25 * epochs), keep_every=0)


def finetune(group, mode, seed, epochs):
    from train import train
    out = run_dir(group, mode, seed) / f"ft_e{epochs}"
    if (out / "encoder.pt").exists():
        print(out.name, "exists"); return
    train(SA / "ibl", out, method="vicreg", origin="com", epochs=epochs, batch_size=256, num_workers=4, seed=seed,
          sessions=[0], time_range=None, view_kwargs=WEAK, warmup_epochs=min(2.0, 0.1 * epochs), keep_every=0,
          init=str(run_dir(group, mode, seed) / "encoder.pt"), init_proj=True)


def evaluate(group, mode, seed, epochs):
    import torch
    from evaluate import collect_views, embed
    from exp_fair_eval import std_pca, evaluate_features
    from spike_dataset import SpikeCache, EvalSpikeDataset
    from train import load_encoder
    from eval_ibl import p1
    from loc_fixed_scale import features, units
    key = f"{group}_{mode}_s{seed}_e{epochs}"
    d = run_dir(group, mode, seed)
    ck = d / "encoder.pt" if epochs == 0 else d / f"ft_e{epochs}" / "encoder.pt"
    sc = SpikeCache(SA / "ibl", sessions=[2])
    s2 = sc.sessions[2]
    y, L = np.asarray(s2.global_id), np.asarray(s2.loc_com, np.float64)
    wf, xy, mask, _ = collect_views(EvalSpikeDataset(sc, origin="com"))
    enc, _ = load_encoder(str(ck), "cuda")
    E = np.asarray(embed(enc, wf, xy, mask, "cuda"), np.float64)
    del enc; torch.cuda.empty_cache()
    Ep = std_pca(E)
    s = evaluate_features(Ep, y)["summary"]
    sec = 0.0 if epochs == 0 else float(sum(r["seconds"] for r in json.loads((ck.parent / "history.json").read_text())))
    r = dict(group=group, mode=mode, seed=seed, epochs=epochs, p1=p1(E, y)["gmm_ari"],
             hdb_default=s["units_ge80_default"], hdb_best=s["units_ge80_best"],
             loc5=units(features(Ep, L, y)["fixed5"], y), seconds=sec)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT.with_suffix(".lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        res = json.loads(OUT.read_text()) if OUT.exists() else {}
        res[key] = r
        OUT.write_text(json.dumps(res, indent=1))
    print(key, r, flush=True)


MOUSE_OUT = SA / "analysis" / "exp2_by_mouse.json"


def mouse_ckpt(key):
    """<group>_<mode>_s<seed>_e<epochs>, or scratch_s<seed>_e<epochs> (stageA/ibl_runs_ft, 30 = ibl_runs/vicreg_weak)."""
    if key.startswith("scratch"):
        _, s, e = key.split("_")
        if e == "e30":
            return SA / "ibl_runs" / f"vicreg_weak_{s}" / "encoder.pt"
        return SA / "ibl_runs_ft" / f"scratch_{e}_{s}" / "encoder.pt"
    group, mode, s, e = key.split("_")
    d = run_dir(group, mode, int(s[1:]))
    return d / "encoder.pt" if e == "e0" else d / f"ft_{e}" / "encoder.pt"


def evaluate_by_mouse(keys):
    """The two target recordings separately: labels 0-199 = DY_009 2020-02-27, 200-399 = DY_016 2020-09-12 (each
    clustered on its own, 200 units, 20 000 test spikes): HDBSCAN default / best, + location 5 um, 10-NN accuracy
    (even spikes fit, odd test). One embedding per checkpoint."""
    import torch
    from sklearn.neighbors import KNeighborsClassifier
    from evaluate import collect_views, embed
    from exp_fair_eval import std_pca, evaluate_features
    from spike_dataset import SpikeCache, EvalSpikeDataset
    from train import load_encoder
    from loc_fixed_scale import features, units
    sc = SpikeCache(SA / "ibl", sessions=[2])
    s2 = sc.sessions[2]
    y, L = np.asarray(s2.global_id), np.asarray(s2.loc_com, np.float64)
    wf, xy, mask, _ = collect_views(EvalSpikeDataset(sc, origin="com"))
    for key in keys:
        done = json.loads(MOUSE_OUT.read_text()) if MOUSE_OUT.exists() else {}
        if key in done:
            continue
        enc, _ = load_encoder(str(mouse_ckpt(key)), "cuda")
        E = np.asarray(embed(enc, wf, xy, mask, "cuda"), np.float64)
        del enc; torch.cuda.empty_cache()
        r = {}
        for name, m in (("DY_009", y < 200), ("DY_016", y >= 200)):
            Ep, yq = std_pca(E[m]), y[m]
            sm = evaluate_features(Ep, yq)["summary"]
            knn = KNeighborsClassifier(10).fit(Ep[::2], yq[::2]).score(Ep[1::2], yq[1::2])
            r[name] = dict(hdb_default=sm["units_ge80_default"], hdb_best=sm["units_ge80_best"],
                           loc5=units(features(Ep, L[m], yq)["fixed5"], yq), knn=float(knn))
        with open(MOUSE_OUT.with_suffix(".lock"), "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            res = json.loads(MOUSE_OUT.read_text()) if MOUSE_OUT.exists() else {}
            res[key] = r
            MOUSE_OUT.write_text(json.dumps(res, indent=1))
        print(key, r, flush=True)


def summary():
    res = json.loads(OUT.read_text())
    for mode in ("equal", "all"):
        print(f"--- {mode}: HDBSCAN default (+loc5) at fine-tuning epochs 0 / 1 / 3 / 10 / 30; P1 at 0")
        for g in GROUPS:
            row = []
            for e in (0, 1, 3, 10, 30):
                rs = [v for v in res.values() if v["group"] == g and v["mode"] == mode and v["epochs"] == e]
                row.append(f"{np.mean([r['hdb_default'] for r in rs]):5.1f} ({np.mean([r['loc5'] for r in rs]):5.1f})"
                           if rs else "    -        ")
            rs0 = [v for v in res.values() if v["group"] == g and v["mode"] == mode and v["epochs"] == 0]
            p = f"{np.mean([r['p1'] for r in rs0]):.3f}" if rs0 else "  -  "
            print(f"  {g:3s} " + " | ".join(row) + f"   P1 {p}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "pool":
        build_pool(a[1], a[2])
    elif a[0] == "pretrain":
        pretrain(a[1], a[2], int(a[3]))
    elif a[0] == "ft":
        finetune(a[1], a[2], int(a[3]), int(a[4]))
    elif a[0] == "evalmouse":
        evaluate_by_mouse(a[1:])
    elif a[0] == "eval":
        evaluate(a[1], a[2], int(a[3]), int(a[4]))
    else:
        summary()
