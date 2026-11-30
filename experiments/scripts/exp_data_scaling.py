"""
Data-size scaling of the spike representation (cf. SimSort, Zhang et al. 2025, Sec. 5.6: sorting improves
almost consistently from 2^8 to 2^13 simulated training trials, with a supervised triplet loss).

Two axes, training steps held fixed so that only the amount of data changes; our method's configuration
(VICReg, weak/large local views: 70 um / 16 channels, drift 15 um, origin noise 4 um).
  A  transductive  fraction f of every unit's training spikes of the test recording itself
                   (stageA/drifting, first 80% of time, 100 units); 3660 steps (= 30 epochs of the full set)
                   f = 1 is the existing run stageA/runs/vicreg_com_neuron_s<seed>_cmp6weak
  B  open set      first n of the 8 recordings of stageA/sim_train (~95 units each, none in the test
                   recording); 10840 steps (= 8 epochs of all 8); vicreg (no labels) and supcon (supervised,
                   64 units x 4 spikes per batch; the closest of our losses to SimSort's triplet loss)
                   n = 8 is the existing run stageA/arcface_runs/<method>_s<seed>
                   simclr: SimCLR at tau = 0.5 (no labels), all n trained here (contrastive vs non-contrastive)
  M  model size    encoder width d in {64, 128, 256} (ff = 2d, 4 heads, depth 3), full training set of the test
                   recording, 30 epochs; vicreg and simclr (tau 0.5); vicreg d = 128 is the A f = 1 run
  C  compute       epochs in {10, 30, 90} at d = 128 (cosine schedule over each budget); vicreg 30 = A f = 1,
                   simclr 30 = M d = 128
  U  units vs spikes per unit (plan 2026-11-22, B3): total training spikes fixed (~11 000) on stageA/sim_train,
                   n_units in {24, 48, 95, 190, 380, 757}: a seeded random subset of recording 0 (<= 95 units) or
                   all units of the first k recordings; frac = 11 000 / spikes of the chosen units (same fraction
                   of every unit's spikes); 10840 steps as axis B; VICReg, weak views; tested on unseen units
  G  transductive grid (plan 2026-11-22, B1): width d in {64, 128, 256, 512} x budget e in {10, 30, 90}
                   full-set-epoch equivalents (e x 122 steps, cosine schedule over each budget) x fraction f in
                   {1/16, 1} of every unit's training spikes of the test recording; VICReg, weak views.
                   Reused: d128 f1 = C_vicreg_e<e>; d64/d256 f1 e30 = M_vicreg_d<d>; d128 f1/16 e30 = A_f0.0625
  B2 open-set grid (plan 2026-11-22, B2): first n in {1, 2, 4, 8, 16} recordings of stageA/sim_train16
                   (sessions 0-7 = stageA/sim_train, 8-15 = stageA/sim_train_extra, seeds 109-116; 1517 units)
                   x width d in {64, 128, 256, 512} x steps t in {3613, 10840, 32520}; vicreg (weak views),
                   simclr (tau 0.5) and supcon as axis B. Reused: d128 t10840 = axis B runs (n <= 8).
                   Warm-up min(2 epochs, 25%); n = 16 at t = 3613 rounds to 1 epoch (2709 steps)
Evaluation (all axes): the 20 000 evaluation spikes of exp_fair_eval on stageA/drifting (for B these units
were never seen): h -> std -> PCA-10 -> std; HDBSCAN units >= 0.8 at the default / best of 18 settings;
+ location: [E / knn_scale(E), (L - mean L) / 5 um] at the default setting (loc_fixed_scale); kNN: 10-NN
classifier fitted on the first 80% of the evaluation spikes in time, accuracy on the rest.

  CUDA_VISIBLE_DEVICES=6 env -u LD_LIBRARY_PATH .venv/bin/python scripts/exp_data_scaling.py A <frac> <seed>
  CUDA_VISIBLE_DEVICES=6 env -u LD_LIBRARY_PATH .venv/bin/python scripts/exp_data_scaling.py B <n> <seed> <vicreg|simclr|supcon>
  CUDA_VISIBLE_DEVICES=6 env -u LD_LIBRARY_PATH .venv/bin/python scripts/exp_data_scaling.py M <d> <seed> <vicreg|simclr>
  CUDA_VISIBLE_DEVICES=6 env -u LD_LIBRARY_PATH .venv/bin/python scripts/exp_data_scaling.py C <epochs> <seed> <vicreg|simclr>
  CUDA_VISIBLE_DEVICES=6 env -u LD_LIBRARY_PATH .venv/bin/python scripts/exp_data_scaling.py U <n_units> <seed>
  CUDA_VISIBLE_DEVICES=6 env -u LD_LIBRARY_PATH .venv/bin/python scripts/exp_data_scaling.py G <d> <epochs> <frac> <seed>
  CUDA_VISIBLE_DEVICES=6 env -u LD_LIBRARY_PATH .venv/bin/python scripts/exp_data_scaling.py B2 <n> <d> <steps> <seed> <method>
  .venv/bin/python scripts/exp_data_scaling.py summary
Output: stageA/runs_scaling/<run>/, stageA/analysis/data_scaling.json
"""
import fcntl
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    sys.path.insert(0, str(p))
OUT = ROOT / "stageA" / "analysis" / "data_scaling.json"
RUNS = ROOT / "stageA" / "runs_scaling"
WEAK = dict(R_local=70.0, C_local=16, strong=dict(drift=15.0, origin_noise=4.0))
STEPS = {"A": 3660, "B": 10840}


def evaluate(ckpt):
    from sklearn.cluster import HDBSCAN
    from sklearn.neighbors import KNeighborsClassifier
    from evaluate import collect_views, embed, unit_accuracy
    from exp_fair_eval import std_pca, evaluate_features, knn_scale, DEFAULT
    from exp_loc_features import estimate_drift
    from spike_dataset import SpikeCache, EvalSpikeDataset
    from train import load_encoder
    cache = SpikeCache(ROOT / "stageA" / "drifting")
    sc = cache.sessions[cache.session_ids[0]]
    wf, xy, mask, lab = collect_views(EvalSpikeDataset(cache, origin="com"), max_n=20000)
    idx, y, frame = lab["index"], np.asarray(lab["global_id"]), np.asarray(lab["frame"])
    com = np.asarray(sc.loc_com).copy()
    com[:, 1] -= estimate_drift(com[:, 1], np.asarray(sc.amp), np.asarray(sc.frame))
    L = com[idx]
    enc, _ = load_encoder(str(ckpt), "cuda")
    E = std_pca(embed(enc, wf, xy, mask, "cuda"))
    s = evaluate_features(E, y)["summary"]
    Xl = np.concatenate([E / knn_scale(E), (L - L.mean(0)) / 5.0], 1)
    loc = int((unit_accuracy(y, HDBSCAN(min_cluster_size=DEFAULT[0]).fit_predict(Xl)) >= 0.8).sum())
    ref = frame < np.quantile(frame, 0.8)
    knn = KNeighborsClassifier(10).fit(E[ref], y[ref]).score(E[~ref], y[~ref])
    return dict(hdb_default=s["units_ge80_default"], hdb_best=s["units_ge80_best"], loc5=loc, knn=float(knn),
                ari=s["ari_all_default"], ari_nonnoise=s["ari_nonnoise_default"])


def save(key, r):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT.with_suffix(".lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        res = json.loads(OUT.read_text()) if OUT.exists() else {}
        res[key] = r
        OUT.write_text(json.dumps(res, indent=1))
    print(key, r, flush=True)


def run_A(frac, seed):
    from spike_dataset import SpikeCache, SSLSpikeDataset
    from train import train
    key = f"A_f{frac:g}_s{seed}"
    if frac == 1:
        ck = ROOT / "stageA" / "runs" / f"vicreg_com_neuron_s{seed}_cmp6weak" / "encoder.pt"
        n = None
    else:
        cache = SpikeCache(ROOT / "stageA" / "drifting")
        n = len(SSLSpikeDataset(cache, time_range=(0.0, 0.8), origin="com", n_local=0, seed=seed, frac=frac))
        out = RUNS / key
        if not (out / "encoder.pt").exists():
            train(ROOT / "stageA" / "drifting", out, method="vicreg", origin="com",
                  epochs=max(1, round(STEPS["A"] / (n // 256))), seed=seed, view_kwargs=WEAK, frac=frac,
                  keep_every=0)
        ck = out / "encoder.pt"
    save(key, dict(axis="A", frac=frac, seed=seed, n_train=n, **evaluate(ck)))


def run_B(n, seed, method):
    from spike_dataset import SpikeCache, SSLSpikeDataset
    from train import train
    key = f"B_{method}_n{n}_s{seed}"
    if n == 8 and method != "simclr":
        ck = ROOT / "stageA" / "arcface_runs" / f"{method}_s{seed}" / "encoder.pt"
        ntr = None
    else:
        sessions = list(range(n))
        cache = SpikeCache(ROOT / "stageA" / "sim_train", sessions=sessions)
        ntr = len(SSLSpikeDataset(cache, time_range=None, origin="com", n_local=0, seed=seed))
        out = RUNS / key
        if not (out / "encoder.pt").exists():
            train(ROOT / "stageA" / "sim_train", out, method=method, origin="com",
                  epochs=max(1, round(STEPS["B"] / (ntr // 256))), batch_size=256, lr=5e-4, seed=seed,
                  time_range=None, view_kwargs=WEAK, sessions=sessions,
                  pk=(64, 4) if method == "supcon" else None, tau=0.5 if method == "simclr" else 0.1,
                  keep_every=0)
        ck = out / "encoder.pt"
    save(key, dict(axis="B", n_rec=n, method=method, seed=seed, n_train=ntr, **evaluate(ck)))


U_TOTAL = 11000


def run_U(n_units, seed):
    from spike_dataset import SpikeCache, SSLSpikeDataset
    from train import train
    key = f"U_n{n_units}_s{seed}"
    k = 1 if n_units <= 95 else {190: 2, 380: 4, 757: 8}[n_units]
    sessions = list(range(k))
    cache = SpikeCache(ROOT / "stageA" / "sim_train", sessions=sessions)
    gid = np.concatenate([np.asarray(cache.sessions[s].global_id) for s in cache.session_ids])
    allu = np.unique(gid)
    units = allu if n_units >= len(allu) else np.sort(np.random.default_rng([seed, 11]).choice(allu, n_units, False))
    n_avail = int(np.isin(gid, units).sum())
    frac = min(1.0, U_TOTAL / n_avail)
    ntr = len(SSLSpikeDataset(cache, time_range=None, origin="com", n_local=0, seed=seed, units=units, frac=frac))
    out = RUNS / key
    if not (out / "encoder.pt").exists():
        train(ROOT / "stageA" / "sim_train", out, method="vicreg", origin="com",
              epochs=max(1, round(STEPS["B"] / (ntr // 256))), batch_size=256, lr=5e-4, seed=seed,
              time_range=None, view_kwargs=WEAK, sessions=sessions, units=units, frac=frac, keep_every=0)
    save(key, dict(axis="U", n_units=int(len(units)), seed=seed, n_train=ntr, frac=frac,
                   spikes_per_unit=ntr / len(units), **evaluate(out / "encoder.pt")))


def run_MC(axis, v, seed, method):
    from train import train
    key = f"{axis}_{method}_{'d' if axis == 'M' else 'e'}{v}_s{seed}"
    d, epochs = (v, 30) if axis == "M" else (128, v)
    if method == "vicreg" and d == 128 and epochs == 30:
        ck = ROOT / "stageA" / "runs" / f"vicreg_com_neuron_s{seed}_cmp6weak" / "encoder.pt"
    else:
        name = f"M_{method}_d{d}_s{seed}" if epochs == 30 else key
        out = RUNS / name
        if not (out / "encoder.pt").exists():
            train(ROOT / "stageA" / "drifting", out, method=method, origin="com", epochs=epochs, seed=seed,
                  view_kwargs=WEAK, encoder_kwargs=dict(d=d, ff=2 * d), tau=0.5 if method == "simclr" else 0.1,
                  keep_every=0)
        ck = out / "encoder.pt"
    save(key, dict(axis=axis, method=method, d=d, epochs=epochs, seed=seed, **evaluate(ck)))


def run_G(d, epochs, frac, seed):
    from spike_dataset import SpikeCache, SSLSpikeDataset
    from train import train
    key = f"G_d{d}_e{epochs}_f{frac:g}_s{seed}"
    if d == 128 and frac == 1:
        ck = ROOT / "stageA" / "runs" / f"vicreg_com_neuron_s{seed}_cmp6weak" / "encoder.pt" if epochs == 30 \
            else RUNS / f"C_vicreg_e{epochs}_s{seed}" / "encoder.pt"
    elif d in (64, 256) and frac == 1 and epochs == 30:
        ck = RUNS / f"M_vicreg_d{d}_s{seed}" / "encoder.pt"
    elif d == 128 and frac == 0.0625 and epochs == 30:
        ck = RUNS / f"A_f0.0625_s{seed}" / "encoder.pt"
    else:
        cache = SpikeCache(ROOT / "stageA" / "drifting")
        n = len(SSLSpikeDataset(cache, time_range=(0.0, 0.8), origin="com", n_local=0, seed=seed, frac=frac))
        steps = epochs * STEPS["A"] // 30
        out = RUNS / key
        if not (out / "encoder.pt").exists():
            train(ROOT / "stageA" / "drifting", out, method="vicreg", origin="com",
                  epochs=max(1, round(steps / (n // 256))), seed=seed, view_kwargs=WEAK,
                  frac=None if frac == 1 else frac, encoder_kwargs=dict(d=d, ff=2 * d), keep_every=0)
        ck = out / "encoder.pt"
    save(key, dict(axis="G", d=d, epochs=epochs, frac=frac, seed=seed, **evaluate(ck)))


def run_B2x(n, d, steps, seed):
    """B2 cells whose epoch rounding missed the step budget by > 5 % (n 16 / 3613 steps: 1 epoch = 2709 steps,
    n 8 / 3613: 3 epochs = 4065): the same run with exactly `steps` steps (train max_steps)."""
    from spike_dataset import SpikeCache, SSLSpikeDataset
    from train import train
    key = f"B2x_vicreg_n{n}_d{d}_t{steps}_s{seed}"
    folder = ROOT / "stageA" / "sim_train16"
    sessions = list(range(n))
    ntr = len(SSLSpikeDataset(SpikeCache(folder, sessions=sessions), time_range=None, origin="com", n_local=0, seed=seed))
    out = RUNS / key
    if not (out / "encoder.pt").exists():
        train(folder, out, method="vicreg", origin="com", warmup_epochs=min(2.0, 0.25 * steps / (ntr // 256)),
              max_steps=steps, batch_size=256, lr=5e-4, seed=seed, time_range=None, view_kwargs=WEAK,
              sessions=sessions, encoder_kwargs=dict(d=d, ff=2 * d), keep_every=0)
    save(key, dict(axis="B2x", n_rec=n, d=d, steps=steps, method="vicreg", seed=seed, n_train=ntr,
                   **evaluate(out / "encoder.pt")))


U2_SESSIONS = {95: 1, 190: 2, 380: 4, 757: 8, 1517: 16}


def run_U2(total, n_units, seed):
    """B3 on stageA/sim_train16 (up to 1517 units): total training spikes fixed at `total`, n_units units from the
    first k recordings (all units of them for 95 .. 1517), exactly 10840 steps."""
    from spike_dataset import SpikeCache, SSLSpikeDataset
    from train import train
    key = f"U2_T{total}_n{n_units}_s{seed}"
    folder = ROOT / "stageA" / "sim_train16"
    sessions = list(range(U2_SESSIONS[n_units]))
    cache = SpikeCache(folder, sessions=sessions)
    gid = np.concatenate([np.asarray(cache.sessions[s].global_id) for s in cache.session_ids])
    units = np.unique(gid)
    frac = min(1.0, total / len(gid))
    ntr = len(SSLSpikeDataset(cache, time_range=None, origin="com", n_local=0, seed=seed, units=units, frac=frac))
    out = RUNS / key
    if not (out / "encoder.pt").exists():
        train(folder, out, method="vicreg", origin="com", max_steps=STEPS["B"],
              warmup_epochs=min(2.0, 0.25 * STEPS["B"] / (ntr // 256)), batch_size=256, lr=5e-4, seed=seed,
              time_range=None, view_kwargs=WEAK, sessions=sessions, units=units, frac=frac, keep_every=0)
    save(key, dict(axis="U2", total=total, n_units=int(len(units)), seed=seed, n_train=ntr, frac=frac,
                   spikes_per_unit=ntr / len(units), **evaluate(out / "encoder.pt")))


def reeval_args(r):
    """CLI arguments that re-create (and, with the checkpoint present, only re-evaluate) a saved entry."""
    a = r["axis"]
    if a == "A":
        return ["A", f"{r['frac']:g}", r["seed"]]
    if a == "B":
        return ["B", r["n_rec"], r["seed"], r["method"]]
    if a == "U":
        return ["U", r["n_units"], r["seed"]]
    if a in ("M", "C"):
        return [a, r["d"] if a == "M" else r["epochs"], r["seed"], r["method"]]
    if a == "G":
        return ["G", r["d"], r["epochs"], f"{r['frac']:g}", r["seed"]]
    if a == "B2":
        return ["B2", r["n_rec"], r["d"], r["steps"], r["seed"], r["method"]]
    return None


def run_B2(n, d, steps, seed, method):
    from spike_dataset import SpikeCache, SSLSpikeDataset
    from train import train
    key = f"B2_{method}_n{n}_d{d}_t{steps}_s{seed}"
    ntr = None
    if d == 128 and steps == STEPS["B"] and (n < 8 or (n == 8 and method != "simclr")):
        ck = RUNS / f"B_{method}_n{n}_s{seed}" / "encoder.pt" if n < 8 else \
            ROOT / "stageA" / "arcface_runs" / f"{method}_s{seed}" / "encoder.pt"
    elif d == 128 and steps == STEPS["B"] and method == "simclr" and n == 8:
        ck = RUNS / f"B_simclr_n8_s{seed}" / "encoder.pt"
    else:
        folder = ROOT / "stageA" / "sim_train16"
        sessions = list(range(n))
        cache = SpikeCache(folder, sessions=sessions)
        ntr = len(SSLSpikeDataset(cache, time_range=None, origin="com", n_local=0, seed=seed))
        out = RUNS / key
        epochs = max(1, round(steps / (ntr // 256)))
        if not (out / "encoder.pt").exists():             # warm-up 2 epochs, at most 25% (= n 8 at 10840 steps)
            train(folder, out, method=method, origin="com", warmup_epochs=min(2.0, 0.25 * epochs),
                  epochs=epochs, batch_size=256, lr=5e-4, seed=seed,
                  time_range=None, view_kwargs=WEAK, sessions=sessions, encoder_kwargs=dict(d=d, ff=2 * d),
                  pk=(64, 4) if method == "supcon" else None, tau=0.5 if method == "simclr" else 0.1,
                  keep_every=0)
        ck = out / "encoder.pt"
    save(key, dict(axis="B2", n_rec=n, d=d, steps=steps, method=method, seed=seed, n_train=ntr, **evaluate(ck)))


def summary():
    res = json.loads(OUT.read_text())
    K = ("hdb_default", "hdb_best", "loc5", "knn")
    print("A transductive (fraction of each unit's spikes)")
    for f in sorted({v["frac"] for v in res.values() if v["axis"] == "A"}):
        rs = [v for v in res.values() if v["axis"] == "A" and v["frac"] == f]
        print(f"  f={f:<7g} n={len(rs)} " + " ".join(f"{k} {np.mean([r[k] for r in rs]):.3f}±{np.std([r[k] for r in rs]):.3f}" for k in K))
    for axis, field in (("M", "d"), ("C", "epochs")):
        print(f"{axis} ({field})")
        for m in ("vicreg", "simclr"):
            for v in sorted({r[field] for r in res.values() if r["axis"] == axis}):
                rs = [r for r in res.values() if r["axis"] == axis and r["method"] == m and r[field] == v]
                if rs:
                    print(f"  {m:6s} {field}={v} ({len(rs)}) " + " ".join(f"{k} {np.mean([r[k] for r in rs]):.3f}±{np.std([r[k] for r in rs]):.3f}" for k in K))
    print("B open set (number of training recordings)")
    for m in ("vicreg", "simclr", "supcon"):
        for n in sorted({v["n_rec"] for v in res.values() if v["axis"] == "B"}):
            rs = [v for v in res.values() if v["axis"] == "B" and v["method"] == m and v["n_rec"] == n]
            if rs:
                print(f"  {m:6s} n={n} ({len(rs)}) " + " ".join(f"{k} {np.mean([r[k] for r in rs]):.3f}±{np.std([r[k] for r in rs]):.3f}" for k in K))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "summary":
        summary()
    elif a[0] == "A":
        run_A(float(a[1]), int(a[2]))
    elif a[0] == "U":
        run_U(int(a[1]), int(a[2]))
    elif a[0] == "reeval_list":                          # entries without ARI, one CLI line each
        for r in json.loads(OUT.read_text()).values():
            if "ari" not in r and reeval_args(r):
                print(" ".join(map(str, reeval_args(r))))
    elif a[0] == "B2x":
        run_B2x(int(a[1]), int(a[2]), int(a[3]), int(a[4]))
    elif a[0] == "U2":
        run_U2(int(a[1]), int(a[2]), int(a[3]))
    elif a[0] == "B2":
        run_B2(int(a[1]), int(a[2]), int(a[3]), int(a[4]), a[5])
    elif a[0] == "G":
        run_G(int(a[1]), int(a[2]), float(a[3]), int(a[4]))
    elif a[0] in ("M", "C"):
        run_MC(a[0], int(a[1]), int(a[2]), a[3])
    else:
        run_B(int(a[1]), int(a[2]), a[3])
