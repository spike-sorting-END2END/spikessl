"""
E1 of docs/notes/2026-11-27_plan.md: how many seconds of the recording to be sorted are needed for calibration,
and how well online sorting (encode + nearest-centroid assignment, no re-clustering) works.

Data: the simulated test recording (seed 0, 600 s, as stageA/drifting) re-cached WITHOUT the 500-spikes-per-unit
cap (stageA/drifting_full), so a t-second window holds the spikes it would really hold; the noise bank (used by the
augmentation) is cut from 1-s chunks every 15 s, so that training on [0, t) uses only noise from [0, t).
  calibration window  [0, t) s, t in {30, 60, 120, 300, 480}: the only spikes used for training and for the online
                      clustering
  evaluation window   [480, 600) s, never trained on (20 000 spikes sampled)
Starts: scratch, or "pre" = B2_vicreg_n16_d128_t32520_s<seed> (16 other simulated recordings, 1517 units: the
"other subjects" model; encoder + projector). Budgets: 366 / 1220 / 3660 steps (3 / 10 / 30 full-set epochs of
stageA/drifting), warm-up min(2 epochs, 25 %). "zero": the pre model without training.
VICReg-LV, weak views, d = 128, 3 seeds.
Metrics on the evaluation window:
  offline  h -> std -> PCA-10 -> std on the evaluation spikes; HDBSCAN default / best of 18 (units >= 0.8), ARI;
           + location (5 um, drift-registered over the whole recording, as exp_data_scaling); kNN (80/20 in time)
  online   standardiser + PCA fitted on the calibration-window embeddings; HDBSCAN (default) on the calibration
           window; each evaluation spike goes to the nearest cluster centroid, or is left unassigned if its distance
           exceeds that cluster's 95th-percentile member distance. units >= 0.8 (unassigned = miss), coverage, and
           units without the rejection.
Latency (`latency`): encoder throughput on GPU and CPU, batch 1 and 1024.

  env -u LD_LIBRARY_PATH .venv/bin/python scripts/exp_calibration.py build
  CUDA_VISIBLE_DEVICES=6 env -u LD_LIBRARY_PATH .venv/bin/python scripts/exp_calibration.py run <t> <scratch|pre> <steps> <seed>
  CUDA_VISIBLE_DEVICES=6 env -u LD_LIBRARY_PATH .venv/bin/python scripts/exp_calibration.py zero <seed>
  CUDA_VISIBLE_DEVICES=6 env -u LD_LIBRARY_PATH .venv/bin/python scripts/exp_calibration.py latency
  .venv/bin/python scripts/exp_calibration.py summary
Output: stageA/runs_calib/<run>/, stageA/analysis/calibration.json
"""
import fcntl
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    sys.path.insert(0, str(p))
DATA = ROOT / "stageA" / "drifting_full"
RUNS = ROOT / "stageA" / "runs_calib"
OUT = ROOT / "stageA" / "analysis" / "calibration.json"
PRE = ROOT / "stageA" / "runs_scaling" / "B2_vicreg_n16_d128_t32520_s{seed}" / "encoder.pt"
WEAK = dict(R_local=70.0, C_local=16, strong=dict(drift=15.0, origin_noise=4.0))
FS, T_EVAL, TS = 30000.0, 480.0, (30, 60, 120, 300, 480)


def build():
    """Same generator call as stage_a.build_stage_a_data (seed 0), no per-unit spike cap."""
    from spikeinterface.generation import generate_drifting_recording
    from spike_dataset import cache_session
    from stage_a import _write_index
    if (DATA / "index.json").exists():
        print("already cached"); return
    _, rec, gt, extra = generate_drifting_recording(
        num_units=100, duration=600.0, probe_name="Neuropixels1-128", seed=0,
        generate_displacement_vector_kwargs=dict(
            displacement_sampling_frequency=5.0, drift_start_um=[0, 20.0], drift_stop_um=[0, -20.0], drift_step_um=1,
            motion_list=[dict(drift_mode="zigzag", non_rigid_gradient=None, t_start_drift=60.0, t_end_drift=None,
                              period_s=200.0)]),
        extra_outputs=True)
    meta = dict(session=0, day=0, unit_locations=extra["unit_locations"],
                within_drift=dict(unit_displacements=extra["unit_displacements"],
                                  sampling_frequency=extra["displacement_sampling_frequency"]))
    info = cache_session(rec, gt, meta, DATA / "session_00", seed=0, max_spikes_per_unit=None, n_jobs=16,
                         noise_chunk_s=np.arange(0, 600, 15.0))   # 40 chunks: every calibration window has noise
    _write_index(DATA, info, 100)
    # consistency with the capped cache: its spikes must be a subset of this one
    a = np.load(ROOT / "stageA" / "drifting" / "session_00" / "frame.npy")
    b = np.load(DATA / "session_00" / "frame.npy")
    print(f"{len(b)} spikes, {info['n_units']} units; capped cache {len(a)} spikes, "
          f"{np.isin(a, b).mean():.4f} of them present here")


def cache():
    from spike_dataset import SpikeCache
    return SpikeCache(DATA)


def q_of(sc, t):
    """Fraction of spikes before t seconds (SpikeCache time ranges are spike-time quantiles)."""
    return float(np.mean(np.asarray(sc.frame) < t * FS))


class Std:
    """std -> PCA-10 -> std, fitted on one set and applied to another (online)."""
    def __init__(self, Z, n=10):
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
        self.s1 = StandardScaler().fit(Z)
        self.pca = PCA(n, random_state=0).fit(self.s1.transform(Z))
        self.s2 = StandardScaler().fit(self.pca.transform(self.s1.transform(Z)))

    def __call__(self, Z):
        return self.s2.transform(self.pca.transform(self.s1.transform(Z)))


def views(c, lo, hi, max_n=20000, seed=0):
    from evaluate import collect_views
    from spike_dataset import EvalSpikeDataset
    return collect_views(EvalSpikeDataset(c, time_range=(lo, hi), origin="com"), max_n=max_n, seed=seed)


def online(Ec, Ee, ye):
    from sklearn.cluster import HDBSCAN
    from evaluate import unit_accuracy
    from exp_fair_eval import DEFAULT
    f = Std(Ec)
    Xc, Xe = f(Ec), f(Ee)
    lab = HDBSCAN(min_cluster_size=DEFAULT[0]).fit_predict(Xc)
    cl = np.unique(lab[lab >= 0])
    if len(cl) == 0:
        return dict(online_units=0, online_units_noreject=0, online_coverage=0.0, calib_clusters=0)
    cen = np.stack([Xc[lab == k].mean(0) for k in cl])
    rad = np.array([np.percentile(np.linalg.norm(Xc[lab == k] - cen[j], axis=1), 95) for j, k in enumerate(cl)])
    d = np.linalg.norm(Xe[:, None] - cen[None], axis=2)
    j = d.argmin(1)
    pred = np.where(d[np.arange(len(j)), j] <= rad[j], j, -1)
    return dict(online_units=int((unit_accuracy(ye, pred) >= 0.8).sum()),
                online_units_noreject=int((unit_accuracy(ye, j) >= 0.8).sum()),
                online_coverage=float((pred >= 0).mean()), calib_clusters=int(len(cl)))


def evaluate(ckpt, t, ts_online=None, t0=0):
    """Offline metrics on the evaluation window, online metrics for calibration window(s) ts_online (default t)."""
    from sklearn.cluster import HDBSCAN
    from sklearn.neighbors import KNeighborsClassifier
    from evaluate import embed, unit_accuracy
    from exp_fair_eval import std_pca, evaluate_features, knn_scale, DEFAULT
    from exp_loc_features import estimate_drift
    from train import load_encoder
    c = cache()
    sc = c.sessions[c.session_ids[0]]
    qe = q_of(sc, T_EVAL)
    enc, _ = load_encoder(str(ckpt), "cuda")
    wf, xy, mask, lab = views(c, qe, 1.0)
    ye, frame = np.asarray(lab["global_id"]), np.asarray(lab["frame"])
    Ee = embed(enc, wf, xy, mask, "cuda")
    E = std_pca(Ee)
    s = evaluate_features(E, ye)["summary"]
    com = np.asarray(sc.loc_com).copy()
    com[:, 1] -= estimate_drift(com[:, 1], np.asarray(sc.amp), np.asarray(sc.frame))
    L = com[lab["index"]]
    Xl = np.concatenate([E / knn_scale(E), (L - L.mean(0)) / 5.0], 1)
    loc = int((unit_accuracy(ye, HDBSCAN(min_cluster_size=DEFAULT[0]).fit_predict(Xl)) >= 0.8).sum())
    ref = frame < np.quantile(frame, 0.8)
    knn = KNeighborsClassifier(10).fit(E[ref], ye[ref]).score(E[~ref], ye[~ref])
    r = dict(hdb_default=s["units_ge80_default"], hdb_best=s["units_ge80_best"], loc5=loc, knn=float(knn),
             ari=s["ari_all_default"], n_eval_units=int(len(np.unique(ye))))
    on = {}
    for tt in (ts_online or [t]):
        wfc, xyc, mc, _ = views(c, q_of(sc, t0) if t0 else 0.0, q_of(sc, tt))
        on[tt] = online(embed(enc, wfc, xyc, mc, "cuda"), Ee, ye)
    if ts_online is None:
        r.update(on[t])
    else:
        r["online"] = {str(k): v for k, v in on.items()}
    return r


def save(key, r):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT.with_suffix(".lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        res = json.loads(OUT.read_text()) if OUT.exists() else {}
        res[key] = r
        OUT.write_text(json.dumps(res, indent=1))
    print(key, r, flush=True)


def run(t, start, steps, seed, t0=0):
    """Calibration window [t0, t) s; t0 > 0 (added 2026-11-29) tests windows that start after the drift onset (60 s)."""
    from spike_dataset import SSLSpikeDataset
    from train import train
    key = f"cal_t{t}_{start}_k{steps}_s{seed}" + (f"_from{t0}" if t0 else "")
    c = cache()
    sc = c.sessions[c.session_ids[0]]
    q = q_of(sc, t)
    q0 = q_of(sc, t0) if t0 else 0.0
    ntr = len(SSLSpikeDataset(c, time_range=(q0, q), origin="com", n_local=0, seed=seed))
    out = RUNS / key
    tic = time.time()
    if not (out / "encoder.pt").exists():
        kw = dict(init=str(PRE).format(seed=seed), init_proj=True) if start == "pre" else {}
        train(DATA, out, method="vicreg", origin="com", max_steps=steps, batch_size=256, lr=5e-4, seed=seed,
              time_range=(q0, q), view_kwargs=WEAK, warmup_epochs=min(2.0, 0.25 * steps / max(1, ntr // 256)),
              keep_every=0, **kw)
    train_s = time.time() - tic
    save(key, dict(t=t, t0=t0, start=start, steps=steps, seed=seed, n_train=ntr, train_s=train_s,
                   **evaluate(out / "encoder.pt", t, t0=t0)))


def zero(seed):
    save(f"cal_zero_s{seed}", dict(t=0, start="zero", steps=0, seed=seed,
                                   **evaluate(str(PRE).format(seed=seed), None, ts_online=list(TS))))


def latency():
    import torch
    from evaluate import embed
    from train import load_encoder
    c = cache()
    wf, xy, mask, _ = views(c, 0.0, 1.0, max_n=8192)
    r = {}
    for dev in ("cuda", "cpu"):
        enc, _ = load_encoder(str(PRE).format(seed=0), dev)
        for b in (1, 1024):
            n = 256 if b == 1 else 8192
            embed(enc, wf[:b * 2], xy[:b * 2], mask[:b * 2], dev, batch=b)        # warm-up
            if dev == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            embed(enc, wf[:n], xy[:n], mask[:n], dev, batch=b)
            if dev == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            r[f"{dev}_b{b}"] = dict(ms_per_batch=1000 * dt / (n / b), spikes_per_s=n / dt)
    r["cpu_threads"] = torch.get_num_threads()
    save("latency", r)


def summary():
    res = json.loads(OUT.read_text())
    K = ("hdb_default", "hdb_best", "loc5", "knn", "ari", "online_units", "online_units_noreject", "online_coverage")
    for start in ("scratch", "pre"):
        for steps in (366, 1220, 3660):
            for t in TS:
                rs = [r for r in res.values() if r.get("start") == start and r.get("steps") == steps and r.get("t") == t]
                if rs:
                    print(f"{start:7s} k{steps:<5d} t{t:<4d} n={len(rs)} " +
                          " ".join(f"{k} {np.mean([r[k] for r in rs]):.3f}" for k in K) +
                          f" train {np.mean([r['train_s'] for r in rs]):.0f}s")
    z = [r for k, r in res.items() if k.startswith("cal_zero")]
    if z:
        print("zero  " + " ".join(f"{k} {np.mean([r[k] for r in z]):.3f}" for k in K[:5]))
        for t in TS:
            print(f"  online t{t}: " + " ".join(f"{k} {np.mean([r['online'][str(t)][k] for r in z]):.3f}"
                                             for k in K[5:]))
    if "latency" in res:
        print("latency", res["latency"])


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "build":
        build()
    elif a[0] == "run":
        run(int(a[1]), a[2], int(a[3]), int(a[4]), int(a[5]) if len(a) > 5 else 0)
    elif a[0] == "zero":
        zero(int(a[1]))
    elif a[0] == "latency":
        latency()
    elif a[0] == "summary":
        summary()
