"""
N1 (noise dose), N2 (drift amplitude) and R1 (real-time latency) for Part I, section 6 / 7.4.
Design: docs/workshop-arxiv-mechanism/N1_N2_design.md.  Evaluation only: no encoder is trained here.

Recordings: the generator call of the main evaluation recording (seed 0, 100 units, 600 s, Neuropixels 1.0-128,
zig-zag drift from 60 s, period 200 s), changing ONE parameter. Same seed -> same units, templates and spike
times (checked: noise is scaled exactly, spike trains and unit locations identical).
  N1  noise levels (6, 8) x alpha, alpha in {0.5, 0.75, 1, 1.5, 2}           family "noise"
  N2  zig-zag peak displacement A in {0, 10, 20, 40, 60} um                   family "drift"
  alpha = 1 / A = 20 is stageA/drifting, A = 0 is stageA/static (same generator call); the others are built
  into stageA/nuisance/<cond>/ with the same cache_session settings (<= 500 spikes per unit, seed 0).
Evaluation spikes: the detection filter depends on the noise (and slightly on drift), so each family is
evaluated on the spikes detected in ALL its conditions, identified by (global_id, frame); 20,000 of them
(seed 0), the same spikes in every condition.  Units with >= 20 of these spikes are scored.
Metrics per (condition, model): HDBSCAN units >= 0.8 (default setting and best of the 18-setting sweep, as
exp_fair_eval); + drift-registered centre of mass at s_L = 5 um (estimated registration, and oracle
registration with the true displacement); GMM with K = number of units; linear probe (PCA-10, time split 80/20);
registration error (median |estimated - true displacement|).

  env -u LD_LIBRARY_PATH .venv/bin/python scripts/theory/exp_nuisance.py build <cond>
  CUDA_VISIBLE_DEVICES=6 env -u LD_LIBRARY_PATH .venv/bin/python scripts/theory/exp_nuisance.py eval <cond>
  CUDA_VISIBLE_DEVICES=6 env -u LD_LIBRARY_PATH .venv/bin/python scripts/theory/exp_nuisance.py latency
  .venv/bin/python scripts/theory/exp_nuisance.py summary
Output: stageA/analysis/nuisance.json
"""
from __future__ import annotations

import fcntl
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts"):
    sys.path.insert(0, str(p))
SA = ROOT / "stageA"
OUT = SA / "analysis" / "nuisance.json"
FS = 30000.0

ALPHAS = {"n050": 0.5, "n075": 0.75, "n150": 1.5, "n200": 2.0}
AMPS = {"d10": 10.0, "d40": 40.0, "d60": 60.0}
FAMILY = dict(noise=["n050", "n075", "base", "n150", "n200"], drift=["static", "d10", "base", "d40", "d60"])
LEVEL = dict(noise=dict(n050=0.5, n075=0.75, base=1.0, n150=1.5, n200=2.0),
             drift=dict(static=0.0, d10=10.0, base=20.0, d40=40.0, d60=60.0))

MAIN = ["vicreg-weak", "vicreg", "lejepa", "simclr", "simclr-tau0.5", "dino"]
DROP = {f: [f"{m}-drop{d}" for m in ("vicreg", "lejepa", "simclr") for d in ds]
        for f, ds in (("noise", ("noise", "collision")), ("drift", ("drift", "originnoise")))}
NOCOORD = ["vicreg-ncaugnopos", "lejepa-ncaugnopos", "simclr-ncaugnopos", "dino-ncaugnopos", "vicreg-nc", "lejepa-nc"]


def folder(cond):
    return {"base": SA / "drifting", "static": SA / "static"}.get(cond, SA / "nuisance" / cond)


def families(cond):
    return [f for f, cs in FAMILY.items() if cond in cs]


def save(key, r):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT.with_suffix(".lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        res = json.loads(OUT.read_text()) if OUT.exists() else {}
        res[key] = r
        OUT.write_text(json.dumps(res, indent=1))


# ---------------------------------------------------------------- build
def build(cond):
    from spikeinterface.generation import generate_drifting_recording
    from spike_dataset import cache_session
    from stage_a import _write_index
    out = folder(cond)
    if (out / "index.json").exists():
        print(cond, "already cached"); return
    a, A = ALPHAS.get(cond, 1.0), AMPS.get(cond, 20.0)
    _, rec, gt, extra = generate_drifting_recording(
        num_units=100, duration=600.0, probe_name="Neuropixels1-128", seed=0,
        generate_noise_kwargs=dict(noise_levels=(6.0 * a, 8.0 * a), spatial_decay=25.0),
        generate_displacement_vector_kwargs=dict(
            displacement_sampling_frequency=5.0, drift_start_um=[0, A], drift_stop_um=[0, -A], drift_step_um=1,
            motion_list=[dict(drift_mode="zigzag", non_rigid_gradient=None, t_start_drift=60.0, t_end_drift=None,
                              period_s=200.0)]),
        extra_outputs=True)
    meta = dict(session=0, day=0, unit_locations=extra["unit_locations"],
                within_drift=dict(unit_displacements=extra["unit_displacements"],
                                  sampling_frequency=extra["displacement_sampling_frequency"]))
    info = cache_session(rec, gt, meta, out / "session_00", seed=0, max_spikes_per_unit=500, n_jobs=16)
    _write_index(out, info, 100)
    info.update(alpha=a, drift_A=A)
    (out / "nuisance.json").write_text(json.dumps(dict(alpha=a, drift_A=A)))
    print(cond, info["n_spikes"], "spikes", info["n_units"], "units", flush=True)


# ---------------------------------------------------------------- evaluation spikes
def keys(sc):
    return np.asarray(sc.global_id, np.int64) * 10**9 + np.asarray(sc.frame, np.int64)


def common_keys(family):
    from spike_dataset import SpikeCache
    ks = None
    for c in FAMILY[family]:
        sc = SpikeCache(folder(c)).sessions[0]
        k = keys(sc)
        ks = k if ks is None else np.intersect1d(ks, k)
    rng = np.random.default_rng(0)
    return np.sort(rng.choice(ks, min(20000, len(ks)), replace=False)), int(len(ks))


def load_views(cond, sel):
    """Views of the spikes with keys `sel` in recording `cond` (order of sel)."""
    from spike_dataset import SpikeCache, EvalSpikeDataset
    from spike_views import collate
    cache = SpikeCache(folder(cond))
    sc = cache.sessions[cache.session_ids[0]]
    ds = EvalSpikeDataset(cache, origin="com")
    k = keys(sc)
    pos_of = {int(v): j for j, v in enumerate(k)}
    ii = np.array([pos_of[int(v)] for v in sel])              # cache index of each selected spike
    flat = {int(i): j for j, i in enumerate(np.asarray(ds.index)[:, 1])}
    items = [ds[flat[int(i)]] for i in ii]
    wf, xy, mask = collate([it["view"] for it in items], ds.C_global)
    return sc, ii, wf, xy, mask


def registration(sc, ii):
    from exp_loc_features import estimate_drift
    com = np.asarray(sc.loc_com).copy()
    gid, gt = np.asarray(sc.global_id), np.asarray(sc.gt_loc)
    est = estimate_drift(com[:, 1], np.asarray(sc.amp), np.asarray(sc.frame))
    # true displacement: GT position at spike time minus the unit's median GT position
    true = np.zeros(len(gid))
    for u in np.unique(gid):
        m = gid == u
        true[m] = gt[m, 1] - np.median(gt[m, 1])
    # the estimate is defined up to a constant: compare after removing the median offset
    err = (est - true) - np.median(est - true)
    L_est, L_or = com.copy(), com.copy()
    L_est[:, 1] -= est
    L_or[:, 1] -= true
    return L_est[ii], L_or[ii], float(np.median(np.abs(err))), float(np.percentile(np.abs(err), 90))


def models(family):
    from exp_fair_eval import seeds_of
    ms = MAIN + DROP[family] + (NOCOORD if family == "drift" else [])
    return [(m, s) for m in ms for s in seeds_of(m)[:3]]


def score(E, y, L_est, L_or, tr):
    from sklearn.cluster import HDBSCAN
    from sklearn.mixture import GaussianMixture
    from evaluate import unit_accuracy
    from exp_fair_eval import evaluate_features, knn_scale, DEFAULT
    from exp_linear_probe import probe
    s = evaluate_features(E, y)["summary"]
    r = dict(hdb_default=s["units_ge80_default"], hdb_best=s["units_ge80_best"], ari=s["ari_all_default"])
    for name, L in (("loc5", L_est), ("loc5_oracle", L_or)):
        X = np.concatenate([E / knn_scale(E), (L - L.mean(0)) / 5.0], 1)
        r[name] = int((unit_accuracy(y, HDBSCAN(min_cluster_size=DEFAULT[0]).fit_predict(X)) >= 0.8).sum())
    K = len(np.unique(y))
    g = GaussianMixture(K, covariance_type="full", random_state=0, reg_covar=1e-4, max_iter=200).fit(E)
    r["gmm_k"] = int((unit_accuracy(y, g.predict(E)) >= 0.8).sum())
    r["probe"] = probe(E, y, tr)
    return r


def evaluate(cond):
    from evaluate import embed, pca_features
    from exp_fair_eval import std_pca, run_dir
    from train import load_encoder
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for fam in families(cond):
        sel, n_common = common_keys(fam)
        sc, ii, wf, xy, mask = load_views(cond, sel)
        y = np.asarray(sc.global_id)[ii]
        keep_u = [u for u, n in zip(*np.unique(y, return_counts=True)) if n >= 20]
        keep = np.isin(y, keep_u)
        y, ii, wf, xy, mask = y[keep], ii[keep], wf[keep], xy[keep], mask[keep]
        frame = np.asarray(sc.frame)[ii]
        tr = frame < np.quantile(frame, 0.8)
        L_est, L_or, err_med, err_90 = registration(sc, ii)
        meta = dict(family=fam, cond=cond, level=LEVEL[fam][cond], n_common=n_common, n_eval=int(len(y)),
                    n_units=int(len(keep_u)), n_detected_units=int(len(np.unique(np.asarray(sc.global_id)))),
                    reg_err_med=err_med, reg_err_p90=err_90)
        save(f"{fam}|{cond}|meta", meta)
        print(meta, flush=True)
        for m, s in [("pca", None)] + models(fam):
            key = f"{fam}|{cond}|{m}" + ("" if s is None else f"_s{s}")
            if key in res:
                continue
            t0 = time.time()
            if m == "pca":
                E = std_pca(pca_features(sc, ii, tr))
            else:
                enc, _ = load_encoder(str(run_dir(m, s) / "encoder.pt"), "cuda")
                E = std_pca(embed(enc, wf, xy, mask, "cuda"))
            r = dict(family=fam, cond=cond, level=LEVEL[fam][cond], model=m, seed=s, **score(E, y, L_est, L_or, tr))
            r["eval_s"] = time.time() - t0
            save(key, r)
            print(key, {k: r[k] for k in ("hdb_default", "loc5", "loc5_oracle", "gmm_k", "probe")},
                  f"{r['eval_s']:.0f}s", flush=True)


# ---------------------------------------------------------------- R1: real-time latency
def latency():
    """Streaming online assignment after a 30-s calibration (E1 setting: pre-trained + 366 steps, t = 30 s).
    Spikes of 480-600 s arrive in time order, cut into chunks of `win` ms; per chunk we time
    (a) view construction from the cached snippet, (b) encoding, (c) std/PCA + nearest centre.
    Also times the calibration-side steps: embedding the 30-s window and HDBSCAN on it."""
    import torch
    from sklearn.cluster import HDBSCAN
    from evaluate import embed, unit_accuracy
    from spike_dataset import SpikeCache, EvalSpikeDataset
    from spike_views import collate
    from exp_calibration import Std, q_of
    from exp_fair_eval import DEFAULT
    from train import load_encoder
    cache = SpikeCache(SA / "drifting_full")
    sc = cache.sessions[cache.session_ids[0]]
    ckpt = SA / "runs_calib" / "cal_t30_pre_k366_s0" / "encoder.pt"
    r = {}
    for dev, threads in (("cuda", None), ("cpu", 4), ("cpu", 16)):
        if threads:
            torch.set_num_threads(threads)
        enc, _ = load_encoder(str(ckpt), dev)
        name = dev if threads is None else f"cpu{threads}"
        # calibration side
        ds_c = EvalSpikeDataset(cache, time_range=(0.0, q_of(sc, 30)), origin="com")
        t0 = time.perf_counter()
        items = [ds_c[k] for k in range(len(ds_c))]
        wfc, xyc, mc = collate([it["view"] for it in items], ds_c.C_global)
        t_views = time.perf_counter() - t0
        t0 = time.perf_counter(); Ec = embed(enc, wfc, xyc, mc, dev); t_emb = time.perf_counter() - t0
        f = Std(Ec); Xc = f(Ec)
        t0 = time.perf_counter(); lab = HDBSCAN(min_cluster_size=DEFAULT[0]).fit_predict(Xc)
        t_hdb = time.perf_counter() - t0
        cl = np.unique(lab[lab >= 0])
        cen = np.stack([Xc[lab == k].mean(0) for k in cl])
        r[f"{name}_calibration"] = dict(n_spikes=len(ds_c), views_s=t_views, embed_s=t_emb, hdbscan_s=t_hdb,
                                        n_clusters=int(len(cl)))
        # streaming side
        ds = EvalSpikeDataset(cache, time_range=(q_of(sc, 480), 1.0), origin="com")
        fr = np.asarray(sc.frame)[np.asarray(ds.index)[:, 1]]
        dur_s = (fr.max() - fr.min()) / FS
        for win in (1, 10, 100):
            ch = ((fr - fr.min()) / FS * 1000 // win).astype(int)
            starts = np.r_[0, np.flatnonzero(np.diff(ch)) + 1, len(ch)]
            lat, pred, ys, n_chunks = [], [], [], 0
            # one warm-up chunk
            it0 = [ds[k] for k in range(starts[0], starts[1])]
            w0, x0, m0 = collate([it["view"] for it in it0], ds.C_global); embed(enc, w0, x0, m0, dev)
            budget = 120.0 if dev == "cuda" else 30.0            # wall-clock seconds of stream to time
            for a, b in zip(starts[:-1], starts[1:]):
                if (fr[a] - fr.min()) / FS > budget:
                    break
                t0 = time.perf_counter()
                its = [ds[k] for k in range(a, b)]
                w, x, m = collate([it["view"] for it in its], ds.C_global)
                t1 = time.perf_counter()
                E = embed(enc, w, x, m, dev, batch=4096)
                if dev == "cuda":
                    torch.cuda.synchronize()
                t2 = time.perf_counter()
                X = f(E)
                j = np.linalg.norm(X[:, None] - cen[None], axis=2).argmin(1)
                t3 = time.perf_counter()
                lat.append((t1 - t0, t2 - t1, t3 - t2, b - a))
                pred.append(j); ys.append([it["global_id"] for it in its]); n_chunks += 1
            L = np.array(lat)
            tot = L[:, :3].sum(1) * 1000
            streamed = (fr[starts[n_chunks]] - fr.min()) / FS if n_chunks < len(starts) - 1 else dur_s
            yy, pp = np.concatenate(ys), np.concatenate(pred)
            r[f"{name}_win{win}ms"] = dict(
                n_chunks=n_chunks, spikes_per_chunk_mean=float(L[:, 3].mean()), stream_s=float(streamed),
                spike_rate_hz=float(L[:, 3].sum() / streamed),
                latency_ms_median=float(np.median(tot)), latency_ms_p99=float(np.percentile(tot, 99)),
                views_ms_median=float(np.median(L[:, 0]) * 1000), embed_ms_median=float(np.median(L[:, 1]) * 1000),
                assign_ms_median=float(np.median(L[:, 2]) * 1000),
                compute_fraction=float(tot.sum() / 1000 / streamed),     # < 1: keeps up with the stream
                max_rate_hz=float(L[:, 3].sum() / (tot.sum() / 1000)),   # spikes/s the pipeline could absorb
                units_online=int((unit_accuracy(yy, pp) >= 0.8).sum()))
            print(name, win, r[f"{name}_win{win}ms"], flush=True)
    r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    save("latency", r)


def summary():
    res = json.loads(OUT.read_text())
    for fam, conds in FAMILY.items():
        print(f"== {fam}")
        for c in conds:
            mt = res.get(f"{fam}|{c}|meta")
            if mt:
                print(f"  {c}: units {mt['n_units']}, detected units {mt['n_detected_units']}, "
                      f"reg err {mt['reg_err_med']:.1f}/{mt['reg_err_p90']:.1f} um")
        ms = sorted({r["model"] for k, r in res.items() if k.startswith(fam + "|") and "model" in r},
                    key=lambda m: (m != "pca", m))
        for metric in ("hdb_default", "loc5", "loc5_oracle", "gmm_k", "probe"):
            print(f"  -- {metric}: " + "  ".join(f"{c}" for c in conds))
            for m in ms:
                row = []
                for c in conds:
                    v = [r[metric] for k, r in res.items() if k.startswith(f"{fam}|{c}|") and r.get("model") == m]
                    row.append(f"{np.mean(v):6.1f}" if v and metric != "probe" else
                               (f"{np.mean(v):6.3f}" if v else "     -"))
                print(f"    {m:22s}" + " ".join(row))
    if "latency" in res:
        for k, v in res["latency"].items():
            print(k, v)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build(sys.argv[2])
    elif cmd == "eval":
        evaluate(sys.argv[2])
    elif cmd == "latency":
        latency()
    else:
        summary()
