"""
E3 of docs/notes/2026-11-27_plan.md: chronic sorting protocols on the E2 simulation (stageA/chronic/<series>).
Which model sorts session k (k = 1..7; days 1, 2, 3, 5, 7, 10, 14), from which data, updated when.

Models (P = cross-subject pretraining "pre" = B2_vicreg_n16_d128_t32520_s<seed>, or "scr" = from scratch)
  D0      day-0 model: P + 3660 steps on the whole day-0 session (shared by all series)
  S0      pre, no training                                              P1 H0 C0
  S1      P + 366 steps on [0, 30 s) of day k                           P  H0 C1
  S2      D0 frozen                                                     P  H(day 0) C0
  S3      nightly: N_k = N_{k-1} + 1220 steps on the whole session k (N_0 = D0); day k is sorted with N_{k-1}
                                                                        P  H1 C0
  S3r     as S3 (pre only), each nightly update also sees 6 pretraining recordings (about as many spikes as
          the session: replay against forgetting / bias to old units)
  S4      N_{k-1} + 366 steps on [0, 30 s) of day k                     P  H1 C1
  S5      pre + 3660 steps on the whole session k (offline, transductive upper bound), k in {1, 4, 7}
Evaluation on day k, window [30, 600) s (20 000 spikes; never used by C):
  offline  HDBSCAN default / best of 18 (units >= 0.8), ARI, + location 5 um, kNN (80/20 in time)
  online   two references: "c30" = HDBSCAN clusters of [0, 30 s) of day k; "prev" = HDBSCAN clusters of 20 000
           spikes of session k-1 (what a nightly update has; gives cross-day identities).
           static: nearest reference centroid, no rejection (as E1).
           track:  time-ordered 5-s chunks; nearest centroid if within 1.5 x the cluster's 95th-percentile radius,
                   centroid and radius follow the assigned spikes (EMA, eta 0.01 per spike); rejected spikes are
                   clustered at the end (HDBSCAN) as new units.
           id ("prev" only): a unit counts if it is found (>= 0.8) by a reference cluster whose majority unit on
                   session k-1 is the same neuron (identity carried across days).
  per-unit accuracies are stored, so old / new units can be split afterwards (schedule.json, identity_table).
VICReg-LV, weak views, d = 128, lr 5e-4, batch 256, seeds 0-2.

  CUDA_VISIBLE_DEVICES=6 env -u LD_LIBRARY_PATH .venv/bin/python scripts/chronic/exp_chronic.py d0 <pre|scr> <seed>
  ... exp_chronic.py chain <series> <pre|scr|rep> <seed>     S3 (or S3r: rep) chain + S4 (pre / scr) + S2 eval
  ... exp_chronic.py s1 <series> <pre|scr> <seed> <k>
  ... exp_chronic.py s5 <series> <seed> <k>
  ... exp_chronic.py s0 <series> <seed>
  .venv/bin/python scripts/chronic/exp_chronic.py summary
Output stageA/runs_chronic/<run>/, stageA/analysis/chronic.json
"""
from __future__ import annotations

import fcntl
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts"):
    sys.path.insert(0, str(p))
DATA = ROOT / "stageA" / "chronic"
VIEWS = ROOT / "stageA" / "chronic_views"
RUNS = ROOT / "stageA" / "runs_chronic"
OUT = ROOT / "stageA" / "analysis" / "chronic.json"
PRE = ROOT / "stageA" / "runs_scaling" / "B2_vicreg_n16_d128_t32520_s{seed}" / "encoder.pt"
SIM16 = ROOT / "stageA" / "sim_train16"
WEAK = dict(R_local=70.0, C_local=16, strong=dict(drift=15.0, origin_noise=4.0))
FS, T_CAL, N_SESS = 30000.0, 30.0, 8
K_D0, K_NIGHT, K_CAL, K_S5 = 3660, 1220, 366, 3660
S5_DAYS = (1, 4, 7)


# ---------------------------------------------------------------- data
def view(name, parts):
    """A cache folder of symlinked sessions: parts = [(source session folder, day)]. Lets train() / SpikeCache
    see one chronic session (or a session + replay recordings) as an ordinary cache."""
    f = VIEWS / name
    if (f / "index.json").exists():
        return f
    f.mkdir(parents=True, exist_ok=True)
    infos = []
    for i, (src, day) in enumerate(parts):
        dst = f / f"session_{i:02d}"
        try:
            os.symlink(os.path.realpath(src), dst)
        except FileExistsError:                                  # another process made it
            pass
        inf = json.loads((Path(src) / "info.json").read_text())
        inf.update(session=i, day=float(day))
        infos.append(inf)
    np.save(f / "identity_table.npy", np.zeros((len(parts), 1), np.int8))   # unused by VICReg
    tmp = f / "index.json.tmp"
    tmp.write_text(json.dumps(dict(sessions=infos), default=float))
    os.replace(tmp, f / "index.json")
    return f


def sess(series, k):
    return DATA / series / f"session_{k:02d}"


def one(series, k):
    return view(f"{series}_k{k}", [(sess(series, k), k)])


def mix(series, k):
    return view(f"{series}_k{k}_rep", [(sess(series, k), k)] + [(SIM16 / f"session_{i:02d}", 0) for i in range(6)])


def q_of(folder, t):
    f = np.load(Path(folder) / "session_00" / "frame.npy", mmap_mode="r")
    return float(np.mean(np.asarray(f) < t * FS))


def wait_for(path, timeout=6 * 3600):
    t0 = time.time()
    while not Path(path).exists():
        if time.time() - t0 > timeout:
            raise TimeoutError(path)
        time.sleep(30)


# ---------------------------------------------------------------- training
def fit(folder, out, steps, seed, init=None, t_hi=None):
    """VICReg-LV on the cache `folder` (all of it, or [0, t_hi) s of its session 0)."""
    from spike_dataset import SpikeCache, SSLSpikeDataset
    from train import train
    out = Path(out)
    if (out / "fit.json").exists():                          # encoder.pt alone may be an interrupted run
        return out / "encoder.pt", 0.0
    tr = None if t_hi is None else (0.0, q_of(folder, t_hi))
    ntr = len(SSLSpikeDataset(SpikeCache(folder), time_range=tr, origin="com", n_local=0, seed=seed))
    t0 = time.time()
    kw = dict(init=str(init), init_proj=True) if init is not None else {}
    train(folder, out, method="vicreg", origin="com", max_steps=steps, batch_size=256, lr=5e-4, seed=seed,
          time_range=tr, view_kwargs=WEAK, warmup_epochs=min(2.0, 0.25 * steps / max(1, ntr // 256)),
          keep_every=0, **kw)
    (out / "fit.json").write_text(json.dumps(dict(n_train=ntr, train_s=time.time() - t0, steps=steps)))
    return out / "encoder.pt", time.time() - t0


def d0_path(P, seed):
    return RUNS / f"D0_{P}_s{seed}" / "encoder.pt"


def d0(P, seed):
    fit(one("h02", 0), d0_path(P, seed).parent, K_D0, seed, init=PRE.as_posix().format(seed=seed) if P == "pre" else None)


# ---------------------------------------------------------------- evaluation
class Std:
    """std -> PCA-10 -> std, fitted on one set and applied to another."""
    def __init__(self, Z, n=10):
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
        self.s1 = StandardScaler().fit(Z)
        self.pca = PCA(n, random_state=0).fit(self.s1.transform(Z))
        self.s2 = StandardScaler().fit(self.pca.transform(self.s1.transform(Z)))

    def __call__(self, Z):
        return self.s2.transform(self.pca.transform(self.s1.transform(Z)))


def views(folder, lo, hi, max_n=20000, seed=0):
    from evaluate import collect_views
    from spike_dataset import EvalSpikeDataset, SpikeCache
    return collect_views(EvalSpikeDataset(SpikeCache(folder), time_range=(lo, hi), origin="com"), max_n=max_n,
                         seed=seed)


def hung(y, pred):
    """Hungarian unit accuracy (as evaluate.unit_accuracy) + the cluster matched to each unit (-1: none)."""
    from scipy.optimize import linear_sum_assignment
    g = np.unique(y)
    cl = np.unique(pred[pred >= 0])
    acc, match = np.zeros(len(g)), np.full(len(g), -1)
    if len(cl) == 0:
        return g, acc, match
    gi, ci = np.searchsorted(g, y), np.searchsorted(cl, pred)
    m = pred >= 0
    C = np.zeros((len(g), len(cl)))
    np.add.at(C, (gi[m], ci[m]), 1)
    ng, nc = np.bincount(gi, minlength=len(g)), np.bincount(ci[m], minlength=len(cl))
    r, c = linear_sum_assignment(-C)
    acc[r] = C[r, c] / (ng[r] + nc[c] - C[r, c])
    match[r] = cl[c]
    return g, acc, match


def per_unit(g, acc):
    return {str(int(u)): round(float(a), 4) for u, a in zip(g, acc)}


def online(Er, yr, Ee, ye, te):
    """Reference clusters (HDBSCAN default on Er) -> static and tracking assignment of the evaluation spikes."""
    from sklearn.cluster import HDBSCAN
    from exp_fair_eval import DEFAULT
    f = Std(Er)
    Xr, Xe = f(Er), f(Ee)
    lab = HDBSCAN(min_cluster_size=DEFAULT[0]).fit_predict(Xr)
    cl = np.unique(lab[lab >= 0])
    r = dict(n_ref_clusters=int(len(cl)))
    if len(cl) == 0:
        return dict(r, static_units=0, track_units=0, track_coverage=0.0, track_new_clusters=0, id_units=0,
                    static_unit_acc={}, track_unit_acc={}, id_ok=[])
    cen = np.stack([Xr[lab == k].mean(0) for k in cl])
    rad = np.array([np.percentile(np.linalg.norm(Xr[lab == k] - cen[j], axis=1), 95) for j, k in enumerate(cl)])
    maj = np.array([np.bincount(np.searchsorted(np.unique(yr), yr[lab == k])).argmax() for k in cl])
    maj = np.unique(yr)[maj]                                   # majority neuron of each reference cluster
    # static
    st = np.linalg.norm(Xe[:, None] - cen[None], axis=2).argmin(1)
    g, acc_s, _ = hung(ye, st)
    # tracking, time-ordered 5-s chunks
    order = np.argsort(te)
    pred = np.full(len(ye), -1)
    c, rr, eta = cen.copy(), rad.copy(), 0.01
    edges = np.arange(te.min(), te.max() + 5 * FS, 5 * FS)
    for a, b in zip(edges[:-1], edges[1:]):
        idx = order[(te[order] >= a) & (te[order] < b)]
        if len(idx) == 0:
            continue
        d = np.linalg.norm(Xe[idx, None] - c[None], axis=2)
        j = d.argmin(1)
        dj = d[np.arange(len(j)), j]
        ok = dj <= 1.5 * rr[j]
        pred[idx[ok]] = j[ok]
        for jj in np.unique(j[ok]):
            sel = ok & (j == jj)
            w = 1 - (1 - eta) ** sel.sum()
            c[jj] += w * (Xe[idx[sel]].mean(0) - c[jj])
            rr[jj] += w * (np.percentile(dj[sel], 95) - rr[jj])
    cov = float((pred >= 0).mean())
    rej = pred < 0
    n_new = 0
    if rej.sum() >= 40:
        nl = HDBSCAN(min_cluster_size=DEFAULT[0]).fit_predict(Xe[rej])
        n_new = int(len(np.unique(nl[nl >= 0])))
        pred[np.where(rej)[0]] = np.where(nl >= 0, nl + len(cl), -1)
    g, acc_t, match = hung(ye, pred)
    id_ok = [int(u) for u, a, m in zip(g, acc_t, match) if a >= 0.8 and 0 <= m < len(cl) and maj[m] == u]
    return dict(r, static_units=int((acc_s >= 0.8).sum()), track_units=int((acc_t >= 0.8).sum()),
                track_coverage=cov, track_new_clusters=n_new, id_units=len(id_ok),
                static_unit_acc=per_unit(g, acc_s), track_unit_acc=per_unit(g, acc_t), id_ok=id_ok)


def evaluate(ckpt, series, k):
    from sklearn.cluster import HDBSCAN
    from sklearn.neighbors import KNeighborsClassifier
    from evaluate import embed
    from exp_fair_eval import std_pca, evaluate_features, knn_scale, DEFAULT
    from exp_loc_features import estimate_drift
    from spike_dataset import SessionCache
    from train import load_encoder
    enc, _ = load_encoder(str(ckpt), "cuda")
    fk = one(series, k)
    q30 = q_of(fk, T_CAL)
    wf, xy, mask, lab = views(fk, q30, 1.0)
    ye, te = np.asarray(lab["global_id"]), np.asarray(lab["frame"])
    Ee = embed(enc, wf, xy, mask, "cuda")
    E = std_pca(Ee)
    ev = evaluate_features(E, ye)
    s = ev["summary"]
    sc = SessionCache(fk / "session_00")
    com = np.asarray(sc.loc_com).copy()
    com[:, 1] -= estimate_drift(com[:, 1], np.asarray(sc.amp), np.asarray(sc.frame))
    L = com[lab["index"]]
    Xl = np.concatenate([E / knn_scale(E), (L - L.mean(0)) / 5.0], 1)
    g, acc_l, _ = hung(ye, HDBSCAN(min_cluster_size=DEFAULT[0]).fit_predict(Xl))
    ref = te < np.quantile(te, 0.8)
    knn = KNeighborsClassifier(10).fit(E[ref], ye[ref]).score(E[~ref], ye[~ref])
    r = dict(hdb_default=s["units_ge80_default"], hdb_best=s["units_ge80_best"], loc5=int((acc_l >= 0.8).sum()),
             knn=float(knn), ari=s["ari_all_default"], n_eval_units=int(len(np.unique(ye))),
             unit_acc_default=ev["unit_acc_default"], unit_acc_loc5=per_unit(g, acc_l))
    wfc, xyc, mc, lc = views(fk, 0.0, q30, max_n=None)
    r["c30"] = online(embed(enc, wfc, xyc, mc, "cuda"), np.asarray(lc["global_id"]), Ee, ye, te)
    wfp, xyp, mp, lp = views(one(series, k - 1), 0.0, 1.0)
    r["prev"] = online(embed(enc, wfp, xyp, mp, "cuda"), np.asarray(lp["global_id"]), Ee, ye, te)
    return r


def save(key, r):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT.with_suffix(".lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        res = json.loads(OUT.read_text()) if OUT.exists() else {}
        res[key] = r
        tmp = OUT.with_suffix(".tmp")
        tmp.write_text(json.dumps(res))
        os.replace(tmp, OUT)
    print(key, {a: b for a, b in r.items() if not isinstance(b, dict)},
          {o: {a: b for a, b in r[o].items() if not isinstance(b, (dict, list))} for o in ("c30", "prev") if o in r},
          flush=True)


def done(key):
    if not OUT.exists():
        return False
    with open(OUT.with_suffix(".lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_SH)
        return key in json.loads(OUT.read_text())


def ev(key, ckpt, series, k, **meta):
    if done(key):
        return
    t0 = time.time()
    r = evaluate(ckpt, series, k)
    save(key, dict(series=series, k=k, eval_s=time.time() - t0, **meta, **r))


# ---------------------------------------------------------------- strategies
def chain(series, P, seed):
    """S3 (P = pre / scr) or S3r (P = rep, starts from D0 pre); also S4 and, for pre / scr, S2."""
    base = "pre" if P == "rep" else P
    wait_for(d0_path(base, seed))
    prev = d0_path(base, seed)
    S3 = "S3r" if P == "rep" else "S3"
    for k in range(1, N_SESS):
        ev(f"{series}|{S3}|{base}|s{seed}|k{k}", prev, series, k, strategy=S3, P=base, seed=seed)
        if P != "rep":
            ev(f"{series}|S2|{P}|s{seed}|k{k}", d0_path(P, seed), series, k, strategy="S2", P=P, seed=seed)
            c4, ts = fit(one(series, k), RUNS / series / f"S4_{P}_s{seed}_k{k}", K_CAL, seed, init=prev, t_hi=T_CAL)
            ev(f"{series}|S4|{P}|s{seed}|k{k}", c4, series, k, strategy="S4", P=P, seed=seed, train_s=ts)
        if k < N_SESS - 1:                                     # nightly update after day k
            src = mix(series, k) if P == "rep" else one(series, k)
            prev, _ = fit(src, RUNS / series / f"{S3}_{base}_s{seed}_n{k}", K_NIGHT, seed, init=prev)


def s1(series, P, seed, k):
    init = PRE.as_posix().format(seed=seed) if P == "pre" else None
    c, ts = fit(one(series, k), RUNS / series / f"S1_{P}_s{seed}_k{k}", K_CAL, seed, init=init, t_hi=T_CAL)
    ev(f"{series}|S1|{P}|s{seed}|k{k}", c, series, k, strategy="S1", P=P, seed=seed, train_s=ts)


def s5(series, seed, k):
    c, ts = fit(one(series, k), RUNS / series / f"S5_pre_s{seed}_k{k}", K_S5, seed,
                init=PRE.as_posix().format(seed=seed))
    ev(f"{series}|S5|pre|s{seed}|k{k}", c, series, k, strategy="S5", P="pre", seed=seed, train_s=ts)


def s0(series, seed):
    for k in range(1, N_SESS):
        ev(f"{series}|S0|pre|s{seed}|k{k}", PRE.as_posix().format(seed=seed), series, k, strategy="S0", P="pre",
           seed=seed)


# ---------------------------------------------------------------- summary
def summary(series_list=None):
    res = json.loads(OUT.read_text())
    sch = json.loads((DATA / "schedule.json").read_text())
    rows = {}
    for key, r in res.items():
        rows.setdefault((r["series"], r["strategy"], r["P"], r["k"]), []).append(r)
    for se in series_list or sorted({k[0] for k in rows}):
        day0 = set(sch[se][0]["alive"])
        print(f"== {se}")
        for st, P in [("S0", "pre"), ("S1", "pre"), ("S1", "scr"), ("S2", "pre"), ("S2", "scr"), ("S3", "pre"),
                      ("S3", "scr"), ("S3r", "pre"), ("S4", "pre"), ("S4", "scr"), ("S5", "pre")]:
            line = []
            for k in range(1, N_SESS):
                rs = rows.get((se, st, P, k))
                if not rs:
                    line.append("      .      "); continue
                new = set(sch[se][k]["alive"]) - set(sch[se][k - 1]["alive"])
                hd = np.mean([x["hdb_default"] for x in rs])
                tr = np.mean([x["prev"]["track_units"] for x in rs])
                idu = np.mean([x["prev"]["id_units"] for x in rs])
                line.append(f"{hd:4.1f}/{tr:4.1f}/{idu:4.1f}")
            print(f"  {st:3s} {P:3s} n={len(rows.get((se, st, P, 1), []))} " + " ".join(line))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "d0":
        d0(a[1], int(a[2]))
    elif a[0] == "chain":
        chain(a[1], a[2], int(a[3]))
    elif a[0] == "s1":
        s1(a[1], a[2], int(a[3]), int(a[4]))
    elif a[0] == "s5":
        s5(a[1], int(a[2]), int(a[3]))
    elif a[0] == "s0":
        s0(a[1], int(a[2]))
    elif a[0] == "summary":
        summary(a[1:] or None)
