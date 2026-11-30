"""
Audit: does the simulated training data (stageA/sim_train, 8 recordings) contain the hard cases of the
IBL benchmark (stageA/ibl session_02)? Same statistics on both, from cached spikes, CPU only.

Per unit
  snr        peak-channel ptp of the unit template (noise-std units)
  amp_cv     coefficient of variation of the per-spike amplitude
  resid      median over spikes of 1 - cos(spike, unit template) on the spike's channels
             (residual shape variability incl. noise; compare between datasets at similar SNR)
  n_nb30     number of other units with centre (mean loc_com) within 30 um, same recording
Per pair of units within 30 um (same recording; IBL: the benchmark pools DY009 and DY016 on shared
probe coordinates and the unit -> recording map is not available, so the pairs are those the
benchmark itself contains)
  shape_cos  peak-channel shape similarity (exp_fair_eval.shape_cos, lag +-2)
  st_cos     cosine of the full multichannel templates (best lag +-2)
  amp_ratio  larger / smaller template ptp
  hard       st_cos >= 0.9 and amp_ratio <= 1.5

  env -u LD_LIBRARY_PATH .venv/bin/python scripts/ibl/sim_audit.py
Output: stageA/analysis/sim_audit.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts"):
    sys.path.insert(0, str(p))
from exp_fair_eval import unit_templates, shape_cos  # noqa: E402
from spike_dataset import SpikeCache, SessionCache  # noqa: E402

OUT = ROOT / "stageA" / "analysis" / "sim_audit.json"


def st_cos(a, b, max_lag=2):
    best = -1.0
    for s in range(-max_lag, max_lag + 1):
        x, y = np.roll(a, s, 0).ravel(), b.ravel()
        best = max(best, float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12)))
    return best


def audit_session(sc):
    gid = np.asarray(sc.global_id)
    units = np.unique(gid)
    tmpl = unit_templates(sc, units, n_per=200)
    J, T = sc.info["jitter"], sc.info["T"]
    L = np.asarray(sc.loc_com, np.float64)
    amp = np.asarray(sc.amp, np.float64)
    ch_all, nch_all = np.asarray(sc.chan_idx), np.asarray(sc.n_ch)
    rng = np.random.default_rng(0)
    per_unit, centres = [], []
    for u in units:
        idx = np.where(gid == u)[0]
        centres.append(L[idx].mean(0))
        sub = np.sort(rng.choice(idx, min(100, len(idx)), replace=False))
        W = np.asarray(sc.wf[sub], np.float32)[:, J:J + T]
        res = []
        for k, i in enumerate(sub):
            ch = ch_all[i, :nch_all[i]]
            x, t = W[k, :, :nch_all[i]].ravel(), tmpl[u][:, ch].ravel()
            res.append(1 - x @ t / (np.linalg.norm(x) * np.linalg.norm(t) + 1e-12))
        per_unit.append(dict(snr=float(np.ptp(tmpl[u], 0).max()), amp_cv=float(amp[idx].std() / amp[idx].mean()),
                             resid=float(np.median(res))))
    C = np.array(centres)
    D = np.linalg.norm(C[:, None] - C[None], axis=-1)
    for k in range(len(units)):
        per_unit[k]["n_nb30"] = int(((D[k] < 30) & (np.arange(len(units)) != k)).sum())
    pairs = []
    for i in range(len(units)):
        for j in range(i + 1, len(units)):
            if D[i, j] < 30:
                a, b = tmpl[units[i]], tmpl[units[j]]
                pa, pb = np.ptp(a, 0).max(), np.ptp(b, 0).max()
                pairs.append(dict(dist=float(D[i, j]), shape_cos=shape_cos(a, b), st_cos=st_cos(a, b),
                                  amp_ratio=float(max(pa, pb) / min(pa, pb))))
    span = float(np.ptp(sc.channel_locations[:, 1]))
    return per_unit, pairs, span


def summarise(per_unit, pairs, n_units, span_mm):
    q = lambda v: [round(float(x), 3) for x in np.percentile(v, [10, 50, 90])]
    hard = [p for p in pairs if p["st_cos"] >= 0.9 and p["amp_ratio"] <= 1.5]
    return dict(
        n_units=n_units, units_per_mm=round(n_units / span_mm, 1),
        snr_p10_50_90=q([u["snr"] for u in per_unit]),
        amp_cv_p10_50_90=q([u["amp_cv"] for u in per_unit]),
        resid_p10_50_90=q([u["resid"] for u in per_unit]),
        n_nb30_mean=round(float(np.mean([u["n_nb30"] for u in per_unit])), 2),
        pairs_lt30_per_unit=round(len(pairs) / n_units, 2),
        st_cos_p10_50_90=q([p["st_cos"] for p in pairs]) if pairs else None,
        shape_cos_p10_50_90=q([p["shape_cos"] for p in pairs]) if pairs else None,
        hard_pairs_per_unit=round(len(hard) / n_units, 3),
        frac_pairs_hard=round(len(hard) / max(len(pairs), 1), 3),
    )


DATASETS = {"ibl_test": ("ibl", [2]), "sim_train": ("sim_train", None),
            "sim_test_drifting": ("drifting", None), "sim_train_v2": ("sim_train_v2", None)}


def main():
    """args: dataset names (default: all whose cache exists); sessions=<k,..> limits a sim set"""
    names = [a for a in sys.argv[1:] if "=" not in a] or [n for n, (f, _) in DATASETS.items()
                                                          if (ROOT / "stageA" / f / "index.json").exists()]
    opts = dict(a.split("=") for a in sys.argv[1:] if "=" in a)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for name in names:
        f, sess = DATASETS[name]
        folder = ROOT / "stageA" / f
        if sess is None and "sessions" in opts:
            sess = [int(k) for k in opts["sessions"].split(",")]
        if sess is None and not (folder / "index.json").exists():
            sess = sorted(int(p.name.split("_")[1]) for p in folder.glob("session_*") if (p / "info.json").exists())
        cache = SpikeCache(folder, sessions=sess) if (folder / "index.json").exists() else None
        sessions = cache.sessions if cache else {k: SessionCache(folder / f"session_{k:02d}") for k in sess}
        PU, PP, span, n = [], [], 0.0, 0
        for s, sc in sessions.items():
            pu, pp, sp = audit_session(sc)
            PU += pu; PP += pp; span += sp; n += len(pu)
        # IBL: two recordings overlaid on one probe span -> density per mm of the pooled benchmark
        res[name] = summarise(PU, PP, n, span / 1000.0)
        res[name]["per_unit"], res[name]["pairs"] = PU, PP
        print(name, json.dumps({k: v for k, v in res[name].items() if k not in ("per_unit", "pairs")}), flush=True)
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
