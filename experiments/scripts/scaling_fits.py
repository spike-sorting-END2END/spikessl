"""
Scaling fits (supplementary analysis of the scaling experiments): continuous error metrics against each scaling
variable, from stageA/analysis/data_scaling.json.

Errors (all in [0, 1], lower is better): knn = 1 - 10-NN accuracy on the unseen / held-out-time spikes,
units = 1 - HDBSCAN default units >= 0.8 / 100, ari = 1 - ARI (all spikes, HDBSCAN default).
Variables:
  B2  n recordings (1..16)        per width d, VICReg-LV, 10840 steps                 unseen units
  B3  n units (24..1517)          fixed total spikes 11 000 (U + U2 1517) / 40 000 (U2) unseen units
  B1  width d (64..512)           transductive, 90 epochs, all spikes / 1/16
  B1  training steps (10/30/90 ep) transductive, d = 128, all spikes
  B2  training steps (3613..32520) n = 16, d = 128 (3613 = exact-step rerun B2x)
Two fits per curve, on the seed means: (i) a pure power law err = a N^-alpha (log-log least squares), with the
exponent's spread over a seed bootstrap (each point resampled from its 3 seeds, 1000 draws); (ii) err = a N^-alpha + c
(scipy curve_fit), reported only when it converges with c >= 0. With 3-6 points the text should say
"consistent with a power law" at most.

  .venv/bin/python scripts/scaling_fits.py      -> stageA/analysis/scaling_fits.json and a printed table
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

ROOT = Path(__file__).resolve().parents[1]
RES = json.loads((ROOT / "stageA" / "analysis" / "data_scaling.json").read_text())
OUT = ROOT / "stageA" / "analysis" / "scaling_fits.json"
ERR = dict(knn=lambda r: 1 - r["knn"], units=lambda r: 1 - r["hdb_default"] / 100,
           ari=lambda r: 1 - r["ari"] if "ari" in r else np.nan)


def pick(**cond):
    return [r for r in RES.values() if all(r.get(k) == v for k, v in cond.items())]


def curves():
    c = {}
    for d in (64, 128, 256, 512):
        c[f"B2 recordings, d={d}"] = {n: pick(axis="B2", method="vicreg", d=d, steps=10840, n_rec=n)
                                       for n in (1, 2, 4, 8, 16)}
    u = {n: pick(axis="U", n_units=n) for n in (24, 48, 95, 190, 380, 757)}
    u[1517] = pick(axis="U2", total=11000, n_units=1517)
    c["B3 units, 11k spikes"] = u
    c["B3 units, 40k spikes"] = {n: pick(axis="U2", total=40000, n_units=n) for n in (95, 190, 384, 757, 1517)}
    for f in (1.0, 0.0625):
        c[f"B1 width, 90 ep, frac {f:g}"] = {d: pick(axis="G", d=d, epochs=90, frac=f) for d in (64, 128, 256, 512)}
    c["B1 steps (epochs), d=128"] = {e: pick(axis="G", d=128, epochs=e, frac=1.0) for e in (10, 30, 90)}
    st = {3613: pick(axis="B2x", n_rec=16, d=128, steps=3613)}
    st.update({t: pick(axis="B2", method="vicreg", n_rec=16, d=128, steps=t) for t in (10840, 32520)})
    c["B2 steps, n=16, d=128"] = st
    return c


def fit(xs, ys, floor=True):
    lx, ly = np.log(xs), np.log(np.maximum(ys, 1e-4))
    slope, icpt = np.polyfit(lx, ly, 1)
    out = dict(alpha=float(-slope), a=float(np.exp(icpt)))
    if not floor:
        return out
    try:
        p, _ = curve_fit(lambda x, a, al, c: a * x ** (-al) + c, xs, ys, p0=(ys[0], 0.3, 0.0),
                         bounds=([0, 0, 0], [np.inf, 5, 1]), maxfev=20000)
        if p[1] < 4.9:                                    # at the bound = no identifiable floor
            out.update(alpha_c=float(p[1]), c=float(p[2]))
    except Exception:
        pass
    return out


def main():
    rng = np.random.default_rng(0)
    res = {}
    for name, pts in curves().items():
        pts = {x: rs for x, rs in pts.items() if rs}
        if len(pts) < 3:
            print(f"{name}: only {len(pts)} points, skipped"); continue
        xs = np.array(sorted(pts), float)
        res[name] = {}
        for e, f in ERR.items():
            per = [np.array([f(r) for r in pts[x]], float) for x in sorted(pts)]
            if any(np.isnan(p).any() for p in per):
                continue
            m = np.array([p.mean() for p in per])
            r = fit(xs, m)
            boot = [fit(xs, np.array([rng.choice(p) for p in per]), floor=False)["alpha"] for _ in range(1000)]
            r.update(alpha_lo=float(np.percentile(boot, 2.5)), alpha_hi=float(np.percentile(boot, 97.5)),
                     x=xs.tolist(), err=m.tolist(), n_seeds=[len(p) for p in per])
            res[name][e] = r
            cs = f"  with floor: alpha {r['alpha_c']:.2f}, c {r['c']:.3f}" if "c" in r else ""
            print(f"{name:32s} {e:5s} err {' '.join(f'{v:.3f}' for v in m)}  alpha {r['alpha']:.2f} "
                  f"[{r['alpha_lo']:.2f}, {r['alpha_hi']:.2f}]{cs}")
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    sys.exit(main())
