"""
Do small local views make the encoder discard the spike's spatial footprint?

Linear probes (ridge, 5-fold CV, R^2) from the encoder output h of the un-augmented global view
to per-spike properties measured on that same input view, for the VICReg 2x2 augmentation
ablation (strength x local-view size), seeds 0-2.

Targets (from the view: waveforms [T, C], channel positions relative to the origin, mask):
  spatial
    near_ratio   2nd-largest peak-to-peak (ptp) among channels within 25 um of the peak channel,
                 divided by the peak-channel ptp
    far_frac     fraction of the total ptp on channels > 40 um from the peak channel
    spread       ptp-weighted RMS distance of the channels from the peak channel (um)
  temporal (control: visible in every local view that contains the peak)
    trough_peak  samples from trough to the following maximum on the peak channel
    asym         max / |min| on the peak channel
  amplitude
    log_amp      log of the peak-channel ptp
Each target is also split into its unit mean (between-unit part, uses GT labels for the analysis
only) and the within-unit residual; a sortable embedding should predict the first and not the second.
Probes are fitted on h itself and on std -> PCA-10 of h (the space HDBSCAN clusters).
Hypothesis: the larger local views improve the spatial targets, especially far_frac and spread,
much more than the temporal control.

  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/exp_footprint_probe.py
Output: stageA/analysis/footprint_probe.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import collect_views, embed  # noqa: E402
from exp_fair_eval import std_pca  # noqa: E402
from spike_dataset import SpikeCache, EvalSpikeDataset  # noqa: E402
from train import load_encoder  # noqa: E402

VARIANTS = {  # label -> tag
    "default strength, small local (40 um, 10 ch)": "cmp6",
    "default strength, large local (70 um, 16 ch)": "cmp6locL",
    "milder strength, small local": "cmp6mild",
    "milder strength, large local": "cmp6weak",
}
SEEDS = [0, 1, 2]
OUT = ROOT / "stageA" / "analysis" / "footprint_probe.json"
TARGETS = ["near_ratio", "far_frac", "spread", "trough_peak", "asym", "log_amp"]


def targets(wf, xy, mask):
    xy = xy * 100.0                                                   # views store positions in units of 100 um
    ptp = np.ptp(wf, axis=1) * mask                                   # [N, C]
    pk = ptp.argmax(1)
    n = np.arange(len(wf))
    d = np.linalg.norm(xy - xy[n, pk][:, None], axis=-1)              # [N, C]
    a_pk = ptp[n, pk]
    near = np.where(mask & (d > 0) & (d <= 25), ptp, 0).max(1) / a_pk
    far = np.where(mask & (d > 40), ptp, 0).sum(1) / np.maximum(ptp.sum(1), 1e-6)
    spread = np.sqrt((ptp * d ** 2).sum(1) / ptp.sum(1))
    w = wf[n, :, pk]                                                  # [N, T]
    tr = w.argmin(1)
    after = np.where(np.arange(w.shape[1])[None] >= tr[:, None], w, -np.inf)
    trough_peak = after.argmax(1) - tr
    asym = w.max(1) / np.abs(w.min(1))
    return dict(near_ratio=near, far_frac=far, spread=spread, trough_peak=trough_peak.astype(float),
                asym=asym, log_amp=np.log(a_pk))


def r2(H, t):
    X = StandardScaler().fit_transform(H)
    pred = cross_val_predict(RidgeCV(alphas=np.logspace(-2, 3, 11)), X, t,
                             cv=KFold(5, shuffle=True, random_state=0))
    return float(1 - np.mean((pred - t) ** 2) / np.var(t))


def split(t, y):
    """per-spike target -> unit-mean part (between units) and residual (within unit)."""
    mu = {u: t[y == u].mean() for u in np.unique(y)}
    b = np.array([mu[u] for u in y])
    return b, t - b


def main():
    cache = SpikeCache(ROOT / "stageA" / "drifting")
    wf, xy, mask, lab = collect_views(EvalSpikeDataset(cache, origin="com"), max_n=20000)
    T = targets(wf, xy, mask)
    y = np.asarray(lab["global_id"])
    T2 = {}
    for k, v in T.items():
        b, w = split(v, y)
        T2[k + "_between"], T2[k + "_within"] = b, w
    out = {}
    for label, tag in VARIANTS.items():
        rows = []
        for s in SEEDS:
            ck = ROOT / "stageA" / "runs" / f"vicreg_com_neuron_s{s}_{tag}" / "encoder.pt"
            enc, _ = load_encoder(str(ck), "cuda")
            H = embed(enc, wf, xy, mask, "cuda")
            P = std_pca(H)                                    # the clustering space (std -> PCA-10)
            rows.append({**{k: r2(H, v) for k, v in T.items()}, **{k + "_pca10": r2(P, v) for k, v in T.items()},
                         **{k + "_pca10": r2(P, v) for k, v in T2.items()}})
        out[label] = {k: [float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))] for k in rows[0]}
        print(label, {k: round(v[0], 3) for k, v in out[label].items()}, flush=True)
    OUT.write_text(json.dumps(out, indent=1))
    for suf, name in (("", "h (128-d)"), ("_pca10", "std -> PCA-10 (clustering space)"),
                      ("_between_pca10", "PCA-10, unit-mean part of each target (between units)"),
                      ("_within_pca10", "PCA-10, within-unit residual of each target")):
        print(f"\nR^2 from {name}, mean over seeds 0-2")
        print(f"{'variant':48s}" + "".join(f"{k:>12s}" for k in TARGETS))
        for label, r in out.items():
            print(f"{label:48s}" + "".join(f"{r[k + suf][0]:12.3f}" for k in TARGETS))


if __name__ == "__main__":
    main()
