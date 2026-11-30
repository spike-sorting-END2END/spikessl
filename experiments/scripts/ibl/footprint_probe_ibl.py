"""
Footprint probe on IBL: does an embedding encode the RELATIVE spatial footprint (independent of the
absolute position)? Tests the explanation of why location features rescue CEED (ordered, peak-centred
channels) but not our encoder without channel coordinates (an unordered set of channel tokens).

Linear probes (ridge) from the clustering space of each model to footprint targets measured on the
un-augmented view (session_02, 20k random spikes). Targets as in scripts/exp_footprint_probe.py, plus
direction-aware ones that an unordered set of channels cannot see:
  spatial, magnitude only   near_ratio, far_frac, spread
  spatial, direction-aware  off_x, off_y  ptp-weighted mean offset of the channels from the peak channel (um)
                            aniso         log(RMS y-spread / RMS x-spread) around the peak channel
  temporal control          trough_peak, asym
  amplitude control         log_amp
Each target is reduced to its unit mean (the unit's footprint; per-spike noise removed) and probed
with GroupKFold over units (the probe is evaluated on unseen units, so it cannot memorise identities).
Clustering space: std -> PCA-10 for our 128-d models, the raw 5-d embedding for CEED.

  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/ibl/footprint_probe_ibl.py
Output: stageA/analysis/footprint_probe_ibl.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts"):
    sys.path.insert(0, str(p))
from evaluate import collect_views, embed  # noqa: E402
from exp_fair_eval import std_pca  # noqa: E402
from exp_footprint_probe import targets  # noqa: E402
from spike_dataset import SpikeCache, EvalSpikeDataset  # noqa: E402
from train import load_encoder  # noqa: E402

torch.set_num_threads(32)
CACHE, RUNS = ROOT / "stageA" / "ibl", ROOT / "stageA" / "ibl_runs"
OUT = ROOT / "stageA" / "analysis" / "footprint_probe_ibl.json"
MODELS = (["ceed"] + [f"vicreg_weak_s{s}" for s in range(3)] + ["joint_supcon_l1_s0"]
          + [f"vicreg_weak_nocoords_s{s}" for s in range(3)])
KEYS = ["near_ratio", "far_frac", "spread", "off_x", "off_y", "aniso", "trough_peak", "asym", "log_amp"]


def direction_targets(wf, xy, mask):
    xy = xy * 100.0
    ptp = np.ptp(wf, axis=1) * mask
    n = np.arange(len(wf))
    rel = xy - xy[n, ptp.argmax(1)][:, None]                          # offsets from the peak channel
    w = ptp / ptp.sum(1, keepdims=True)
    off = (w[..., None] * rel).sum(1)
    sx, sy = np.sqrt((w * rel[..., 0] ** 2).sum(1)), np.sqrt((w * rel[..., 1] ** 2).sum(1))
    return dict(off_x=off[:, 0], off_y=off[:, 1], aniso=np.log((sy + 1.0) / (sx + 1.0)))


def unit_mean(t, y):
    u, inv = np.unique(y, return_inverse=True)
    return (np.bincount(inv, t) / np.bincount(inv))[inv]


def r2(X, t, y):
    pred = cross_val_predict(RidgeCV(alphas=np.logspace(-2, 3, 11)), StandardScaler().fit_transform(X), t,
                             cv=GroupKFold(5), groups=y)
    return float(1 - np.mean((pred - t) ** 2) / np.var(t))


def main():
    ds = EvalSpikeDataset(SpikeCache(CACHE, sessions=[2]), origin="com")
    wf, xy, mask, lab = collect_views(ds, max_n=20000)
    y, idx = lab["global_id"], lab["index"]
    T = {**targets(wf, xy, mask), **direction_targets(wf, xy, mask)}
    T = {k: unit_mean(np.nan_to_num(T[k].astype(np.float64)), y) for k in KEYS}
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for m in (sys.argv[1:] or MODELS):
        if m in res:
            continue
        if m == "ceed":
            X = np.load(CACHE / "emb_ceed.npy")[idx].astype(np.float64)
        else:
            enc, _ = load_encoder(str(RUNS / m / "encoder.pt"))
            X = std_pca(np.asarray(embed(enc, wf, xy, mask), np.float64))
        res[m] = {k: r2(X, T[k], y) for k in KEYS}
        print(m, {k: round(v, 3) for k, v in res[m].items()}, flush=True)
        OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
