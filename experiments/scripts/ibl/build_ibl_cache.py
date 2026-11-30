"""
Convert the CEED IBL benchmark (Vishnubhotla et al. 2023; external/CEED-data/IBL_400neuron_200spike_dataset)
into our SpikeCache format, so the same encoder, augmentations and evaluation run on real data.

Source: 400 Kilosort-2.5 "good" units from two IBL Neuropixels 1.0 sessions (DY009, DY016),
200 spikes per unit in each of train / val / test (same units, disjoint spikes).
Each spike: 21 channels x 121 samples (30 kHz), centred on the peak channel (index 10),
already noise-normalised (background std ~1); channel_num = absolute probe channel (-1 = off the probe),
channel_spike_locs = channel (x, z) in um.

Output stageA/ibl/session_{00,01,02} = train / val / test:
  wf [N, 65, C] float16   samples 20..84 (trough at ~42: 22 before, 42 after incl. jitter 2) = our T 61 + 2x2
  xy, chan_idx, n_ch      valid channels only (padding removed)
  peak_ch, peak_y, amp, global_id (= CEED label), frame (= spike index, no time order), gt_loc (= 0, unknown)
  noise_bank              Gaussian noise with the dataset's own spatial (384 x 384) and temporal covariance,
                          as CEED's own noise augmentation; all channels marked clean
  loc_com, loc_mono       per-spike localisation, as on the simulated data
The two sessions share probe coordinates, so absolute locations of units from DY009 and DY016 overlap:
the location block cannot use the session identity (it is not given to any method).

  env -u LD_LIBRARY_PATH .venv/bin/python scripts/ibl/build_ibl_cache.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from spike_dataset import localize_session  # noqa: E402

SRC = ROOT / "external" / "CEED-data" / "IBL_400neuron_200spike_dataset"
OUT = ROOT / "stageA" / "ibl"
T0, T_SUP, JITTER = 20, 65, 2          # crop [20, 85) of 121
SPLITS = ["train", "val", "test"]


def probe_locations(cn, cl):
    locs = np.full((384, 2), np.nan, np.float32)
    ok = cn >= 0
    locs[cn[ok].astype(int)] = cl[ok]
    assert not np.isnan(locs).any(), "some probe channels never appear"
    return locs


def noise_bank(n, rng):
    sc = np.load(SRC / "covariances" / "spatial_cov.npy")
    tc = np.load(SRC / "covariances" / "temporal_cov.npy")[T0:T0 + T_SUP, T0:T0 + T_SUP]
    Ls = np.linalg.cholesky(sc + 1e-6 * np.eye(len(sc)))
    Lt = np.linalg.cholesky(tc + 1e-6 * np.eye(len(tc)))
    z = rng.standard_normal((n, T_SUP, len(sc))).astype(np.float32)
    return (Lt @ z @ Ls.T).astype(np.float16)


def main():
    rng = np.random.default_rng(0)
    cn_all = np.concatenate([np.load(SRC / f"channel_num_{s}.npy") for s in SPLITS])
    cl_all = np.concatenate([np.load(SRC / f"channel_spike_locs_{s}.npy") for s in SPLITS])
    locs = probe_locations(cn_all, cl_all)
    bank = noise_bank(2000, rng)
    infos = []
    for k, split in enumerate(SPLITS):
        out = OUT / f"session_{k:02d}"
        out.mkdir(parents=True, exist_ok=True)
        sp = np.load(SRC / f"spikes_{split}.npy", mmap_mode="r")          # [N, 21, 121]
        cn = np.load(SRC / f"channel_num_{split}.npy").astype(int)
        y = np.load(SRC / f"labels_{split}.npy").astype(np.int32)
        N, C = len(y), cn.shape[1]
        wf = np.zeros((N, T_SUP, C), np.float16)
        xy = np.zeros((N, C, 2), np.float32)
        ci = np.full((N, C), -1, np.int32)
        n_ch = np.zeros(N, np.int16)
        pk = cn[:, 10]
        for a in range(0, N, 5000):
            b = min(a + 5000, N)
            w = np.asarray(sp[a:b, :, T0:T0 + T_SUP], np.float32).transpose(0, 2, 1)   # [n, T, 21]
            for j in range(b - a):
                i = a + j
                v = np.where(cn[i] >= 0)[0]
                m = len(v)
                wf[i, :, :m] = w[j][:, v]
                ci[i, :m] = cn[i, v]
                xy[i, :m] = locs[cn[i, v]] - locs[pk[i]]
                n_ch[i] = m
        amp = np.abs(wf[:, JITTER + 18:JITTER + 25, :].astype(np.float32)).max((1, 2))
        np.save(out / "wf.npy", wf)
        for name, v in dict(xy=xy, chan_idx=ci, n_ch=n_ch, peak_ch=pk.astype(np.int32),
                            peak_y=locs[pk, 1].astype(np.float32), amp=amp, global_id=y,
                            frame=np.arange(N, dtype=np.int64), gt_loc=np.zeros((N, 3), np.float32)).items():
            np.save(out / f"{name}.npy", v)
        np.save(out / "noise_bank.npy", bank)
        np.save(out / "noise_clean.npy", np.ones((len(bank), 384), bool))
        np.save(out / "noise_frame.npy", np.zeros(len(bank), np.int64))
        np.save(out / "noise_levels.npy", np.ones(384, np.float32))
        np.save(out / "channel_locations.npy", locs)
        info = dict(session=k, day=0.0, split=split, n_spikes=N, n_units=int(len(np.unique(y))),
                    T=T_SUP - 2 * JITTER, T_sup=T_SUP, jitter=JITTER, C_max=C, R_sup=100.0,
                    detect_threshold=0.0, peak_search_um=0.0)
        (out / "info.json").write_text(json.dumps(info, indent=2))
        info = localize_session(out, radius_um=75.0, n_jobs=16)
        print(f"{split}: {N} spikes, {info['n_units']} units, mean channels {n_ch.mean():.1f}, "
              f"noise ptp {info['noise_ptp']:.2f}", flush=True)
        infos.append(info)
    np.save(OUT / "identity_table.npy", np.ones((len(SPLITS), 400), np.int8))
    (OUT / "index.json").write_text(json.dumps(dict(sessions=infos), indent=2))


if __name__ == "__main__":
    main()
