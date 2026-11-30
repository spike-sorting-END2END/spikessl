"""
Export the stage-A drifting session in the CEED / IBL dataset format, so CEED and HuiduRep can be
RETRAINED on our simulation with the authors' code (CPU only).

  stageA/raw/ceed_data/
    spikes_{train,val,test}.npy            (N, 21, 121) float32, noise-normalised, peak at sample 42
    labels_{train,val,test}.npy            (N,) int, unit ids remapped to 0..K-1
    channel_num_{train,val,test}.npy       (N, 21) float, probe channel index (-1 outside the probe)
    channel_spike_locs_{train,val,test}.npy (N, 21, 2) channel coordinates (0 outside the probe)
    covariances/spatial_cov.npy (128, 128), covariances/temporal_cov.npy (121, 121)
    meta.json

  train = every cached spike in the first 80 % of the session (the same spikes our encoders are
          trained on: SpikeCache.frame_range(time_range=(0, 0.8)))
  test  = the 20 000 evaluation spikes (stageA/raw/eval_spikes.npz), same order
  val   = test (only used by the authors' code for monitoring)

Noise covariances: CEED's own `noise_whitener` (external/CEED/analysis/data_gen_utils.py, executed
from source because that module imports umap), on 60 s of the noise-normalised recording.

  env -u LD_LIBRARY_PATH .venv/bin/python scripts/baselines/export_ceed_format.py
"""
from __future__ import annotations

import ast
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
RAW = ROOT / "stageA" / "raw"
OUT = RAW / "ceed_data"
N_CH, T_CEED, PEAK = 21, 121, 42


def ceed_functions():
    """kill_signal, search_noise_snippets, noise_whitener from the CEED source, unchanged."""
    src = (ROOT / "external" / "CEED" / "analysis" / "data_gen_utils.py").read_text()
    tree = ast.parse(src)
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef)
            and n.name in ("kill_signal", "search_noise_snippets", "noise_whitener")]
    ns = {"np": np, "random": random}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "ceed_data_gen_utils", "exec"), ns)
    return ns


def cut(rec, noise, frames, peak_ch):
    nC = rec.get_num_channels()
    locs = rec.get_channel_locations()
    X = np.zeros((len(frames), N_CH, T_CEED), np.float32)
    ch_num = np.full((len(frames), N_CH), -1.0)
    ch_loc = np.zeros((len(frames), N_CH, 2))
    for k, (f, pc) in enumerate(zip(frames, peak_ch)):
        tr = rec.get_traces(start_frame=int(f) - 10, end_frame=int(f) + 11).astype(np.float32) / noise
        s0 = int(f) - 10 + int(np.argmax(np.abs(tr[:, pc]))) - PEAK      # peak -> sample 42
        tr = rec.get_traces(start_frame=max(s0, 0), end_frame=s0 + T_CEED).astype(np.float32) / noise
        if s0 < 0:
            tr = np.pad(tr, ((-s0, 0), (0, 0)))
        if len(tr) < T_CEED:
            tr = np.pad(tr, ((0, T_CEED - len(tr)), (0, 0)))
        ch = np.arange(pc - N_CH // 2, pc + N_CH // 2 + 1)
        ok = (ch >= 0) & (ch < nC)
        X[k, ok] = tr[:, ch[ok]].T
        ch_num[k, ok] = ch[ok]
        ch_loc[k, ok] = locs[ch[ok]]
    return X, ch_num, ch_loc


def main():
    from spikeinterface.core import get_noise_levels, load
    from spike_dataset import SpikeCache
    rec = load(RAW / "drifting_rec")
    noise = get_noise_levels(rec, return_in_uV=False, seed=0).astype(np.float32)
    cache = SpikeCache(ROOT / "stageA" / "drifting")
    s = cache.session_ids[0]
    sc = cache.sessions[s]
    frame, gid, pk = np.asarray(sc.frame), np.asarray(sc.global_id), np.asarray(sc.peak_ch)
    units = np.unique(gid)
    remap = {u: i for i, u in enumerate(units)}
    OUT.mkdir(parents=True, exist_ok=True)

    lo, hi = cache.frame_range(s, (0.0, 0.8))
    tr_idx = np.where((frame >= lo) & (frame < hi))[0]
    ev = np.load(RAW / "eval_spikes.npz")
    splits = {"train": tr_idx, "test": ev["index"]}
    for name, idx in splits.items():
        X, cn, cl = cut(rec, noise, frame[idx], pk[idx])
        y = np.array([remap[u] for u in gid[idx]])
        if name == "test":
            assert np.allclose(X, ev["snippets"]), "test snippets differ from eval_spikes.npz"
        for split in (["test", "val"] if name == "test" else ["train"]):
            np.save(OUT / f"spikes_{split}.npy", X)
            np.save(OUT / f"labels_{split}.npy", y)
            np.save(OUT / f"channel_num_{split}.npy", cn)
            np.save(OUT / f"channel_spike_locs_{split}.npy", cl)
        print(f"{name}: {X.shape}, {len(np.unique(y))} units", flush=True)

    # noise covariances with CEED's own estimator, on 60 s of noise-normalised traces
    f = ceed_functions()
    random.seed(0); np.random.seed(0)
    traces = rec.get_traces(start_frame=0, end_frame=int(60 * rec.get_sampling_frequency())).astype(np.float32) / noise
    sp, tp = f["noise_whitener"](traces, T_CEED, 50)
    (OUT / "covariances").mkdir(exist_ok=True)
    np.save(OUT / "covariances" / "spatial_cov.npy", np.real(sp).astype(np.float32))
    np.save(OUT / "covariances" / "temporal_cov.npy", np.real(tp).astype(np.float32))
    meta = dict(n_train=int(len(tr_idx)), n_test=int(len(ev["index"])), n_units=int(len(units)),
                units=[int(u) for u in units], train_frame_range=[float(lo), float(hi)],
                cov_seconds=60, cov_threshold=3.0, cov_window=50)
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    print("covariances:", sp.shape, tp.shape, "| train/test saved to", OUT)


if __name__ == "__main__":
    main()
