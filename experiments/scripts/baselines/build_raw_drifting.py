"""
Rebuild the stage-A DRIFTING recording (deterministic, same call as stage_a.build_stage_a_data)
and save what the external baselines need:

  stageA/raw/drifting_rec/        binary recording (for Kilosort4)
  stageA/raw/gt_drifting.npz      full GT spike trains (sample_index, unit_id)
  stageA/raw/eval_spikes.npz      the 20 000 evaluation spikes used by every other analysis
                                  (same collect_views(max_n=20000) subset): cache index, frame,
                                  unit, plus CEED/IBL-format snippets (21 channels in probe
                                  index order centred on the peak channel, 121 samples, peak at
                                  sample 42, divided by the per-channel noise level)

Checks that the regenerated GT equals the cached spikes (frames and unit ids).

  env -u LD_LIBRARY_PATH .venv/bin/python scripts/baselines/build_raw_drifting.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluate import collect_views  # noqa: E402
from spike_dataset import SpikeCache, EvalSpikeDataset  # noqa: E402

OUT = ROOT / "stageA" / "raw"
N_CH, T_CEED, PEAK = 21, 121, 42


def main(num_units=100, duration=600.0, drift_um=40.0, seed=0):
    from spikeinterface.core import get_noise_levels, load, NumpySorting
    from spikeinterface.generation import generate_drifting_recording
    if (OUT / "drifting_rec").exists() and (OUT / "gt_drifting.npz").exists():
        # already regenerated and saved: read it back (much faster than the lazy generator)
        rec = load(OUT / "drifting_rec")
        g = np.load(OUT / "gt_drifting.npz")
        gt = NumpySorting.from_samples_and_labels(g["sample_index"], g["unit_id"], float(g["fs"]))
    else:
        rec, gt = regenerate(num_units, duration, drift_um, seed, generate_drifting_recording)
    _run(rec, gt, seed, get_noise_levels)


def regenerate(num_units, duration, drift_um, seed, generate_drifting_recording):
    _, rec, gt, _ = generate_drifting_recording(
        num_units=num_units, duration=duration, probe_name="Neuropixels1-128", seed=seed,
        generate_displacement_vector_kwargs=dict(
            displacement_sampling_frequency=5.0, drift_start_um=[0, drift_um / 2],
            drift_stop_um=[0, -drift_um / 2], drift_step_um=1,
            motion_list=[dict(drift_mode="zigzag", non_rigid_gradient=None,
                              t_start_drift=min(60.0, duration / 4), t_end_drift=None,
                              period_s=min(200.0, duration / 2))]),
        extra_outputs=True)
    return rec, gt


def _run(rec, gt, seed, get_noise_levels):
    OUT.mkdir(parents=True, exist_ok=True)

    # ---- check against the cache ------------------------------------------------
    cache = SpikeCache(ROOT / "stageA" / "drifting")
    sc = cache.sessions[cache.session_ids[0]]
    sv = gt.to_spike_vector()
    gt_frames = sv["sample_index"].astype(np.int64)
    gt_units = np.asarray(gt.unit_ids)[sv["unit_index"]].astype(np.int64)
    pairs = set(zip(gt_frames.tolist(), gt_units.tolist()))
    cf, cg = np.asarray(sc.frame), np.asarray(sc.global_id)
    hit = np.mean([(int(f), int(g)) in pairs for f, g in zip(cf, cg)])
    print(f"cached spikes found in regenerated GT: {hit:.4f}  ({len(cf)} cached, {len(gt_frames)} GT)")
    assert hit > 0.999, "regenerated recording does not match the cache"
    np.savez(OUT / "gt_drifting.npz", sample_index=gt_frames, unit_id=gt_units,
             fs=rec.get_sampling_frequency())

    # ---- binary recording for Kilosort4 ------------------------------------------
    if not (OUT / "drifting_rec").exists():
        rec.save(folder=OUT / "drifting_rec", format="binary", n_jobs=16, chunk_duration="2s",
                 progress_bar=False)

    # ---- evaluation spikes + CEED-format snippets ----------------------------------
    ds = EvalSpikeDataset(cache, origin="com")
    _, _, _, lab = collect_views(ds, max_n=20000)
    idx = lab["index"]
    frames, units = cf[idx], cg[idx]
    noise = get_noise_levels(rec, return_in_uV=False, seed=seed).astype(np.float32)
    nC = rec.get_num_channels()
    X = np.zeros((len(idx), N_CH, T_CEED), np.float32)
    chan = np.full((len(idx), N_CH), -1, np.int32)
    for k, (f, pc) in enumerate(zip(frames, np.asarray(sc.peak_ch)[idx])):
        tr = rec.get_traces(start_frame=int(f) - 10, end_frame=int(f) + 11).astype(np.float32) / noise
        t_peak = int(f) - 10 + int(np.argmax(np.abs(tr[:, pc])))         # align the peak to sample 42
        s0 = t_peak - PEAK
        tr = rec.get_traces(start_frame=max(s0, 0), end_frame=s0 + T_CEED).astype(np.float32) / noise
        if s0 < 0:
            tr = np.pad(tr, ((-s0, 0), (0, 0)))
        if len(tr) < T_CEED:
            tr = np.pad(tr, ((0, T_CEED - len(tr)), (0, 0)))
        ch = np.arange(pc - N_CH // 2, pc + N_CH // 2 + 1)
        ok = (ch >= 0) & (ch < nC)
        X[k, ok] = tr[:, ch[ok]].T
        chan[k, ok] = ch[ok]
    np.savez(OUT / "eval_spikes.npz", index=idx, frame=frames, unit=units, snippets=X, channels=chan)
    ptp = np.ptp(X[:, N_CH // 2], axis=-1)
    print(f"saved {len(idx)} eval spikes; peak-channel ptp median {np.median(ptp):.2f} (noise units)")


if __name__ == "__main__":
    main()
