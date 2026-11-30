"""
Training recordings for the open-set (unseen-unit) experiment: ArcFace vs VICReg.

Each recording is one generate_drifting_recording() call with the SAME parameters as the
test recording stageA/drifting (stage_a.build_stage_a_data: Neuropixels1-128, 100 units, 600 s,
zigzag drift +-20 um), but a different seed, so its units (positions, templates, spike trains)
are new. The test recording (seed 0) is never used for training here.

Output stageA/sim_train/session_{k:02d}, one session per recording, global_id offset by 100*k so
that unit labels are unique across recordings (ArcFace classes).

  env -u LD_LIBRARY_PATH .venv/bin/python scripts/arcface/build_sim_train.py <k> [<k> ...]   # build
  env -u LD_LIBRARY_PATH .venv/bin/python scripts/arcface/build_sim_train.py --index        # write index.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "stageA" / "sim_train"
NUM_UNITS, DURATION, DRIFT_UM = 100, 600.0, 40.0
SEED0 = 101                                     # recording k uses seed SEED0 + k (test recording: seed 0)


def build(k):
    from spikeinterface.generation import generate_drifting_recording
    from spike_dataset import cache_session

    seed = SEED0 + k
    folder = OUT / f"session_{k:02d}"
    if (folder / "info.json").exists():
        print(f"session {k} already cached"); return
    _, rec, gt, extra = generate_drifting_recording(
        num_units=NUM_UNITS, duration=DURATION, probe_name="Neuropixels1-128", seed=seed,
        generate_displacement_vector_kwargs=dict(
            displacement_sampling_frequency=5.0, drift_start_um=[0, DRIFT_UM / 2],
            drift_stop_um=[0, -DRIFT_UM / 2], drift_step_um=1,
            motion_list=[dict(drift_mode="zigzag", non_rigid_gradient=None,
                              t_start_drift=min(60.0, DURATION / 4), t_end_drift=None,
                              period_s=min(200.0, DURATION / 2))]),
        extra_outputs=True)
    meta = dict(session=k, day=0, unit_locations=extra["unit_locations"],
                within_drift=dict(unit_displacements=extra["unit_displacements"],
                                  sampling_frequency=extra["displacement_sampling_frequency"]))
    info = cache_session(rec, gt, meta, folder, seed=seed, max_spikes_per_unit=500, n_jobs=8)
    gid = np.load(folder / "global_id.npy")
    np.save(folder / "global_id.npy", (gid + NUM_UNITS * k).astype(gid.dtype))
    info.update(session=k, seed=seed)
    (folder / "info.json").write_text(json.dumps(info, indent=2, default=float))
    print(f"session {k} (seed {seed}): {info['n_spikes']} spikes, {info['n_units']} units", flush=True)


def write_index():
    folders = sorted(OUT.glob("session_*"))
    infos = [json.loads((f / "info.json").read_text()) for f in folders]
    table = np.zeros((len(folders), NUM_UNITS * len(folders)), np.int8)
    for s, f in enumerate(folders):
        table[s, np.unique(np.load(f / "global_id.npy"))] = 1
    np.save(OUT / "identity_table.npy", table)
    (OUT / "index.json").write_text(json.dumps(dict(sessions=infos), indent=2, default=float))
    print(f"{len(folders)} sessions, {int(table.sum())} units, "
          f"{sum(i['n_spikes'] for i in infos)} spikes")


if __name__ == "__main__":
    if sys.argv[1:] == ["--index"]:
        write_index()
    else:
        for k in map(int, sys.argv[1:]):
            build(k)
