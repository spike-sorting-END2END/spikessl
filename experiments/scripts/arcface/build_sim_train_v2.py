"""
Simulated training set v2: matched to the IBL benchmark (docs/notes/sim_v2.md has the full v1 / v2 diff).

v1 (scripts/arcface/build_sim_train.py) was easier than IBL (scripts/ibl/sim_audit.py): template SNR median
14.4 vs 8.0, half the close neighbours (3.8 vs 7.3 units within 30 um) and little waveform-shape
diversity (close-pair peak-channel shape cosine p10 0.77 vs 0.42). v2 changes exactly three things:
  1. lower amplitude      alpha (100, 500) -> (55, 200)
  2. higher density       100 -> 230 units per recording (unit-location minimum distance unchanged, 18 um)
  3. more shape diversity wider ranges of SpikeInterface's waveform parameters (SHAPE below)
and keeps the total spike count close to v1 (~347k) by capping spikes per unit at 270 instead of 500,
so the joint-training step count is unchanged. Everything else as v1: Neuropixels1-128, 600 s,
zigzag drift +-20 um, noise levels (6, 8), firing rates (2, 8) Hz, detection threshold 5, 8 recordings.
Seeds 201..208 (v1: 101..108, simulated test recording: 0).

Output stageA/sim_train_v2/session_{k:02d}, global_id offset by 230*k.

  env -u LD_LIBRARY_PATH .venv/bin/python scripts/arcface/build_sim_train_v2.py <k> [<k> ...]
  env -u LD_LIBRARY_PATH .venv/bin/python scripts/arcface/build_sim_train_v2.py --index
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "stageA" / "sim_train_v2"
NUM_UNITS, DURATION, DRIFT_UM, MAX_SPIKES = 230, 600.0, 40.0, 300
SEED0 = 201
SHAPE = dict(depolarization_ms=(0.07, 0.18),     # SI defaults (0.09, 0.14)
             repolarization_ms=(0.4, 0.9),       # (0.5, 0.8)
             recovery_ms=(0.8, 1.6),             # (1.0, 1.5)
             positive_amplitude=(0.05, 0.3),     # (0.05, 0.15)
             smooth_ms=(0.03, 0.08),             # (0.03, 0.07)
             propagation_speed=(200.0, 400.0))   # (250, 350)
# a first, wider setting (depol 0.06-0.25, repol 0.3-1.0, recovery 0.6-1.8, positive 0.05-0.6, smooth
# 0.02-0.1, speed 100-500) overshot: close-pair peak-channel shape cosine p10 0.04 vs IBL 0.42
UNIT_PARAMS = dict(alpha=(60.0, 240.0),          # v1 (100, 500)
                   spatial_decay=(10, 45), ellipse_shrink=(0.4, 1), ellipse_angle=(0, 2 * np.pi),  # as v1
                   **SHAPE)


def build(k):
    from spikeinterface.generation import generate_drifting_recording
    from spike_dataset import cache_session

    seed = SEED0 + k
    folder = OUT / f"session_{k:02d}"
    if (folder / "info.json").exists():
        print(f"session {k} already cached"); return
    _, rec, gt, extra = generate_drifting_recording(
        num_units=NUM_UNITS, duration=DURATION, probe_name="Neuropixels1-128", seed=seed,
        generate_templates_kwargs=dict(ms_before=1.5, ms_after=3.0, mode="ellipsoid", unit_params=UNIT_PARAMS),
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
    info = cache_session(rec, gt, meta, folder, seed=seed, max_spikes_per_unit=MAX_SPIKES, n_jobs=8)
    gid = np.load(folder / "global_id.npy")
    np.save(folder / "global_id.npy", (gid + NUM_UNITS * k).astype(gid.dtype))
    info.update(session=k, seed=seed, sim_version="v2")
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
