"""
Simulation variants for experiment II (docs/notes/2026-11-22_plan.md, (c) II, mixture M1): other simulated
distributions, each a generic perturbation of v1 (scripts/arcface/build_sim_train.py) and NONE tuned to IBL
(unlike v2). Everything not listed is as v1 (Neuropixels1-128, 600 s, 100 units, zigzag drift +-20 um, noise
(6, 8), firing rates (2, 8) Hz, SI default waveform parameters, alpha (100, 500), 500 spikes per unit).
  noise   noise levels (10, 14), noise spatial decay 40 um (v1: (6, 8), 25 um)
  dense   200 units per recording, 250 spikes per unit (v1: 100, 500; total spikes kept)
  drift   +-50 um zigzag with a 100-s period and a non-rigid gradient of 0.5 (v1: +-20 um, 200 s, rigid)
  shape   wide waveform parameters (depolarisation 0.06-0.25 ms, repolarisation 0.3-1.0, recovery 0.6-1.8,
          positive amplitude 0.05-0.6, smoothing 0.02-0.1, propagation speed 100-500 um/ms)
8 recordings per variant; seeds 300 + 100 * variant index + k; global_id offset by num_units * k.

  env -u LD_LIBRARY_PATH .venv/bin/python scripts/arcface/build_sim_variant.py <variant> <k> [<k> ...]
  env -u LD_LIBRARY_PATH .venv/bin/python scripts/arcface/build_sim_variant.py <variant> --index
Output stageA/sim_var_<variant>/session_{k:02d}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
VARIANTS = ["noise", "dense", "drift", "shape"]
WIDE = dict(depolarization_ms=(0.06, 0.25), repolarization_ms=(0.3, 1.0), recovery_ms=(0.6, 1.8),
            positive_amplitude=(0.05, 0.6), smooth_ms=(0.02, 0.1), propagation_speed=(100.0, 500.0))
V1_UNIT = dict(alpha=(100.0, 500.0), spatial_decay=(10, 45), ellipse_shrink=(0.4, 1), ellipse_angle=(0, 2 * np.pi))


def config(v):
    c = dict(num_units=100, max_spikes=500, noise=dict(noise_levels=(6.0, 8.0), spatial_decay=25.0),
             drift_um=40.0, period=200.0, gradient=None, unit_params=V1_UNIT)
    if v == "noise":
        c["noise"] = dict(noise_levels=(10.0, 14.0), spatial_decay=40.0)
    elif v == "dense":
        c.update(num_units=200, max_spikes=250)
    elif v == "drift":
        c.update(drift_um=100.0, period=100.0, gradient=0.5)
    elif v == "shape":
        c["unit_params"] = dict(V1_UNIT, **WIDE)
    return c


def build(v, k):
    from spikeinterface.generation import generate_drifting_recording
    from spike_dataset import cache_session
    c = config(v)
    seed = 300 + 100 * VARIANTS.index(v) + k
    folder = ROOT / "stageA" / f"sim_var_{v}" / f"session_{k:02d}"
    if (folder / "info.json").exists():
        print(f"{v} session {k} already cached"); return
    _, rec, gt, extra = generate_drifting_recording(
        num_units=c["num_units"], duration=600.0, probe_name="Neuropixels1-128", seed=seed,
        generate_templates_kwargs=dict(ms_before=1.5, ms_after=3.0, mode="ellipsoid", unit_params=c["unit_params"]),
        generate_noise_kwargs=c["noise"],
        generate_displacement_vector_kwargs=dict(
            displacement_sampling_frequency=5.0, drift_start_um=[0, c["drift_um"] / 2],
            drift_stop_um=[0, -c["drift_um"] / 2], drift_step_um=1,
            motion_list=[dict(drift_mode="zigzag", non_rigid_gradient=c["gradient"], t_start_drift=60.0,
                              t_end_drift=None, period_s=c["period"])]),
        extra_outputs=True)
    meta = dict(session=k, day=0, unit_locations=extra["unit_locations"],
                within_drift=dict(unit_displacements=extra["unit_displacements"],
                                  sampling_frequency=extra["displacement_sampling_frequency"]))
    info = cache_session(rec, gt, meta, folder, seed=seed, max_spikes_per_unit=c["max_spikes"], n_jobs=8)
    gid = np.load(folder / "global_id.npy")
    np.save(folder / "global_id.npy", (gid + c["num_units"] * k).astype(gid.dtype))
    info.update(session=k, seed=seed, sim_version=f"var_{v}")
    (folder / "info.json").write_text(json.dumps(info, indent=2, default=float))
    print(f"{v} session {k} (seed {seed}): {info['n_spikes']} spikes, {info['n_units']} units", flush=True)


def write_index(v):
    out = ROOT / "stageA" / f"sim_var_{v}"
    folders = sorted(out.glob("session_*"))
    infos = [json.loads((f / "info.json").read_text()) for f in folders]
    n = config(v)["num_units"]
    table = np.zeros((len(folders), n * len(folders)), np.int8)
    for s, f in enumerate(folders):
        table[s, np.unique(np.load(f / "global_id.npy"))] = 1
    np.save(out / "identity_table.npy", table)
    (out / "index.json").write_text(json.dumps(dict(sessions=infos), indent=2, default=float))
    print(f"{v}: {len(folders)} sessions, {int(table.sum())} units, {sum(i['n_spikes'] for i in infos)} spikes")


if __name__ == "__main__":
    v = sys.argv[1]
    assert v in VARIANTS
    if sys.argv[2:] == ["--index"]:
        write_index(v)
    else:
        for k in map(int, sys.argv[2:]):
            build(v, k)
