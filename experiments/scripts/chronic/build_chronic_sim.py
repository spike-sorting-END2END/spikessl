"""
E2 of docs/notes/2026-11-27_plan.md (design: docs/notes/2026-11-27/E1_results_and_E2_changes.md): a simulated chronic
implant. One animal, recorded on days 0, 1, 2, 3, 5, 7, 10, 14 (600 s each, Neuropixels1-128, within-day drift,
noise and firing as v1 / the test recording), with across-session changes:
  turnover   each alive unit disappears between two sessions with probability 1 - (1 - h)^(gap in days) and is
             replaced by the next unit of a 250-unit pool (100 units alive in every session)
  drift      rigid probe shift between sessions, cumulative, N(0, sigma_z^2) per session gap (+ an optional jump)
  amplitude  per-unit log-gain random walk, N(0, sigma_a^2) per session gap (new units start at gain 1)
Five series share the animal, the day-0 session and the random numbers (deaths: common uniforms, so a smaller h
loses a subset; shifts / gains: common normals scaled by sigma; noise and spike trains: one seed per day):
  h005  h 0.005, sigma_z 10 um, sigma_a 0.05      h02  h 0.02 (main)      h05  h 0.05
  hard  h 0.02, sigma_z 20 um, sigma_a 0.10       jump h 0.02 + a -60 um shift between day 5 and day 7 (same direction as the drift so far)
A unit keeps its pool index as global_id across sessions; with fixed unit parameters the SI templates do not depend
on the seed, so a persistent unit changes only through location and gain.
Seeds: pool 900, common random numbers 901, session k 1000 + k (test recording 0, sim_train16 101-116, variants
300-700).

  env -u LD_LIBRARY_PATH .venv/bin/python scripts/chronic/build_chronic_sim.py schedule
  env -u LD_LIBRARY_PATH .venv/bin/python scripts/chronic/build_chronic_sim.py build <series> <k> [<k> ...]
  env -u LD_LIBRARY_PATH .venv/bin/python scripts/chronic/build_chronic_sim.py index <series>
Output stageA/chronic/<series>/session_{k:02d} (series other than h02 link session_00 to h02), schedule.json
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "stageA" / "chronic"
DAYS = [0, 1, 2, 3, 5, 7, 10, 14]
N_ALIVE, N_POOL, DUR = 100, 250, 600.0
SERIES = dict(h005=dict(h=0.005, sz=10.0, sa=0.05, jump=0.0), h02=dict(h=0.02, sz=10.0, sa=0.05, jump=0.0),
              h05=dict(h=0.05, sz=10.0, sa=0.05, jump=0.0), hard=dict(h=0.02, sz=20.0, sa=0.10, jump=0.0),
              jump=dict(h=0.02, sz=10.0, sa=0.05, jump=-60.0))
JUMP_AT = DAYS.index(7)                                # the jump happens between day 5 and day 7
V1_UNIT = dict(alpha=(100.0, 500.0), spatial_decay=(10, 45), ellipse_shrink=(0.4, 1), ellipse_angle=(0, 2 * np.pi))
DRIFT = dict(displacement_sampling_frequency=5.0, drift_start_um=[0, 20.0], drift_stop_um=[0, -20.0], drift_step_um=1,
             motion_list=[dict(drift_mode="zigzag", non_rigid_gradient=None, t_start_drift=60.0, t_end_drift=None,
                               period_s=200.0)])


def pool():
    from spikeinterface.core.generate import _ensure_unit_params
    from spikeinterface.generation.drifting_generator import _make_probe_by_name, generate_unit_locations
    chan = _make_probe_by_name("Neuropixels1-128").contact_positions
    locs = generate_unit_locations(N_POOL, chan, margin_um=20.0, minimum_z=5.0, maximum_z=45.0, minimum_distance=18.0,
                                   max_iteration=100, distance_strict=False, seed=900)
    params = _ensure_unit_params(V1_UNIT, N_POOL, 900)
    rates = np.random.default_rng(900).uniform(2.0, 8.0, N_POOL)
    return locs, params, rates


def schedule():
    """Alive units, probe shift and per-unit gains of every session of every series (common random numbers)."""
    rng = np.random.default_rng(901)
    n = len(DAYS)
    U = rng.uniform(size=(n, N_POOL))                  # deaths
    Zs = rng.standard_normal(n)                        # probe shift increments
    Za = rng.standard_normal((n, N_POOL))              # log-gain increments
    R = rng.uniform(0.8, 1.2, (n, N_POOL))             # per-session firing-rate factors
    out = {}
    for name, p in SERIES.items():
        alive, nxt, logg, shift = list(range(N_ALIVE)), N_ALIVE, np.zeros(N_POOL), 0.0
        sess = []
        for k, d in enumerate(DAYS):
            if k > 0:
                pd = 1 - (1 - p["h"]) ** (d - DAYS[k - 1])
                died = [u for u in alive if U[k, u] < pd]
                for u in died:
                    alive[alive.index(u)] = nxt
                    nxt += 1
                assert nxt <= N_POOL
                shift += p["sz"] * Zs[k] + (p["jump"] if k == JUMP_AT else 0.0)
                logg += p["sa"] * Za[k]
                logg[nxt:] = 0.0                       # units not yet born start at gain 1
            sess.append(dict(k=k, day=d, alive=[int(u) for u in alive], shift_um=float(shift),
                             gain=[float(np.exp(logg[u])) for u in alive], rate_factor=[float(R[k, u]) for u in alive],
                             n_new=0 if k == 0 else len(set(alive) - set(sess[-1]["alive"]))))
        out[name] = sess
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "schedule.json").write_text(json.dumps(out))
    for name, sess in out.items():
        surv = [len(set(s["alive"]) & set(sess[0]["alive"])) for s in sess]
        print(f"{name:5s} day-0 units left {surv}  shift {[round(s['shift_um'], 1) for s in sess]}  "
              f"gain s.d. day 14 {np.std(np.log(sess[-1]['gain'])):.3f}")
    return out


def build(series, k):
    from spikeinterface.core.generate import generate_sorting
    from spikeinterface.generation import generate_drifting_recording
    from spike_dataset import cache_session
    folder = OUT / series / f"session_{k:02d}"
    if k == 0 and series != "h02":                     # day 0 is the same for every series
        folder.parent.mkdir(parents=True, exist_ok=True)
        if not folder.exists():
            os.symlink(os.path.join("..", "h02", "session_00"), folder)
        print(f"{series} session 0 -> h02/session_00"); return
    if (folder / "info.json").exists():
        print(f"{series} session {k} already cached"); return
    s = json.loads((OUT / "schedule.json").read_text())[series][k]
    locs, params, rates = pool()
    a = np.array(s["alive"])
    loc = locs[a].copy()
    loc[:, 1] += s["shift_um"]                         # rigid probe shift along depth
    seed = 1000 + k
    sorting = generate_sorting(num_units=len(a), sampling_frequency=30000.0, durations=[DUR],
                               firing_rates=rates[a] * np.array(s["rate_factor"]), refractory_period_ms=4.0, seed=seed)
    sv = sorting.to_spike_vector()
    amp = np.asarray(s["gain"])[sv["unit_index"]]
    _, rec, gt, extra = generate_drifting_recording(
        num_units=len(a), duration=DUR, probe_name="Neuropixels1-128", unit_locations=loc, sorting=sorting,
        generate_displacement_vector_kwargs=DRIFT,
        generate_templates_kwargs=dict(ms_before=1.5, ms_after=3.0, mode="ellipsoid",
                                       unit_params={n: np.asarray(v)[a] for n, v in params.items()}),
        amplitude_factor=amp, extra_outputs=True, seed=seed)
    meta = dict(session=k, day=s["day"], unit_locations=extra["unit_locations"],
                within_drift=dict(unit_displacements=extra["unit_displacements"],
                                  sampling_frequency=extra["displacement_sampling_frequency"]))
    info = cache_session(rec, gt, meta, folder, seed=seed, max_spikes_per_unit=None, n_jobs=8,
                         noise_chunk_s=np.arange(0, DUR, 15.0))
    gid = np.load(folder / "global_id.npy")            # local unit index -> pool index
    np.save(folder / "global_id.npy", a[gid].astype(np.int32))
    info.update(session=k, day=float(s["day"]), seed=seed, series=series, shift_um=s["shift_um"],
                n_alive=len(a), n_new=s["n_new"])
    (folder / "info.json").write_text(json.dumps(info, indent=2, default=float))
    print(f"{series} session {k} (day {s['day']}): {info['n_spikes']} spikes, {info['n_units']} units detected, "
          f"{s['n_new']} new, shift {s['shift_um']:.1f} um", flush=True)


def write_index(series):
    folders = sorted((OUT / series).glob("session_*"))
    infos = [json.loads((f / "info.json").read_text()) for f in folders]
    for k, inf in enumerate(infos):
        inf.update(session=k, day=float(DAYS[k]))
    table = np.zeros((len(folders), N_POOL), np.int8)
    for k, f in enumerate(folders):
        table[k, np.unique(np.load(f / "global_id.npy"))] = 1
    np.save(OUT / series / "identity_table.npy", table)
    (OUT / series / "index.json").write_text(json.dumps(dict(sessions=infos), indent=2, default=float))
    print(f"{series}: {len(folders)} sessions, units per session {table.sum(1).tolist()}, "
          f"day-0 units per session {(table[:, table[0] > 0]).sum(1).tolist()}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "schedule":
        schedule()
    elif a[0] == "build":
        for k in map(int, a[2:]):
            build(a[1], k)
    elif a[0] == "index":
        write_index(a[1])
