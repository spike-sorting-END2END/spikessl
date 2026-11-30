"""
Multi-session chronic recording simulator (SpikeInterface >= 0.105)
====================================================================

One fixed population of neurons ("pool") is recorded across several sessions/days.
Every session is a full SpikeInterface recording + GT sorting whose unit ids are
GLOBAL neuron ids, so cross-session identity ground truth is exact.

What changes between sessions (each with its own knob in SimConfig):
  1. probe-tissue displacement   rigid offset (settling + random walk) and
                                 non-rigid depth gradient, plus small per-unit jitter
  2. within-session drift        zigzag / bumps with random amplitude per session
  3. waveform evolution          random walk of the template parameters
                                 (amplitude, kinetics, spatial decay, shape) + slow amplitude decay
  4. turnover                    lifespans (birth/death), random silent sessions,
                                 and *natural* turnover: neurons moving out of the probe range
  5. firing-rate changes         per-session log-normal modulation

What stays fixed: the pool's base 3D locations and identities.

Outputs per session (in memory, optionally saved to disk):
  recording   drifting recording (lazy, deterministic; save with --save)
  sorting     GT sorting, unit ids = global neuron ids
  meta        dict: true 3D locations this session, template params, rates,
              within-session displacement trace, detectability, ...
Global:
  identity table  [n_sessions, n_pool]: 0 = absent, 1 = active but undetectable, 2 = detectable

CAVEAT: in simulation, how waveform vs location change is YOUR assumption.
Use this to test that a method works, not to prove that location is more stable
than waveform -- that claim needs real chronic data.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
from spikeinterface.core import generate_sorting
from spikeinterface.core.generate import generate_unit_locations, default_unit_params_range
from spikeinterface.generation import generate_drifting_recording
from spikeinterface.generation.drifting_generator import _make_probe_by_name


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
@dataclass
class SimConfig:
    # recording
    probe_name: str = "Neuropixels1-128"
    sampling_frequency: float = 30000.0
    duration_s: float = 300.0
    days: list = field(default_factory=lambda: [0, 1, 2, 4, 7, 14, 28])
    noise_levels: tuple = (6.0, 8.0)                 # uV
    ms_before: float = 1.5
    ms_after: float = 3.0

    # population
    num_units_pool: int = 150
    location_margin_um: float = 80.0                 # pool extends beyond the probe -> natural turnover
    min_unit_distance_um: float = 18.0
    base_rate_lognormal: tuple = (np.log(3.0), 0.6)  # (mu, sigma) of firing rate in Hz
    rate_session_sigma: float = 0.3                  # per-session log-normal modulation

    # 1. inter-session displacement (um)
    settle_amplitude_um: float = 40.0                # probe settling: A * (1 - exp(-day/tau))
    settle_tau_days: float = 5.0
    rigid_walk_um_per_sqrt_day: float = 6.0          # random walk on top of settling
    x_walk_um_per_sqrt_day: float = 1.0
    nonrigid_gradient_per_sqrt_day: float = 0.003    # extra dy per um of depth (relative to probe centre)
    unit_jitter_um: float = 2.0                      # per-unit, per-session tissue jitter

    # 2. within-session drift
    within_drift_um: tuple = (5.0, 20.0)             # peak-to-peak range, sampled per session
    within_drift_modes: tuple = ("zigzag", "bump", "random_walk")

    # 3. waveform evolution
    waveform_change: float = 1.0                     # global multiplier, 0 = waveforms frozen
    param_walk_frac_per_sqrt_day: float = 0.03       # random-walk step as fraction of each param's range
    amplitude_decay_per_day: tuple = (0.0, 0.01)     # per-unit exponential decay rate of 'alpha'

    # 4. turnover
    p_born_late: float = 0.1                         # fraction of units appearing after day 0
    p_die: float = 0.15                              # fraction of units disappearing before the end
    p_silent: float = 0.05                           # random silent probability per session
    detect_snr: float = 5.0                          # template ptp / noise for "detectable"

    seed: int = 0


# --------------------------------------------------------------------------
# Simulator
# --------------------------------------------------------------------------
PARAM_KEYS = [k for k in default_unit_params_range]   # alpha, depolarization_ms, ...


class MultiSessionSimulator:
    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.probe = _make_probe_by_name(cfg.probe_name)
        self.probe.set_device_channel_indices(np.arange(self.probe.get_contact_count()))
        self.channel_locations = self.probe.contact_positions.copy()
        self._init_pool()
        self._init_session_trajectories()

    # ---- fixed population --------------------------------------------------
    def _init_pool(self):
        c, r = self.cfg, self.rng
        self.base_locations = generate_unit_locations(
            c.num_units_pool, self.channel_locations, margin_um=c.location_margin_um,
            minimum_z=5.0, maximum_z=45.0, minimum_distance=c.min_unit_distance_um,
            max_iteration=200, distance_strict=False, seed=c.seed)
        self.base_rates = np.exp(r.normal(*c.base_rate_lognormal, c.num_units_pool))

        # base template parameters, sampled once per neuron
        self.base_params = {}
        for k, (lo, hi) in default_unit_params_range.items():
            self.base_params[k] = r.uniform(lo, hi, c.num_units_pool)
        self.decay_rate = r.uniform(*c.amplitude_decay_per_day, c.num_units_pool)

        # lifespans
        last = c.days[-1]
        self.birth_day = np.zeros(c.num_units_pool)
        self.death_day = np.full(c.num_units_pool, np.inf)
        born = r.random(c.num_units_pool) < c.p_born_late
        die = r.random(c.num_units_pool) < c.p_die
        if last > 0:
            self.birth_day[born] = r.uniform(0, last, born.sum())
            self.death_day[die] = r.uniform(0, last, die.sum())
        bad = self.death_day <= self.birth_day           # keep lifespans valid
        self.death_day[bad] = np.inf

    # ---- per-session trajectories (sampled sequentially over days) -----------
    def _init_session_trajectories(self):
        c, r = self.cfg, self.rng
        n, N = len(c.days), c.num_units_pool
        y_ch = self.channel_locations[:, 1]
        self.depth_centre = 0.5 * (y_ch.min() + y_ch.max())

        self.rigid_dy, self.rigid_dx, self.gradient = np.zeros(n), np.zeros(n), np.zeros(n)
        self.params = []                                   # list of dicts per session
        walk_dy = walk_dx = grad = 0.0
        params = {k: v.copy() for k, v in self.base_params.items()}
        prev_day = c.days[0]
        for s, day in enumerate(c.days):
            gap = np.sqrt(max(day - prev_day, 0))
            walk_dy += r.normal(0, c.rigid_walk_um_per_sqrt_day * gap)
            walk_dx += r.normal(0, c.x_walk_um_per_sqrt_day * gap)
            grad += r.normal(0, c.nonrigid_gradient_per_sqrt_day * gap)
            settle = c.settle_amplitude_um * (1 - np.exp(-day / c.settle_tau_days))
            self.rigid_dy[s], self.rigid_dx[s], self.gradient[s] = settle + walk_dy, walk_dx, grad

            # waveform parameter random walk, clipped to the generator's valid ranges
            if s > 0 and c.waveform_change > 0:
                for k, (lo, hi) in default_unit_params_range.items():
                    if k == "ellipse_angle":                # circular parameter, no clipping
                        params[k] = params[k] + r.normal(0, 0.05 * gap * c.waveform_change, N)
                        continue
                    step = c.param_walk_frac_per_sqrt_day * (hi - lo) * gap * c.waveform_change
                    params[k] = np.clip(params[k] + r.normal(0, step, N), lo, hi)
            p = {k: v.copy() for k, v in params.items()}
            p["alpha"] = p["alpha"] * np.exp(-self.decay_rate * day * c.waveform_change)
            self.params.append(p)
            prev_day = day

    def _probe_copy(self):
        p = self.probe.copy()                              # copy() drops the wiring
        p.set_device_channel_indices(np.arange(p.get_contact_count()))
        return p

    def session_locations(self, s):
        """True 3D locations of all pool units in session s (before within-session drift)."""
        c = self.cfg
        loc = self.base_locations.copy()
        dy = self.rigid_dy[s] + self.gradient[s] * (loc[:, 1] - self.depth_centre)
        loc[:, 0] += self.rigid_dx[s]
        loc[:, 1] += dy
        jitter_rng = np.random.default_rng([c.seed, s, 1])
        loc[:, :2] += jitter_rng.normal(0, c.unit_jitter_um, (len(loc), 2))
        return loc

    # ---- one session ---------------------------------------------------------
    def make_session(self, s):
        c = self.cfg
        day = c.days[s]
        r = np.random.default_rng([c.seed, s, 2])
        N = c.num_units_pool

        alive = (self.birth_day <= day) & (day < self.death_day)
        silent = r.random(N) < c.p_silent
        active_ids = np.where(alive & ~silent)[0]
        n = len(active_ids)

        rates = self.base_rates[active_ids] * np.exp(r.normal(0, c.rate_session_sigma, n))
        loc_all = self.session_locations(s)
        loc = loc_all[active_ids]

        sorting = generate_sorting(num_units=n, sampling_frequency=c.sampling_frequency,
                                   durations=[c.duration_s], firing_rates=rates,
                                   refractory_period_ms=4.0, seed=int(r.integers(2**31)))
        sorting = sorting.rename_units(active_ids)        # unit ids = global neuron ids

        amp = r.uniform(*c.within_drift_um)
        mode = str(r.choice(c.within_drift_modes))
        motion = dict(drift_mode=mode, non_rigid_gradient=None, t_start_drift=0.0,
                      t_end_drift=None, period_s=float(r.uniform(100, 300)))
        unit_params = {k: v[active_ids] for k, v in self.params[s].items()}

        _, rec, gt, extra = generate_drifting_recording(
            probe=self._probe_copy(), unit_locations=loc, sorting=sorting,
            duration=c.duration_s, sampling_frequency=c.sampling_frequency,
            generate_displacement_vector_kwargs=dict(
                displacement_sampling_frequency=5.0,
                drift_start_um=[0, amp / 2], drift_stop_um=[0, -amp / 2],
                drift_step_um=1, motion_list=[motion]),
            generate_templates_kwargs=dict(ms_before=c.ms_before, ms_after=c.ms_after,
                                           mode="ellipsoid", unit_params=unit_params),
            generate_noise_kwargs=dict(noise_levels=c.noise_levels, spatial_decay=25.0),
            extra_outputs=True, seed=int(r.integers(2**31)))

        templates = extra["templates"].templates_array        # (n, T, C) in uV
        ptp = np.ptp(templates, axis=1).max(axis=1)
        detectable = ptp / np.mean(c.noise_levels) >= c.detect_snr

        meta = dict(
            session=s, day=day, unit_ids=active_ids, unit_locations=loc,
            rigid_dy=self.rigid_dy[s], rigid_dx=self.rigid_dx[s], gradient=self.gradient[s],
            firing_rates=rates, template_ptp_uv=ptp, detectable=detectable,
            unit_params=unit_params,
            within_drift=dict(mode=mode, amplitude_um=amp,
                              unit_displacements=extra["unit_displacements"],   # (T_disp, n, 2)
                              sampling_frequency=extra["displacement_sampling_frequency"]),
        )
        return rec, gt, meta

    # ---- all sessions --------------------------------------------------------
    def run(self, save_folder=None, save_recordings=False, n_jobs=1, verbose=True):
        c = self.cfg
        sessions = []
        table = np.zeros((len(c.days), c.num_units_pool), dtype=np.int8)
        for s in range(len(c.days)):
            rec, gt, meta = self.make_session(s)
            table[s, meta["unit_ids"]] = 1
            table[s, meta["unit_ids"][meta["detectable"]]] = 2
            sessions.append((rec, gt, meta))
            if verbose:
                print(f"session {s} (day {meta['day']:>3}): {len(meta['unit_ids'])} active, "
                      f"{meta['detectable'].sum()} detectable | rigid dy {meta['rigid_dy']:+6.1f} um, "
                      f"gradient {meta['gradient']:+.3f}, within-drift {meta['within_drift']['amplitude_um']:.0f} um "
                      f"({meta['within_drift']['mode']})")
            if save_folder is not None:
                self._save_session(Path(save_folder), s, rec, gt, meta, save_recordings, n_jobs)
        self.identity_table = table
        if save_folder is not None:
            self._save_global(Path(save_folder))
        return sessions, table

    def _save_session(self, folder, s, rec, gt, meta, save_recordings, n_jobs):
        sf = folder / f"session_{s:02d}"
        sf.mkdir(parents=True, exist_ok=True)
        gt.save(folder=sf / "gt_sorting", overwrite=True)
        if save_recordings:
            rec.save(folder=sf / "recording", format="binary", n_jobs=n_jobs,
                     chunk_duration="1s", overwrite=True)
        flat = {k: v for k, v in meta.items() if k not in ("unit_params", "within_drift")}
        flat.update({f"param_{k}": v for k, v in meta["unit_params"].items()})
        flat["unit_displacements"] = meta["within_drift"]["unit_displacements"]
        flat["displacement_sampling_frequency"] = meta["within_drift"]["sampling_frequency"]
        np.savez(sf / "meta.npz", **flat)

    def _save_global(self, folder):
        cfg = asdict(self.cfg)
        cfg = {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}
        (folder / "config.json").write_text(json.dumps(cfg, indent=2, default=float))
        np.savez(folder / "pool.npz", base_locations=self.base_locations, base_rates=self.base_rates,
                 birth_day=self.birth_day, death_day=self.death_day,
                 channel_locations=self.channel_locations, identity_table=self.identity_table,
                 days=np.array(self.cfg.days), rigid_dy=self.rigid_dy, rigid_dx=self.rigid_dx,
                 gradient=self.gradient)


# --------------------------------------------------------------------------
# Helpers for training / evaluation
# --------------------------------------------------------------------------
def spike_true_locations(sorting, meta):
    """GT 3D location of every spike = session location + within-session displacement at spike time.
    Returns (spike_vector, locations [n_spikes, 3])."""
    sv = sorting.to_spike_vector()
    d = meta["within_drift"]
    fs_disp = d["sampling_frequency"]
    t_idx = np.minimum((sv["sample_index"] / sorting.sampling_frequency * fs_disp).astype(int),
                       d["unit_displacements"].shape[0] - 1)
    loc = meta["unit_locations"][sv["unit_index"]].copy()
    loc[:, :2] += d["unit_displacements"][t_idx, sv["unit_index"], :]
    return sv, loc


def cross_session_matches(table, s1, s2, detectable_only=True):
    """GT matches between sessions s1 and s2: global ids present (and detectable) in both."""
    thr = 2 if detectable_only else 1
    return np.where((table[s1] >= thr) & (table[s2] >= thr))[0]


# --------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=300.0)
    ap.add_argument("--units", type=int, default=150)
    ap.add_argument("--days", type=str, default="0,1,2,4,7,14,28")
    ap.add_argument("--waveform-change", type=float, default=1.0)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--save", action="store_true", help="also write recordings to disk (large)")
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    cfg = SimConfig(duration_s=a.duration, num_units_pool=a.units,
                    days=[int(d) for d in a.days.split(",")],
                    waveform_change=a.waveform_change, seed=a.seed)
    sim = MultiSessionSimulator(cfg)
    sessions, table = sim.run(save_folder=a.out, save_recordings=a.save, n_jobs=a.n_jobs)

    print("\nidentity table: detectable units per session :", (table == 2).sum(1))
    for s in range(1, len(cfg.days)):
        m = cross_session_matches(table, 0, s)
        print(f"  day {cfg.days[0]} vs day {cfg.days[s]:>3}: {len(m)} GT matched neurons")
