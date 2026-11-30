"""
Stage A: single session — denoising + within-session drift.

  python stage_a.py --root stageA --origins peak com mono --seeds 0 1

1. Data      one generate_drifting_recording() call -> a STATIC and a DRIFTING recording with
             identical units and spike trains; each is cached (spike_dataset.cache_session,
             which also adds per-spike COM / monopolar locations).
2. Location  peak channel vs COM vs monopolar, compared with GT (localization check)
3. Train     DINO on the DRIFTING session (first 80% of time), once per origin x seed
               origin  peak | com | mono   coordinate origin of the encoder input; it also fixes
                                           the augmentation frame (spike_dataset.frame_for)
4. Evaluate  PCA / PCA+loc / emb / emb+loc on static and drifting:
             kNN, cross-time kNN, HDBSCAN, oracle-K GMM; drift robustness = drifting - static
5. Summary   one JSON per run + a table over runs, averaged over seeds, with the final DINO
             collapse diagnostics (effective prototypes, KL, embedding effective rank)

--tag NAME + DINO options (--tau-t, --tau-t-start, --tau-t-warmup, --center-momentum) train a
variant into runs/<method>_<origin>_<frame>_s<seed>_<NAME> without touching other runs.

Runs are independent: start several processes (e.g. one per GPU) with different --origins /
--seeds, then `--summary-only` collects every finished run under ROOT/runs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------
# 1. data
# --------------------------------------------------------------------------
def _write_index(folder, info, n_units):
    folder = Path(folder)
    ids = np.unique(np.load(folder / "session_00" / "global_id.npy"))
    table = np.zeros((1, n_units), np.int8)
    table[0, ids] = 1
    np.save(folder / "identity_table.npy", table)
    (folder / "index.json").write_text(json.dumps(dict(sessions=[info]), indent=2))


def build_stage_a_data(root, num_units=100, duration=600.0, drift_um=40.0, seed=0,
                       max_spikes_per_unit=500, n_jobs=8):
    from spikeinterface.generation import generate_drifting_recording
    from spike_dataset import cache_session

    root = Path(root)
    if (root / "drifting" / "index.json").exists() and (root / "static" / "index.json").exists():
        print("stage A data already cached")
        return
    rec_static, rec_drift, gt, extra = generate_drifting_recording(
        num_units=num_units, duration=duration, probe_name="Neuropixels1-128", seed=seed,
        generate_displacement_vector_kwargs=dict(
            displacement_sampling_frequency=5.0, drift_start_um=[0, drift_um / 2],
            drift_stop_um=[0, -drift_um / 2], drift_step_um=1,
            motion_list=[dict(drift_mode="zigzag", non_rigid_gradient=None,
                              t_start_drift=min(60.0, duration / 4), t_end_drift=None,
                              period_s=min(200.0, duration / 2))]),
        extra_outputs=True)
    disp = extra["unit_displacements"]
    for name, rec, d in [("static", rec_static, np.zeros_like(disp)), ("drifting", rec_drift, disp)]:
        meta = dict(session=0, day=0, unit_locations=extra["unit_locations"],
                    within_drift=dict(unit_displacements=d,
                                      sampling_frequency=extra["displacement_sampling_frequency"]))
        print(f"caching {name} ...")
        info = cache_session(rec, gt, meta, root / name / "session_00", seed=seed,
                             max_spikes_per_unit=max_spikes_per_unit, n_jobs=n_jobs)
        _write_index(root / name, info, num_units)


# --------------------------------------------------------------------------
# 2. localization check
# --------------------------------------------------------------------------
def localization_report(root):
    from spike_dataset import SpikeCache
    out = {}
    for name in ("static", "drifting"):
        sc = SpikeCache(Path(root) / name).sessions[0]
        gt = np.asarray(sc.gt_loc)
        r = {}
        for k in ("peak", "com", "mono"):
            e = sc.abs_location(k) - gt[:, :2]
            r[f"{k}_xy"] = float(np.median(np.linalg.norm(e, axis=1)))
            r[f"{k}_y"] = float(np.median(np.abs(e[:, 1])))
        z = np.asarray(sc.loc_mono)[:, 2]
        r["mono_z"] = float(np.nanmedian(np.abs(z - gt[:, 2])))
        out[name] = r
        print(f"  {name:9s} median error (um): " + "  ".join(f"{k} {v:.1f}" for k, v in r.items()))
    return out


# --------------------------------------------------------------------------
# 3-4. train + evaluate one run
# --------------------------------------------------------------------------
def run_name(method, origin, seed, tag=""):
    from spike_dataset import frame_for
    return f"{method}_{origin}_{frame_for(origin)}_s{seed}" + (f"_{tag}" if tag else "")


def run_one(root, origin, seed, epochs, batch_size, workers, device, method="dino",
            retrain=False, tag="", train_kwargs=None):
    import torch
    from spike_dataset import SpikeCache
    from train import train, load_encoder
    from evaluate import evaluate_condition, print_table

    root = Path(root)
    run_dir = root / "runs" / run_name(method, origin, seed, tag)
    res_file = run_dir / "stage_a_results.json"
    if res_file.exists() and not retrain:
        print(f"{run_dir.name}: already evaluated")
        return json.loads(res_file.read_text())
    ckpt = run_dir / "encoder.pt"
    if retrain or not ckpt.exists():
        train(root / "drifting", run_dir, method=method, origin=origin, epochs=epochs,
              batch_size=batch_size, num_workers=workers, device=device, seed=seed,
              **(train_kwargs or {}))
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    enc, _ = load_encoder(ckpt, device)

    results = {}
    for cond in ("static", "drifting"):
        print(f"\n[{run_dir.name}] evaluating on {cond}")
        results[cond] = evaluate_condition(SpikeCache(root / cond), enc, origin=origin, device=device)
    print_table(results)
    res_file.write_text(json.dumps(results, indent=2, default=float))
    return results


# --------------------------------------------------------------------------
# 5. summary over runs
# --------------------------------------------------------------------------
def summarize(root, method="dino"):
    """Mean (± spread over seeds) of every finished run, grouped by origin and tag."""
    from spike_dataset import frame_for
    keys = ["knn", "knn_xtime", "hdbscan_acc", "gmm_acc"]
    groups, diag = {}, {}
    for f in sorted((Path(root) / "runs").glob(f"{method}_*_s*/stage_a_results.json")):
        parts = f.parent.name.split("_")
        origin, frame, tag = parts[1], parts[2], "_".join(parts[4:]) or "base"
        if frame != frame_for(origin):                  # runs of a removed augmentation
            continue
        groups.setdefault((origin, tag), []).append(json.loads(f.read_text()))
        h = f.parent / "history.json"
        if h.exists():
            last = json.loads(h.read_text())[-1]
            diag.setdefault((origin, tag), []).append(
                [last.get("proto_perplexity", np.nan), last.get("teacher_entropy", np.nan),
                 last["loss"] - last.get("teacher_entropy", np.nan), last.get("eff_rank", np.nan)])
    if not groups:
        print("no finished runs")
        return {}

    rows = []
    # PCA baselines do not depend on the run (only on the origin's location estimate for +loc)
    for (origin, tag), res in groups.items():
        for cond in ("static", "drifting"):
            for feat in ("pca", "pca+loc", "emb", "emb+loc"):
                if feat.startswith("pca") and tag != "base" and (origin, "base") in groups:
                    continue                            # PCA does not depend on the DINO variant
                vals = np.array([[float(r[cond][feat][k]) for k in keys] for r in res])
                label = tag if feat.startswith("emb") else "-"
                rows.append((feat, origin, label, cond, vals.mean(0), vals.std(0), len(res)))

    print(f"\n================ Stage A summary ({method}) ================")
    print(f"{'features':9s} {'origin':6s} {'variant':9s} {'condition':9s} {'n':>2s} "
          + " ".join(f"{k:>16s}" for k in keys))
    order = {"pca": 0, "pca+loc": 1, "emb": 2, "emb+loc": 3}
    for feat, origin, label, cond, m, sd, n in sorted(rows, key=lambda r: (order[r[0]], r[1], r[2], r[3] != "static")):
        cells = " ".join(f"{a:9.3f} ±{b:5.3f}" if n > 1 else f"{a:16.3f}" for a, b in zip(m, sd))
        print(f"{feat:9s} {origin:6s} {label:9s} {cond:9s} {n:2d} {cells}")
    print(f"\nfinal-epoch DINO diagnostics (mean over seeds; logK = 5.55, embedding dim 128)")
    print(f"{'origin':6s} {'variant':9s} {'eff protos':>10s} {'teacher H':>9s} {'KL':>6s} {'eff rank':>8s}")
    for (origin, tag), v in sorted(diag.items()):
        m = np.nanmean(np.array(v, float), 0)
        print(f"{origin:6s} {tag:9s} {m[0]:10.1f} {m[1]:9.3f} {m[2]:6.3f} {m[3]:8.1f}")
    summary = [dict(features=r[0], origin=r[1], variant=r[2], condition=r[3], n_seeds=r[6],
                    **{k: float(v) for k, v in zip(keys, r[4])},
                    **{f"{k}_std": float(v) for k, v in zip(keys, r[5])}) for r in rows]
    (Path(root) / f"summary_{method}.json").write_text(json.dumps(summary, indent=2))
    return summary


# augmentation x objective test and leave-one-out (view_kwargs for spike_views.SpikeViewGenerator;
# `weak` overrides the global-view augmentation WEAK, `strong` the local-view STRONG)
_NOPOS = dict(drift=0.0, origin_noise=0.0)
# CEED (external/CEED/data_aug): collide p 0.4, amp jitter 0.9-1.1, temporal jitter +-2 samples, smart noise
# scale up to 1, channel-window shift (= our local-view offset); the same augmentation on every view
_CEED = dict(drift=0.0, origin_noise=0.0, noise=(0.0, 1.0), amp=0.10, jitter=2, p_collision=0.4)
AUG_SETS = {"nopos": dict(weak=_NOPOS, strong=_NOPOS), "ceed": dict(weak=_CEED, strong=_CEED)}
AUG_DROP = {
    "drift": dict(weak=dict(drift=0.0), strong=dict(drift=0.0)),
    "originnoise": dict(weak=dict(origin_noise=0.0), strong=dict(origin_noise=0.0)),
    "noise": dict(weak=dict(noise=(0.0, 0.0)), strong=dict(noise=(0.0, 0.0))),
    "amp": dict(weak=dict(amp=0.0), strong=dict(amp=0.0)),
    "jitter": dict(weak=dict(jitter=0), strong=dict(jitter=0)),
    "collision": dict(weak=dict(p_collision=0.0), strong=dict(p_collision=0.0)),
    "cropoffset": dict(local_center_range=0.0),      # local views centred on the origin (no spatial crop)
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="stageA")
    ap.add_argument("--units", type=int, default=100)
    ap.add_argument("--duration", type=float, default=600.0)
    ap.add_argument("--drift-um", type=float, default=40.0)
    ap.add_argument("--origins", nargs="+", default=["peak", "com", "mono"],
                    choices=["peak", "com", "mono"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--method", default="dino", choices=["dino", "dino-sk", "dinov2", "simclr", "dcl", "vicreg", "lejepa",
                                                         "mocov3", "simclr-oracle", "localejepa", "nat",
                                                         "fpr-sphere"])
    ap.add_argument("--nat-targets", type=int, default=0, help="nat: number of targets (0 = one per spike)")
    ap.add_argument("--loca-k", type=int, default=4, help="localejepa: number of K-means neighbourhoods per batch")
    ap.add_argument("--tau-moco", type=float, default=0.2, help="mocov3 temperature")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n-jobs", type=int, default=8, help="processes for per-spike localization")
    ap.add_argument("--device", default=None)
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--data-only", action="store_true", help="build + localize the data, then stop")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--tag", default="", help="variant name appended to the run folders")
    ap.add_argument("--tau-t", type=float, default=0.04)
    ap.add_argument("--tau-t-start", type=float, default=None)
    ap.add_argument("--tau-t-warmup", type=int, default=0)
    ap.add_argument("--center-momentum", type=float, default=0.9)
    ap.add_argument("--tau", type=float, default=0.1, help="simclr / dcl temperature")
    ap.add_argument("--tau-plus", type=float, default=0.01, help="dcl: expected same-unit fraction")
    ap.add_argument("--lamb", type=float, default=0.05, help="lejepa: SIGReg weight")
    ap.add_argument("--sigreg-on", default="proj", choices=["proj", "emb"])
    ap.add_argument("--proj-dim", type=int, default=None, help="projector output (non-DINO methods)")
    ap.add_argument("--no-projector", action="store_true", help="vicreg / lejepa: no projector, every loss term on h")
    ap.add_argument("--inv-on", default="proj", choices=["proj", "emb"],
                    help="vicreg / lejepa: invariance term on z (proj) or on the encoder output h (emb)")
    ap.add_argument("--reg-on", default="proj", choices=["proj", "emb"],
                    help="vicreg: variance / covariance terms on z or h; lejepa: same as --sigreg-on")
    ap.add_argument("--aug-weak", action="store_true",
                    help="weaker local views: 70 um / 16 channels (instead of 40 um / 10) and drift 15 um, "
                         "origin noise 4 um (instead of 40 / 8)")
    ap.add_argument("--aug-local-large", action="store_true",
                    help="2x2 ablation, factor B only: local views 70 um / 16 channels (augmentation strength unchanged)")
    ap.add_argument("--aug-mild", action="store_true",
                    help="2x2 ablation, factor A only: local-view drift 15 um, origin noise 4 um (view size unchanged)")
    ap.add_argument("--aug-set", default=None, choices=["nopos", "ceed"],
                    help="augmentation x objective test (docs/notes/aaai-neuroai-workshop.md): nopos = default "
                         "minus the position augmentations (drift 0, origin noise 0, global and local views); "
                         "ceed = nopos with CEED's waveform augmentation strengths on all views")
    ap.add_argument("--aug-drop", default=None, choices=list(AUG_DROP),
                    help="leave-one-out: remove one augmentation from global and local views")
    ap.add_argument("--no-coords", action="store_true",
                    help="encoder without channel-coordinate input (use_coords=False, as CEED); removes the "
                         "coordinate-fingerprint shortcut that appears without position augmentation")
    ap.add_argument("--warmup-epochs", type=float, default=None,
                    help="learning-rate warm-up in epochs (default 2; short budgets in the learning-curve runs "
                         "of plan 2026-11-22 use min(2, 0.2 x epochs))")
    a = ap.parse_args()
    train_kwargs = dict(tau_t=a.tau_t, tau_t_start=a.tau_t_start, tau_t_warmup_epochs=a.tau_t_warmup,
                        center_momentum=a.center_momentum, tau=a.tau, tau_plus=a.tau_plus,
                        lamb=a.lamb, sigreg_on=a.sigreg_on, proj_dim=a.proj_dim,
                        no_projector=a.no_projector, tau_moco=a.tau_moco, loca_k=a.loca_k)
    if a.method == "nat":
        train_kwargs["nat_targets"] = a.nat_targets
    train_kwargs.update(inv_on=a.inv_on, reg_on=a.reg_on)
    if a.warmup_epochs is not None:
        train_kwargs["warmup_epochs"] = a.warmup_epochs
    if a.method == "lejepa" and a.reg_on == "emb":
        train_kwargs["sigreg_on"] = "emb"
    if a.no_coords:
        train_kwargs["encoder_kwargs"] = dict(use_coords=False)
    if a.aug_set or a.aug_drop:
        assert not (a.aug_set and a.aug_drop) and not (a.aug_weak or a.aug_local_large or a.aug_mild)
        vk = dict(AUG_SETS[a.aug_set]) if a.aug_set else dict(AUG_DROP[a.aug_drop])
        train_kwargs["view_kwargs"] = {k: (dict(v) if isinstance(v, dict) else v) for k, v in vk.items()}
    elif a.aug_weak:
        train_kwargs["view_kwargs"] = dict(R_local=70.0, C_local=16, strong=dict(drift=15.0, origin_noise=4.0))
    elif a.aug_local_large or a.aug_mild:
        vk = {}
        if a.aug_local_large:
            vk.update(R_local=70.0, C_local=16)
        if a.aug_mild:
            vk["strong"] = dict(drift=15.0, origin_noise=4.0)
        train_kwargs["view_kwargs"] = vk

    if not a.summary_only:
        build_stage_a_data(a.root, a.units, a.duration, a.drift_um, n_jobs=a.n_jobs)
        print("\nlocalization check (vs GT):")
        loc = localization_report(a.root)
        (Path(a.root) / "localization.json").write_text(json.dumps(loc, indent=2))
        if a.data_only:
            raise SystemExit
        for seed in a.seeds:
            for origin in a.origins:
                run_one(a.root, origin, seed, a.epochs, a.batch_size, a.workers, a.device,
                        a.method, a.retrain, a.tag, train_kwargs)
    summarize(a.root, a.method)
