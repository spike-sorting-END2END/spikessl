"""
Kilosort4 on the stage-A drifting recording, scored two ways.

  1. Field standard: SpikeInterface GroundTruthComparison on the FULL recording
     (all GT spikes, delta 0.4 ms): per-unit accuracy, #units with accuracy >= 0.8.
  2. Same subset as our representation pipeline: the 20 000 evaluation spikes
     (stageA/raw/eval_spikes.npz). Each GT spike gets the label of the KS4 spike within
     +-0.4 ms on any KS4 unit (closest in time), otherwise -1 (missed = noise). Then coverage,
     ARI on non-noise, ARI with noise as a class and per-unit accuracy, exactly as in
     scripts/exp_fair_eval.py.
     Caveat: our pipeline gets GT spike times (no detection); KS4 has to detect them itself.

Run in the Kilosort venv (numpy 2, torch cu124):
  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 external/ks4-venv/bin/python scripts/baselines/run_kilosort4.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
RAW = ROOT / "stageA" / "raw"
OUT = ROOT / "stageA" / "sorters"


def unit_accuracy(y_true, y_pred):                  # copy of evaluate.unit_accuracy (no torch deps)
    from scipy.optimize import linear_sum_assignment
    gt_units = np.unique(y_true)
    cl = np.unique(y_pred[y_pred >= 0])
    if len(cl) == 0:
        return np.zeros(len(gt_units))
    gi = {g: i for i, g in enumerate(gt_units)}; ci = {c: j for j, c in enumerate(cl)}
    C = np.zeros((len(gt_units), len(cl)))
    for t, p in zip(y_true, y_pred):
        if p >= 0:
            C[gi[t], ci[p]] += 1
    n_gt = np.array([(y_true == g).sum() for g in gt_units]); n_cl = np.array([(y_pred == c).sum() for c in cl])
    r, c = linear_sum_assignment(-C)
    acc = np.zeros(len(gt_units)); acc[r] = C[r, c] / (n_gt[r] + n_cl[c] - C[r, c])
    return acc


def main(sorter="kilosort4"):
    import spikeinterface.full as si
    from sklearn.metrics import adjusted_rand_score
    rec = si.load(RAW / "drifting_rec")
    g = np.load(RAW / "gt_drifting.npz")
    fs = float(g["fs"])
    gt = si.NumpySorting.from_samples_and_labels(g["sample_index"], g["unit_id"], fs)

    folder = OUT / sorter
    if (folder / "sorter_output").exists() or (folder / "spikeinterface_log.json").exists():
        sorting = si.read_sorter_folder(folder)
    else:
        sorting = si.run_sorter(sorter, rec, folder=folder, remove_existing_folder=True, verbose=True)
    print(f"{sorter}: {len(sorting.unit_ids)} units")

    # 1. field-standard comparison on the full recording
    cmp = si.compare_sorter_to_ground_truth(gt, sorting, exhaustive_gt=True, delta_time=0.4)
    perf = cmp.get_performance()
    full = dict(n_units_sorted=int(len(sorting.unit_ids)),
                units_acc_ge80=int((perf["accuracy"] >= 0.8).sum()),
                accuracy_mean=float(perf["accuracy"].mean()),
                recall_mean=float(perf["recall"].mean()), precision_mean=float(perf["precision"].mean()),
                well_detected=len(cmp.get_well_detected_units(0.8)),
                false_positive_units=len(cmp.get_false_positive_units()),
                redundant=len(cmp.get_redundant_units()), overmerged=len(cmp.get_overmerged_units()))
    print("full recording:", full)

    # 1b. same comparison, reported on the DETECTABLE units only: those that pass the local
    #     5-sigma detection of the representation pipeline (units present in the cache). Matching
    #     still uses all GT units, so sorted units of undetectable GT units are not false positives.
    cache_dir = ROOT / "stageA" / "drifting" / "session_00"
    gid, amp = np.load(cache_dir / "global_id.npy"), np.load(cache_dir / "amp.npy")
    det_units = np.unique(gid)
    p = perf.loc[[u for u in perf.index if u in set(det_units.tolist())]]
    unit_amp = np.array([np.median(amp[gid == u]) for u in p.index])
    acc = p["accuracy"].to_numpy(float)
    bins = [(5, 8), (8, 12), (12, 20), (20, 40), (40, np.inf)]
    detectable = dict(n_units=int(len(p)), units_acc_ge80=int((acc >= 0.8).sum()),
                      accuracy_mean=float(acc.mean()), recall_mean=float(p["recall"].mean()),
                      precision_mean=float(p["precision"].mean()),
                      by_amplitude=[dict(amp_lo=lo, amp_hi=hi, n=int(((unit_amp >= lo) & (unit_amp < hi)).sum()),
                                         acc_mean=float(acc[(unit_amp >= lo) & (unit_amp < hi)].mean())
                                         if ((unit_amp >= lo) & (unit_amp < hi)).any() else None,
                                         acc_ge80=int((acc[(unit_amp >= lo) & (unit_amp < hi)] >= 0.8).sum()))
                                    for lo, hi in bins])
    undetectable = sorted(set(perf.index.tolist()) - set(det_units.tolist()))
    detectable["undetectable_gt_units"] = [int(u) for u in undetectable]
    detectable["undetectable_acc_ge80"] = int((perf.loc[undetectable, "accuracy"] >= 0.8).sum()) if undetectable else 0
    print("detectable units:", {k: v for k, v in detectable.items() if k != "by_amplitude"})
    for b in detectable["by_amplitude"]:
        print("   ", b)
    full["detectable"] = detectable

    if not (RAW / "eval_spikes.npz").exists():       # subset scoring needs the (fixed) eval snippets
        (OUT / f"{sorter}_scores.json").write_text(json.dumps(dict(full=full), indent=2))
        return
    # 2. the same 20k evaluation spikes as the representation pipeline
    ev = np.load(RAW / "eval_spikes.npz")
    y = ev["unit"]; frames = ev["frame"]
    sv = sorting.to_spike_vector()
    sf = sv["sample_index"].astype(np.int64); su = np.asarray(sorting.unit_ids)[sv["unit_index"]]
    o = np.argsort(sf); sf, su = sf[o], su[o]
    _, su = np.unique(su, return_inverse=True)
    tol = int(round(0.4e-3 * fs))
    j = np.searchsorted(sf, frames)
    lab = np.full(len(frames), -1)
    for k, f in enumerate(frames):
        best = None
        for jj in (j[k] - 1, j[k]):
            if 0 <= jj < len(sf) and abs(sf[jj] - f) <= tol and (best is None or abs(sf[jj] - f) < abs(sf[best] - f)):
                best = jj
        if best is not None:
            lab[k] = su[best]
    m = lab >= 0
    acc = unit_accuracy(y, lab)
    subset = dict(coverage=float(m.mean()), n_clusters=int(len(np.unique(lab[m]))),
                  ari_nonnoise=float(adjusted_rand_score(y[m], lab[m])), ari_all=float(adjusted_rand_score(y, lab)),
                  acc_mean=float(acc.mean()), units_ge80=int((acc >= 0.8).sum()))
    print("eval subset:", subset)
    (OUT / f"{sorter}_scores.json").write_text(json.dumps(dict(full=full, eval_subset=subset), indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
