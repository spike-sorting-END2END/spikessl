"""
Feature + clustering stages of established sorters, given the ground-truth spike times.

The same 20,000 evaluation spikes of the simulated drifting recording as paper Table 3 (frames from the spike
cache, identical to stageA/raw/eval_spikes.npz). Detection is replaced by these times; every other step of the
sorter runs with its default parameters (versions: mountainsort5 0.5.10, herdingspikes 0.4.6, SpikeInterface
0.105 spykingcircus2). Template matching is not run: each given spike gets the label of its clustering stage.

  ms5   MountainSort 5, scheme 1 (Magland): bandpass 300-6000 Hz + whitening (the MS5 recommendation);
        snippets 20+20 samples on all channels, PCA 3 per channel, isosplit6 subdivision, template alignment,
        re-clustering. detect_spikes is replaced by the given times (channel = cache peak channel) and duplicate
        removal by the identity.
  sc2   SpyKING CIRCUS 2 (SpikeInterface): bessel 150-7000 Hz, CMR, local whitening, DREDge-fast motion
        correction, then iterative-hdbscan clustering of the given peaks (SVD features, template cleaning).
        Peaks whose cluster is cleaned away get label -1 (noise).
  hs2   HerdingSpikes 2 (Hilgen et al. 2017): bandpass 300-6000 Hz + median CMR; peak-channel cut-out
        0.3 + 1.8 ms; location = centre of mass (cache loc_com; HS2 has no drift correction); ShapePCA
        (2 components, whitened) and CombinedClustering (mean shift on [x, y, 4.5 * PCs], bandwidth 4,
        bin seeding, min_bin_freq 4).
  hs2reg  as hs2, with the drift-registered centre of mass used by our location block.

  env -u LD_LIBRARY_PATH .venv/bin/python scripts/baselines/sorters_given_times.py {ms5|sc2|hs2|hs2reg|ks4|ks4first|ks4_ds1|ks4first_ds1}
Output: stageA/analysis/sorters_given_times.json  {method: metrics of precision_recall.scores + ari, seconds}
"""
import fcntl
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts"):
    sys.path.insert(0, str(p))
OUT = ROOT / "stageA" / "analysis" / "sorters_given_times.json"
JOB = dict(n_jobs=16, chunk_duration="1s", progress_bar=False)


def given_spikes():
    from spike_dataset import SpikeCache
    ev = np.load(ROOT / "stageA" / "raw" / "eval_spikes.npz")
    cache = SpikeCache(ROOT / "stageA" / "drifting")
    sc = cache.sessions[cache.session_ids[0]]
    idx = ev["index"]
    assert np.array_equal(np.asarray(sc.frame)[idx], ev["frame"])
    return dict(frame=ev["frame"].astype(np.int64), y=ev["unit"].astype(np.int64),
                ch=np.asarray(sc.peak_ch)[idx].astype(np.int64), com=np.asarray(sc.loc_com, np.float64)[idx])


def recording():
    import spikeinterface.full as si
    return si.load(ROOT / "stageA" / "raw" / "drifting_rec")


def run_ms5(g):
    import spikeinterface.preprocessing as spre
    import mountainsort5 as ms5
    import mountainsort5.schemes.sorting_scheme1 as s1
    rec = spre.whiten(spre.bandpass_filter(recording(), freq_min=300, freq_max=6000, dtype="float32"), dtype="float32")
    o = np.argsort(g["frame"], kind="stable")
    s1.detect_spikes = lambda **kw: (g["frame"][o].copy(), g["ch"][o].copy())
    s1.remove_duplicate_times = lambda t, c: (t, c)
    seen = []
    orig = s1.isosplit6_subdivision_method
    s1.isosplit6_subdivision_method = lambda **kw: seen.append(orig(**kw)) or seen[-1]
    ms5.sorting_scheme1(rec, sorting_parameters=ms5.Scheme1SortingParameters())
    lab = np.empty(len(o), np.int64)
    lab[o] = seen[-1]                                  # labels of the last clustering, in given-time order
    return lab


def run_sc2(g):
    from spikeinterface.preprocessing import bandpass_filter, common_reference, whiten, correct_motion
    from spikeinterface.core import get_noise_levels
    from spikeinterface.sortingcomponents.clustering import find_clusters_from_peaks
    from spikeinterface.sorters.internal.spyking_circus2 import Spykingcircus2Sorter
    P = Spykingcircus2Sorter._default_params
    r = bandpass_filter(recording(), **P["filtering"], dtype="float32")
    r = common_reference(r)
    r = whiten(r, **P["whitening"], dtype="float32", seed=P["seed"])
    nl = get_noise_levels(r, return_in_uV=False, random_slices_kwargs={"seed": P["seed"]}, **JOB)
    r = correct_motion(r, **P["motion_correction"], detect_kwargs={"noise_levels": nl}, **JOB)
    r = r.save_to_memory(**JOB)
    nl = get_noise_levels(r, return_in_uV=False, random_slices_kwargs={"seed": P["seed"]}, **JOB)
    o = np.argsort(g["frame"], kind="stable")
    peaks = np.zeros(len(o), dtype=[("sample_index", "int64"), ("channel_index", "int64"),
                                    ("amplitude", "float64"), ("segment_index", "int64")])
    peaks["sample_index"], peaks["channel_index"] = g["frame"][o], g["ch"][o]
    tr = r.get_traces()
    peaks["amplitude"] = tr[peaks["sample_index"], peaks["channel_index"]]
    del tr
    clean = dict(P["cleaning"], remove_empty=True)
    kw = dict(verbose=True, seed=P["seed"], peaks_svd=P["general"], clean_templates=clean, noise_levels=nl)
    _, pl = find_clusters_from_peaks(r, peaks, method=P["clustering"]["method"], method_kwargs=kw,
                                     extra_outputs=False, verbose=True, job_kwargs=JOB)
    lab = np.empty(len(o), np.int64)
    lab[o] = np.asarray(pl)
    return lab


def run_hs2reg(g):
    """HS2 with the drift-registered centre of mass that our location block uses (exp_loc_features.estimate_drift)."""
    from spike_dataset import SpikeCache
    from exp_loc_features import estimate_drift
    cache = SpikeCache(ROOT / "stageA" / "drifting")
    sc = cache.sessions[cache.session_ids[0]]
    com = np.asarray(sc.loc_com, np.float64).copy()
    com[:, 1] -= estimate_drift(com[:, 1], np.asarray(sc.amp), np.asarray(sc.frame))
    idx = np.load(ROOT / "stageA" / "raw" / "eval_spikes.npz")["index"]
    return run_hs2(dict(g, com=com[idx]))


def run_hs2(g):
    import pandas as pd
    import spikeinterface.preprocessing as spre
    import herdingspikes as hs
    r = spre.common_reference(spre.bandpass_filter(recording(), freq_min=300, freq_max=6000, dtype="float32"),
                              operator="median")
    fs = r.get_sampling_frequency()
    left, right = int(round(0.3e-3 * fs)), int(round(1.8e-3 * fs))
    tr = r.get_traces()
    t = g["frame"]
    win = t[:, None] + np.arange(-left, right)[None, :]
    shapes = tr[win, g["ch"][:, None]]                 # n x cut-out, peak channel
    del tr
    df = pd.DataFrame({"Shape": list(shapes), "ch": g["ch"], "t": t, "Amplitude": -shapes[:, left],
                       "x": g["com"][:, 0], "y": g["com"][:, 1]})
    P = __import__("spikeinterface.sorters.external.herdingspikes", fromlist=["x"]).HerdingspikesSorter._default_params
    C = hs.HSClustering(df)
    C.ShapePCA(pca_ncomponents=P["pca_ncomponents"], pca_whiten=P["pca_whiten"])
    C.CombinedClustering(alpha=P["clustering_alpha"], cluster_subset=P["clustering_subset"],
                         bandwidth=P["clustering_bandwidth"], bin_seeding=P["clustering_bin_seeding"],
                         min_bin_freq=P["clustering_min_bin_freq"], n_jobs=16)
    return C.spikes["cl"].to_numpy(np.int64)


def main(method):
    from sklearn.metrics import adjusted_rand_score
    from precision_recall import scores
    g = given_spikes()
    t0 = time.time()
    if method.startswith("ks4"):            # computed in the Kilosort venv (ks4_given_times.py)
        lab = np.load(ROOT / "stageA" / "sorters" / f"labels_given_{method}.npy")
    else:
        lab = {"ms5": run_ms5, "sc2": run_sc2, "hs2": run_hs2, "hs2reg": run_hs2reg}[method](g)
    sec = time.time() - t0
    r = scores(g["y"], lab)
    m = lab >= 0
    r.update(ari=float(adjusted_rand_score(g["y"], lab)),
             ari_nonnoise=float(adjusted_rand_score(g["y"][m], lab[m])) if m.any() else 0.0, seconds=sec)
    if not method.startswith("ks4"):
        np.save(ROOT / "stageA" / "sorters" / f"labels_given_{method}.npy", lab)
    with open(OUT.with_suffix(".lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        allr = json.loads(OUT.read_text()) if OUT.exists() else {}
        allr[method] = r
        OUT.write_text(json.dumps(allr, indent=1))
    print(method, {k: v for k, v in r.items() if k != "unit_acc"})


if __name__ == "__main__":
    main(sys.argv[1])
