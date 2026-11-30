"""
Spike extraction for real (or any) recordings: SpikeInterface recording + spike times -> spike cache folder.

The cache has the format the training and evaluation code reads (data.SpikeCache): one session folder with
noise-normalised superset snippets (20 samples before and 40 after the spike time, plus a 2-sample jitter margin,
all channels within 170 um of the peak channel), channel coordinates, the per-spike centre of mass (the origin of
the neuron-centred coordinates and the location block), and a bank of background-noise snippets for the noise
augmentation. Unlike data.cache_session (simulation, ground truth), nothing here needs labels: the peak channel is
found from the snippet itself, or taken from detected peaks.

    import spikeinterface.full as si, spikessl
    rec = si.bandpass_filter(si.read_spikeglx(path), 300, 6000)
    peaks = spikessl.detect(rec)                       # or your own spike times
    spikes = spikessl.extract(rec, peaks, "my_cache")
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def detect(recording, detect_threshold=5.0, exclude_sweep_ms=0.5, radius_um=50.0, n_jobs=8):
    """Threshold detection with SpikeInterface (locally exclusive peaks); returns the peak vector
    (fields sample_index, channel_index, amplitude, segment_index)."""
    from spikeinterface.core import get_noise_levels
    from spikeinterface.sortingcomponents.peak_detection import detect_peaks
    noise = get_noise_levels(recording, return_in_uV=False)
    kw = dict(noise_levels=noise, detect_threshold=detect_threshold, exclude_sweep_ms=exclude_sweep_ms,
              radius_um=radius_um)
    try:                                   # SpikeInterface >= 0.103: method_kwargs / job_kwargs
        return detect_peaks(recording, method="locally_exclusive", method_kwargs=kw,
                            job_kwargs=dict(n_jobs=n_jobs, progress_bar=False))
    except TypeError:                      # older SpikeInterface: flat keyword arguments
        return detect_peaks(recording, method="locally_exclusive", n_jobs=n_jobs, progress_bar=False, **kw)


def _as_frames(spikes):
    """Spike times as sample indices, plus peak channels if a SpikeInterface peak vector is given."""
    spikes = np.asarray(spikes)
    if spikes.dtype.names and "sample_index" in spikes.dtype.names:
        ch = spikes["channel_index"] if "channel_index" in spikes.dtype.names else None
        return spikes["sample_index"].astype(np.int64), ch
    return spikes.astype(np.int64), None


def extract(recording, spikes, out, labels=None, ms_before=0.67, ms_after=1.33, jitter=2, R_sup=170.0,
            max_spikes=None, noise_bank_size=2000, chunk_s=2.0, loc_radius_um=75.0, seed=0, n_jobs=1, verbose=True):
    """Cache the spikes of one recording.

    recording   SpikeInterface recording (filtered; one segment)
    spikes      spike times in samples, or a SpikeInterface peak vector (its channel_index is used as peak channel)
    out         output folder (created); returns a spikessl.SpikeSet on it
    labels      optional unit labels (e.g. ground truth), only used for evaluation
    max_spikes  optional cap on the number of spikes (random subset, kept in time order)
    """
    from spikeinterface.core import get_noise_levels
    from .api import SpikeSet
    from .data import localize_session

    out = Path(out)
    sess = out / "session_00"
    sess.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    fs = recording.get_sampling_frequency()
    nb, na = int(round(ms_before * fs / 1000)), int(round(ms_after * fs / 1000))
    pre, post = nb + jitter, na + 1 + jitter
    T_sup = pre + post
    locs = recording.get_channel_locations().astype(np.float32)
    n_chan, n_total = len(locs), recording.get_num_samples()
    d = np.linalg.norm(locs[:, None] - locs[None], axis=2)
    nbhd = [np.where(d[c] <= R_sup)[0] for c in range(n_chan)]
    C_max = max(len(n) for n in nbhd)
    noise_levels = get_noise_levels(recording, return_in_uV=False, seed=seed).astype(np.float32)

    frames, peak_given = _as_frames(spikes)
    lab = np.full(len(frames), -1, np.int32) if labels is None else np.asarray(labels, np.int32)
    keep = (frames >= pre) & (frames + post <= n_total)
    if max_spikes is not None and keep.sum() > max_spikes:
        idx = np.flatnonzero(keep)
        keep[:] = False
        keep[rng.choice(idx, max_spikes, replace=False)] = True
    order = np.argsort(frames[keep], kind="stable")
    frames, lab = frames[keep][order], lab[keep][order]
    peak_given = None if peak_given is None else np.asarray(peak_given)[keep][order]
    N = len(frames)
    if verbose:
        print(f"extracting {N} spikes, {n_chan} channels, C_max {C_max}", flush=True)

    wf = np.lib.format.open_memmap(sess / "wf.npy", "w+", np.float16, (N, T_sup, C_max))
    xy = np.zeros((N, C_max, 2), np.float32)
    chan_idx = np.full((N, C_max), -1, np.int32)
    n_ch = np.zeros(N, np.int16)
    peak_ch = np.zeros(N, np.int32)
    amp = np.zeros(N, np.float32)
    chunk, i = int(chunk_s * fs), 0
    for start in range(0, n_total, chunk):
        j = np.searchsorted(frames, min(start + chunk, n_total), side="left")
        if j == i:
            continue
        s0, s1 = max(frames[i] - pre, 0), min(frames[j - 1] + post, n_total)
        tr = recording.get_traces(start_frame=s0, end_frame=s1).astype(np.float32) / noise_levels
        for k in range(i, j):
            t = frames[k] - s0
            c = int(peak_given[k]) if peak_given is not None else int(np.argmax(np.abs(tr[t - 3:t + 4]).max(0)))
            nc = nbhd[c]
            wf[k, :, :len(nc)] = tr[t - pre:t + post, nc]
            xy[k, :len(nc)] = locs[nc] - locs[c]
            chan_idx[k, :len(nc)], n_ch[k], peak_ch[k] = nc, len(nc), c
            amp[k] = np.abs(tr[t - 3:t + 4, c]).max()
        i = j
    wf.flush()
    arrays = dict(xy=xy, chan_idx=chan_idx, n_ch=n_ch, peak_ch=peak_ch, amp=amp, frame=frames, global_id=lab,
                  gt_loc=np.zeros((N, 3), np.float32), peak_y=locs[peak_ch, 1].astype(np.float32))
    for k, v in arrays.items():
        np.save(sess / f"{k}.npy", v)

    # background-noise bank: snippets at random times; a channel is clean when no spike lies within R_sup of it
    py = arrays["peak_y"]
    bank = np.lib.format.open_memmap(sess / "noise_bank.npy", "w+", np.float16, (noise_bank_size, T_sup, n_chan))
    clean = np.ones((noise_bank_size, n_chan), bool)
    noise_frame = np.zeros(noise_bank_size, np.int64)
    # 1-s chunks spread evenly over the recording (about one every 5 s), so that any calibration window, however
    # short, has noise snippets of its own (training on [0, t) draws noise only from [0, t))
    L = int(fs)
    n_chunks = int(np.clip((n_total - L) / (5 * fs), 1, noise_bank_size))
    starts = np.linspace(0, max(n_total - L, 0), n_chunks).astype(np.int64)
    per_chunk, b = -(-noise_bank_size // n_chunks), 0
    for c0 in starts:
        if b >= noise_bank_size:
            break
        c0 = int(c0)
        tr = recording.get_traces(start_frame=c0, end_frame=c0 + L).astype(np.float32) / noise_levels
        for off in rng.integers(T_sup, L - 2 * T_sup, min(per_chunk, noise_bank_size - b)):
            t = c0 + int(off)
            bank[b], noise_frame[b] = tr[off:off + T_sup], t
            lo, hi = np.searchsorted(frames, [t - T_sup, t + 2 * T_sup])
            for y in py[lo:hi]:
                clean[b] &= np.abs(locs[:, 1] - y) > R_sup
            b += 1
    bank.flush()
    np.save(sess / "noise_clean.npy", clean)
    np.save(sess / "noise_frame.npy", noise_frame)
    np.save(sess / "noise_levels.npy", noise_levels)
    np.save(sess / "channel_locations.npy", locs)
    units = np.unique(lab[lab >= 0])
    info = dict(session=0, day=0.0, n_spikes=int(N), n_units=int(len(units)), T=nb + na + 1, T_sup=T_sup,
                jitter=jitter, C_max=int(C_max), R_sup=R_sup, fs=float(fs))
    (sess / "info.json").write_text(json.dumps(info, indent=2))
    info = localize_session(sess, radius_um=loc_radius_um, n_jobs=n_jobs)
    table = np.zeros((1, int(units.max()) + 1 if len(units) else 1), np.int8)
    if len(units):
        table[0, units] = 1
    np.save(out / "identity_table.npy", table)
    (out / "index.json").write_text(json.dumps(dict(sessions=[info]), indent=2))
    return SpikeSet(out)
