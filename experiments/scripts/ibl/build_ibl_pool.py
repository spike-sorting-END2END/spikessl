"""
Real-data pretraining pool for experiment II (docs/notes/2026-11-22_plan.md, (c) II): IBL insertions other than
the two CEED target recordings, converted into the CEED IBL benchmark's spike format and then into SpikeCache.

Targets (identified 2026-11-25 by the peak-channel histogram of CEED's dy009/dy016 unit ids against the original
pykilosort clusters.channels; correlation 0.95 / 0.89, all other insertions <= 0.46):
  labels 0-199    DY_009 2020-02-27 probe00  pid febb430e-2d50-4f83-87a0-b5ffbb9a4943   (repeated site)
  labels 200-399  DY_016 2020-09-12 probe00  pid dab512bd-a02d-4c1f-8dbc-9155a163efc0   (repeated site)

Source per insertion: the public IBL waveform subsample (pykilosort, revision 2024-05-06; no raw data):
waveforms.traces [clusters, 256 spikes, 40 channels, 128 samples] in volts, destriped, trough at sample 42
(the same alignment as CEED's 121-sample windows); waveforms.table (sample, cluster, peak_channel);
waveforms.channels (40 absolute channels per spike, < 0 off the probe); channels.localCoordinates.
Conversion, matching CEED's benchmark:
  * 21 channels peak - 10 .. peak + 10 (absolute channel numbers, -1 off the probe), samples 0..120;
  * per-channel noise normalisation: robust std (MAD / 0.6745) of samples 0..19 over all spikes on that channel;
  * units: clusters with >= 200 complete spikes and template trough >= 2.5 noise std on the peak channel (~ the 5th percentile of CEED's units)
    (CEED's 200 units per recording were not restricted to the 'good' label); 200 spikes per unit kept.
Steps (two interpreters: ONE needs .venv_ibl, the cache needs the project .venv):
  .venv_ibl/bin/python scripts/ibl/build_ibl_pool.py fetch <pid> ...      download + convert -> stageA/ibl_pool/raw/<pid8>.npz
  env -u LD_LIBRARY_PATH .venv/bin/python scripts/ibl/build_ibl_pool.py cache <name> <pid8> ...
                                                                           SpikeCache stageA/ibl_pool/<name>/, one session per insertion
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "stageA" / "ibl_pool" / "raw"
ONE_CACHE = ROOT / "external" / "ibl_one_cache"
REV = "2024-05-06"
N_SPK, HALF, T_LEN, MIN_SNR = 200, 10, 121, 2.5


def fetch(pid):
    import pandas as pd
    from one.api import ONE
    one = ONE(base_url="https://openalyx.internationalbrainlab.org", username="intbrainlab", password="international",
              silent=True, cache_dir=str(ONE_CACHE))
    out = RAW / f"{pid[:8]}.npz"
    if out.exists():
        print(pid[:8], "exists"); return
    eid, pname = one.pid2eid(pid)
    coll = f"alf/{pname}/pykilosort"
    get = lambda d: one.load_dataset(eid, d, collection=coll, revision=REV, download_only=True)
    paths = {d: get(d) for d in ("waveforms.traces.npy", "waveforms.table.pqt", "waveforms.channels.npz",
                                 "channels.localCoordinates.npy", "channels.brainLocationIds_ccf_2017.npy",
                                 "clusters.metrics.pqt")}
    tr = np.load(paths["waveforms.traces.npy"], mmap_mode="r")            # [K, 256, 40, 128]
    tab = pd.read_parquet(paths["waveforms.table.pqt"])
    chs = np.load(paths["waveforms.channels.npz"])["channels"].astype(int).reshape(tr.shape[0], tr.shape[1], 40)
    locs = np.load(paths["channels.localCoordinates.npy"]).astype(np.float32)
    regions = np.load(paths["channels.brainLocationIds_ccf_2017.npy"])
    K = tr.shape[0]
    clu = tab["cluster"].to_numpy().reshape(K, tr.shape[1])[:, 0].astype(int)
    pkc = tab["peak_channel"].to_numpy().reshape(K, tr.shape[1])[:, 0].astype(int)
    # per-channel noise: robust std of the pre-spike baseline over all spikes on that channel
    acc = [[] for _ in range(384)]
    for k in range(0, K, 50):
        x = np.asarray(tr[k:k + 50, :64, :, :20], np.float32)            # first 64 spikes per cluster suffice
        c = chs[k:k + 50, :64]
        for ch in range(384):
            v = x[c == ch]
            if len(v):
                acc[ch].append(v[~np.isnan(v)].ravel())
    sig = np.full(384, np.nan, np.float32)
    for ch in range(384):
        if acc[ch]:
            v = np.concatenate(acc[ch])
            sig[ch] = np.median(np.abs(v - np.median(v))) / 0.6745
    sig[~np.isfinite(sig) | (sig <= 0)] = np.nanmedian(sig)
    wfs, cns, labs, keep_info = [], [], [], []
    for k in range(K):
        x = np.asarray(tr[k], np.float32)                                # [256, 40, 128]
        c = chs[k]
        ok = ~np.isnan(x).any((1, 2))
        if ok.sum() < N_SPK:
            continue
        p = pkc[k]
        want = np.arange(p - HALF, p + HALF + 1)                          # absolute channels
        pos = [np.where(c[0] == w)[0] for w in want]
        if len(pos[HALF]) == 0:
            continue
        xs = x[ok][:N_SPK]
        w = np.zeros((N_SPK, 2 * HALF + 1, T_LEN), np.float32)
        cn = np.full(2 * HALF + 1, -1, np.int16)
        for j, (wch, pp) in enumerate(zip(want, pos)):
            if len(pp) and 0 <= wch < 384:
                w[:, j] = xs[:, pp[0], :T_LEN] / sig[wch]
                cn[j] = wch
        tmpl = w.mean(0)
        if -tmpl[HALF].min() < MIN_SNR:
            continue
        wfs.append(w.astype(np.float16)); cns.append(np.repeat(cn[None], N_SPK, 0)); labs.append(np.full(N_SPK, clu[k]))
        keep_info.append((clu[k], p, float(-tmpl[HALF].min())))
    wf = np.concatenate(wfs); cn = np.concatenate(cns); lab = np.concatenate(labs)
    RAW.mkdir(parents=True, exist_ok=True)
    np.savez(out, spikes=wf, channel_num=cn, cluster=lab, locs=locs, noise_std=sig,
             region_ids=regions, units=np.array(keep_info), pid=pid)
    print(f"{pid[:8]}: {K} clusters -> {len(keep_info)} units (>= {N_SPK} spikes, trough >= {MIN_SNR} sd), "
          f"baseline std {wf[:, :, :20].astype(np.float32).std():.3f}, "
          f"median trough {np.median([u[2] for u in keep_info]):.2f}", flush=True)


def cache(name, pids8):
    sys.path.insert(0, str(ROOT))
    from spike_dataset import localize_session
    T0, T_SUP, JITTER = 20, 65, 2
    out_root = ROOT / "stageA" / "ibl_pool" / name
    bank = np.load(ROOT / "stageA" / "ibl" / "session_00" / "noise_bank.npy")   # CEED covariance noise (same probe type)
    infos, offset = [], 0
    for k, p8 in enumerate(pids8):
        z = np.load(RAW / f"{p8}.npz")
        sp, cn, clu, locs = z["spikes"], z["channel_num"].astype(int), z["cluster"], z["locs"]
        _, y = np.unique(clu, return_inverse=True)
        y = (y + offset).astype(np.int32)
        N, C = len(y), cn.shape[1]
        out = out_root / f"session_{k:02d}"
        out.mkdir(parents=True, exist_ok=True)
        wf = np.zeros((N, T_SUP, C), np.float16)
        xy = np.zeros((N, C, 2), np.float32)
        ci = np.full((N, C), -1, np.int32)
        n_ch = np.zeros(N, np.int16)
        pk = cn[:, HALF]
        w_all = sp[:, :, T0:T0 + T_SUP].transpose(0, 2, 1)
        for i in range(N):
            v = np.where(cn[i] >= 0)[0]
            m = len(v)
            wf[i, :, :m] = w_all[i][:, v]
            ci[i, :m] = cn[i, v]
            xy[i, :m] = locs[cn[i, v]] - locs[pk[i]]
            n_ch[i] = m
        amp = np.abs(wf[:, JITTER + 18:JITTER + 25, :].astype(np.float32)).max((1, 2))
        np.save(out / "wf.npy", wf)
        for nm, v in dict(xy=xy, chan_idx=ci, n_ch=n_ch, peak_ch=pk.astype(np.int32), peak_y=locs[pk, 1].astype(np.float32),
                          amp=amp, global_id=y, frame=np.arange(N, dtype=np.int64),
                          gt_loc=np.zeros((N, 3), np.float32)).items():
            np.save(out / f"{nm}.npy", v)
        np.save(out / "noise_bank.npy", bank)
        np.save(out / "noise_clean.npy", np.ones((len(bank), 384), bool))
        np.save(out / "noise_frame.npy", np.zeros(len(bank), np.int64))
        np.save(out / "noise_levels.npy", np.ones(384, np.float32))
        np.save(out / "channel_locations.npy", locs)
        info = dict(session=k, day=0.0, pid8=p8, n_spikes=N, n_units=int(len(np.unique(y))), T=T_SUP - 2 * JITTER,
                    T_sup=T_SUP, jitter=JITTER, C_max=C, R_sup=100.0, detect_threshold=0.0, peak_search_um=0.0)
        (out / "info.json").write_text(json.dumps(info, indent=2))
        info = localize_session(out, radius_um=75.0, n_jobs=16)
        info.update(pid8=p8)
        infos.append(info)
        offset = int(y.max()) + 1
        print(f"{name} session {k} ({p8}): {N} spikes, {info['n_units']} units", flush=True)
    table = np.zeros((len(infos), offset), np.int8)
    for k in range(len(infos)):
        table[k, np.unique(np.load(out_root / f"session_{k:02d}" / "global_id.npy"))] = 1
    np.save(out_root / "identity_table.npy", table)
    (out_root / "index.json").write_text(json.dumps(dict(sessions=infos), indent=2))


if __name__ == "__main__":
    if sys.argv[1] == "fetch":
        for pid in sys.argv[2:]:
            fetch(pid)
    else:
        cache(sys.argv[2], sys.argv[3:])
