"""
Kilosort 4 with the ground-truth spike times of the 20,000 evaluation spikes (paper Table 3 subset).

Kilosort 4 has no option for given spike times, so two of its internal steps are patched; all settings are the
SpikeInterface defaults used for our end-to-end KS4 run (stageA/sorters/kilosort4).
  * Preprocessing and drift correction are unchanged (the drift estimate keeps KS4's own detection).
  * Universal-template detection (spikedetect.run, the call from detect_spikes) is replaced: for each given
    spike, the universal-template response is maximised over templates and over +-WIN samples around the given
    time; position, amplitude and PC features are then computed exactly as KS4 does for a detected spike.
    -> "ks4first": labels of KS4's first clustering (clustering_qr, mode 'spikes') of the given spikes.
  * Learned-template extraction (template_matching.extract) runs as in KS4; its output is restricted to the
    spike nearest each given time (+-0.4 ms; given spikes without a match stay unlabelled = missed), and KS4's
    final clustering (mode 'template') and merging run on these.
    -> "ks4": labels of the final KS4 units, matched back to the given spikes (+-0.4 ms).

Run in the Kilosort venv; scoring is done in the main venv:
  CUDA_VISIBLE_DEVICES=4 env -u LD_LIBRARY_PATH external/ks4-venv/bin/python scripts/baselines/ks4_given_times.py
  env -u LD_LIBRARY_PATH .venv/bin/python scripts/baselines/sorters_given_times.py ks4first
  env -u LD_LIBRARY_PATH .venv/bin/python scripts/baselines/sorters_given_times.py ks4
  [... ks4_given_times.py 1]  cluster_downsampling = 1 (every given spike enters clustering; default 20)
Output: stageA/sorters/labels_given_ks4{,first}[_ds1].npy (in the order of stageA/raw/eval_spikes.npz)
"""
import inspect
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "stageA" / "raw"
OUT = ROOT / "stageA" / "sorters"
WIN = 12
EV = np.load(RAW / "eval_spikes.npz")
FR = EV["frame"].astype(np.int64)
STATE = {}


def tm_given(X, ops, iC, iC2, weigh, cols, device):
    """spikedetect.template_match, with peak picking replaced by the max response around given columns."""
    nt = ops["nt"]; nk = ops["settings"]["n_templates"]
    NT = X.shape[-1]; Nfilt = iC.shape[1]; niter = 40; nb = (NT - 1) // niter + 1
    W = ops["wTEMP"].unsqueeze(1)
    B = torch.nn.functional.conv1d(X.unsqueeze(1), W, padding=nt // 2)
    As = torch.zeros((Nfilt, NT), device=device)
    imaxs = torch.zeros((Nfilt, NT), dtype=torch.int64, device=device)
    ti = torch.arange(Nfilt, device=device); tj = torch.arange(nb, device=device)
    for t in range(niter):
        A = torch.einsum("ijk, jklm-> iklm", weigh, B[iC, :, nb * t:nb * (t + 1)])
        A = A.transpose(1, 2)
        A = A.reshape(-1, Nfilt, A.shape[-1])
        Aa, imax = torch.max(A.abs(), 0)
        imax = (1 + imax) * A[imax, ti.unsqueeze(-1), tj[:A.shape[-1]]].sign()
        As[:, nb * t:nb * (t + 1)] = Aa
        imaxs[:, nb * t:nb * (t + 1)] = imax
    c = torch.as_tensor(cols, device=device)
    w = c[:, None] + torch.arange(-WIN, WIN + 1, device=device)[None, :]           # n x (2 WIN + 1)
    w = w.clamp(0, NT - 1)
    V = As[:, w]                                                                    # Nfilt x n x win
    flat = V.permute(1, 0, 2).reshape(len(cols), -1).argmax(1)
    f_idx = flat // w.shape[1]; t_idx = w[torch.arange(len(cols), device=device), flat % w.shape[1]]
    xy = torch.stack([f_idx, t_idx], 1)
    imax = imaxs[xy[:, 0], xy[:, 1]]; amp = As[xy[:, 0], xy[:, 1]]
    ssign = imax.sign(); imax = imax.abs() - 1
    adist = B[iC[:, xy[:, 0]], imax % nk, xy[:, 1]] * ssign
    return xy, imax, amp, adist, (xy[:, 1] - c).cpu().numpy()


def patch():
    from kilosort import spikedetect, template_matching, clustering_qr
    orig_run, orig_extract, orig_clu = spikedetect.run, template_matching.extract, clustering_qr.run

    def run_given(ops, bfile, device=torch.device("cuda"), progress_bar=None, clear_cache=False, verbose=False):
        if any(Path(f.filename).stem == "datashift" for f in inspect.stack()[1:3]):
            return orig_run(ops, bfile, device=device, progress_bar=progress_bar, clear_cache=clear_cache, verbose=verbose)
        # set-up exactly as spikedetect.run
        sig = ops["settings"]["min_template_size"]; nsizes = ops["settings"]["template_sizes"]
        if ops["settings"]["templates_from_data"]:
            ops["wPCA"], ops["wTEMP"] = spikedetect.extract_wPCA_wTEMP(
                ops, bfile, nt=ops["nt"], twav_min=ops["nt0min"], Th_single_ch=ops["settings"]["Th_single_ch"],
                nskip=25, device=device)
        else:
            ops["wPCA"], ops["wTEMP"] = spikedetect.get_waves(ops, device=device)
        ops = spikedetect.template_centers(ops)
        ys, xs = np.meshgrid(ops["yup"], ops["xup"]); ys, xs = ys.flatten(), xs.flatten()
        xc, yc = ops["xc"], ops["yc"]
        nC = ops["settings"]["nearest_chans"]; nC2 = ops["settings"]["nearest_templates"]
        iC, ds = spikedetect.nearest_chans(ys, yc, xs, xc, nC, device=device)
        igood = ds[0, :] <= ops["max_channel_distance"] ** 2
        iC, ds, ys, xs = iC[:, igood], ds[:, igood], ys[igood], xs[igood]
        ops["ycup"], ops["xcup"] = ys, xs
        iC2, _ = spikedetect.nearest_chans(ys, ys, xs, xs, nC2, device=device)
        ds_t = torch.from_numpy(ds).to(device).float()
        tsz = sig * (1 + torch.arange(nsizes, device=device))
        weigh = torch.exp(-ds_t.unsqueeze(-1) / tsz ** 2).permute(2, 0, 1).contiguous()
        weigh = weigh / (weigh ** 2).sum(1).unsqueeze(1) ** .5
        nt = ops["nt"]; bs = ops["batch_size"]; fs = ops["fs"]
        tar = torch.arange(-(nt // 2), nt // 2 + 1, device=device)
        sts, tFs, order, offs = [], [], [], []
        frames = FR - int(bfile.imin)
        for ib in range(bfile.n_batches):
            sel = np.nonzero((frames >= ib * bs) & (frames < (ib + 1) * bs))[0]
            if not len(sel):
                continue
            X = bfile.padded_batch_to_torch(ib, ops)
            cols = frames[sel] - ib * bs + nt + (nt // 2 - ops["nt0min"])     # template centre of a trough
            xy, imax, amp, adist, off = tm_given(X, ops, iC, iC2, weigh, cols, device)
            yct = spikedetect.yweighted(yc, iC, adist, xy, device=device)
            xfeat = X[iC[:, xy[:, :1]], xy[:, 1:2] + tar] @ ops["wPCA"].T
            st = np.zeros((len(sel), 6))
            st[:, 0] = (xy[:, 1].cpu().numpy() - nt) / fs + ib * bfile.batch_downsampling * (bs / fs)
            st[:, 1] = yct.cpu().numpy(); st[:, 2] = amp.cpu().numpy(); st[:, 3] = imax.cpu().numpy()
            st[:, 4] = ib; st[:, 5] = xy[:, 0].cpu().numpy()
            sts.append(st); tFs.append(xfeat.transpose(0, 1).cpu().numpy()); order.append(sel); offs.append(off)
        offs = np.concatenate(offs)
        print(f"[given] {sum(len(o) for o in order)} given spikes; offset of the picked response: "
              f"median {np.median(offs):.1f}, |off| = WIN for {np.mean(np.abs(offs) == WIN):.3f}", flush=True)
        STATE["order"] = np.concatenate(order)
        ops["iC"], ops["iC2"], ops["weigh"] = iC, iC2, weigh
        return np.concatenate(sts), np.concatenate(tFs).astype("float32"), ops

    def clu_wrap(ops, st, tF, mode="spikes", **kw):
        clu, Wall = orig_clu(ops, st, tF, mode=mode, **kw)
        if mode == "spikes" and "first" not in STATE:
            STATE["first"] = np.asarray(clu).copy()
        return clu, Wall

    def extract_given(ops, bfile, U, device=torch.device("cuda"), progress_bar=None):
        st, tF, ops = orig_extract(ops, bfile, U, device=device, progress_bar=progress_bar)
        t = st[:, 0] + int(bfile.imin)
        o = np.argsort(t); ts = t[o]
        j = np.clip(np.searchsorted(ts, FR), 1, len(ts) - 1)
        near = np.where(np.abs(ts[j - 1] - FR) <= np.abs(ts[j] - FR), j - 1, j)
        ok = np.abs(ts[near] - FR) <= 12
        keep = np.unique(o[near[ok]])
        print(f"[given] template matching found {len(st)} spikes; {ok.mean():.3f} of the given spikes matched; "
              f"keeping {len(keep)}", flush=True)
        return st[keep], tF[keep], ops

    spikedetect.run = run_given
    clustering_qr.run = clu_wrap
    template_matching.extract = extract_given
    import kilosort.run_kilosort as rk
    rk.spikedetect, rk.clustering_qr, rk.template_matching = spikedetect, clustering_qr, template_matching


def match(times, labels, frames, tol=12):
    o = np.argsort(times); ts, ls = times[o], labels[o]
    j = np.clip(np.searchsorted(ts, frames), 1, len(ts) - 1)
    near = np.where(np.abs(ts[j - 1] - frames) <= np.abs(ts[j] - frames), j - 1, j)
    lab = np.where(np.abs(ts[near] - frames) <= tol, ls[near], -1)
    return lab


def main(ds=None):
    """ds: cluster_downsampling (KS4 default 20, set for millions of spikes; 1 uses every given spike)."""
    import spikeinterface.full as si
    patch()
    rec = si.load(RAW / "drifting_rec")
    sfx = "" if ds is None else f"_ds{ds}"
    kw = {} if ds is None else dict(cluster_downsampling=int(ds))
    sorting = si.run_sorter("kilosort4", rec, folder=OUT / f"kilosort4_given{sfx}", remove_existing_folder=True,
                            verbose=True, **kw)
    first = np.full(len(FR), -1)
    first[STATE["order"]] = STATE["first"]
    np.save(OUT / f"labels_given_ks4first{sfx}.npy", first)
    sv = sorting.to_spike_vector()
    lab = match(sv["sample_index"].astype(np.int64), np.asarray(sorting.unit_ids)[sv["unit_index"]].astype(np.int64), FR)
    np.save(OUT / f"labels_given_ks4{sfx}.npy", lab)
    print("ks4first clusters", len(np.unique(first[first >= 0])), "| ks4 units", len(sorting.unit_ids),
          "labelled", float((lab >= 0).mean()))


if __name__ == "__main__":
    main(*sys.argv[1:])
