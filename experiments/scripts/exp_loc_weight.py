"""Relative weight w of the (aligned) location block, and why far-apart units still merge.
  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/exp_loc_weight.py"""
import json, sys, warnings
from pathlib import Path
import numpy as np
from sklearn.cluster import HDBSCAN
from sklearn.metrics import adjusted_rand_score
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import collect_views, embed, unit_accuracy
from exp_fair_eval import std_pca, within_std, estimate_drift
from spike_dataset import SpikeCache, EvalSpikeDataset
from train import load_encoder

cache = SpikeCache(ROOT / "stageA" / "drifting"); sc = cache.sessions[cache.session_ids[0]]
wf, xy, mask, lab = collect_views(EvalSpikeDataset(cache, origin="com"), max_n=20000)
idx, y = lab["index"], lab["global_id"]
com = np.asarray(sc.loc_com).copy(); com[:, 1] -= estimate_drift(com[:, 1], np.asarray(sc.amp), np.asarray(sc.frame))
L = com[idx]; Lc = L - L.mean(0)
gt = np.asarray(sc.gt_loc)[idx]
out = {}
for meth in ("vicreg", "dino-sk"):
    for s in (0, 1):
        enc, _ = load_encoder(str(ROOT / f"stageA/runs/{meth}_com_neuron_s{s}_cmp6/encoder.pt"), "cuda")
        E = std_pca(embed(enc, wf, xy, mask, "cuda"))
        from sklearn.preprocessing import StandardScaler
        X0 = np.concatenate([E, StandardScaler().fit_transform(L)], 1)
        l0 = HDBSCAN(min_cluster_size=20).fit_predict(X0)
        sE, sL = within_std(E, l0), within_std(Lc, l0)
        # within-unit location spread with GT labels, for reference only (not used for scaling)
        sL_gt = np.sqrt(np.mean([((Lc[y == u] - Lc[y == u].mean(0)) ** 2).mean() for u in np.unique(y)]))
        print(f"{meth}_s{s}: within-cluster loc std {sL:.1f} um (first-pass clusters) vs within-unit {sL_gt:.1f} um (GT, reference)")
        for w in (0.5, 1, 2, 4, 8, 16):
            X = np.concatenate([E / sE, w * Lc / sL], 1)
            lb = HDBSCAN(min_cluster_size=20).fit_predict(X); m = lb >= 0
            acc = unit_accuracy(y, lb)
            # merged clusters: 2nd unit >= 20 % ; distance between the two units (GT and COM est.)
            dists = []
            for c in np.unique(lb[m]):
                u, n = np.unique(y[lb == c], return_counts=True)
                if len(u) > 1:
                    o = np.argsort(-n)
                    if n[o[1]] >= 0.2 * n.sum():
                        a, b = u[o[0]], u[o[1]]
                        dists.append((np.linalg.norm(gt[y == a].mean(0) - gt[y == b].mean(0)),
                                      np.linalg.norm(L[y == a].mean(0) - L[y == b].mean(0))))
            d = np.array(dists) if dists else np.zeros((0, 2))
            r = dict(cov=float(m.mean()), ari_nn=float(adjusted_rand_score(y[m], lb[m])), ncl=int(lb.max() + 1),
                     units_ge80=int((acc >= 0.8).sum()), n_merged=len(d),
                     merged_gt_dist_med=float(np.median(d[:, 0])) if len(d) else None,
                     merged_com_dist_med=float(np.median(d[:, 1])) if len(d) else None)
            out[f"{meth}_s{s}_w{w}"] = r
            print(f"  w={w:<4} cov {r['cov']:.3f} ARI_nn {r['ari_nn']:.3f} ncl {r['ncl']:3d} units>=0.8 {r['units_ge80']:3d} "
                  f"merged {r['n_merged']:2d} (GT dist {r['merged_gt_dist_med']}, COM dist {r['merged_com_dist_med']})", flush=True)
(ROOT / "stageA/analysis/loc_weight.json").write_text(json.dumps(out, indent=1))
