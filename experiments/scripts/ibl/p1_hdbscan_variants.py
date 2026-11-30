"""P1 (CEED's 10 fixed test units) HDBSCAN under several settings, to compare with CEED Figure 2."""
import json, sys
from pathlib import Path
import numpy as np, torch
from sklearn.cluster import HDBSCAN
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts"):
    sys.path.insert(0, str(p))
from exp_fair_eval import std_pca
from spike_dataset import SpikeCache, EvalSpikeDataset
from spike_views import collate
from train import load_encoder
from evaluate import embed
torch.set_num_threads(16)

UNITS = [11, 13, 16, 69, 84, 89, 277, 267, 332, 343]
CACHE = ROOT / "stageA" / "ibl"
cache = SpikeCache(CACHE, sessions=[2])
y_all = np.asarray(cache.sessions[2].global_id)
idx = np.where(np.isin(y_all, UNITS))[0]
y = y_all[idx]


def ours(name):
    ds = EvalSpikeDataset(cache, origin="com")
    items = [ds[int(k)] for k in idx]
    wf, xy, mask = collate([it["view"] for it in items], ds.C_global)
    enc, _ = load_encoder(str(ROOT / "stageA" / "ibl_runs" / name / "encoder.pt"))
    return embed(enc, wf, xy, mask)


def hdb(X, mcs, ms):
    return HDBSCAN(min_cluster_size=mcs, min_samples=ms).fit_predict(X)


def nearest(X, lab):
    lab = lab.copy(); n = lab < 0
    if n.all() or not n.any():
        return lab
    _, j = NearestNeighbors(n_neighbors=1).fit(X[~n]).kneighbors(X[n])
    lab[n] = lab[~n][j[:, 0]]
    return lab


def ceed_code(lab):
    # analysis/cluster.py HDBSCAN_assign_outliers: argmax of a scalar outlier score = 0 -> every outlier to cluster 0
    lab = lab.copy(); lab[lab < 0] = 0
    return lab


def variants(E):
    r = {}
    Xs, Xr = std_pca(E), E
    l = hdb(Xs, 20, 20); r["ours: std-PCA10, 20/20, noise kept"] = (ari(y, l), (l < 0).mean(), l.max() + 1)
    for tag, X in (("raw", Xr), ("std-PCA10", Xs)):
        l = hdb(X, 10, 10)
        r[f"{tag}, 10/10, noise kept"] = (ari(y, l), (l < 0).mean(), l.max() + 1)
        r[f"{tag}, 10/10, noise -> nearest cluster"] = (ari(y, nearest(X, l)), 0.0, l.max() + 1)
        r[f"{tag}, 10/10, noise -> cluster 0 (CEED code)"] = (ari(y, ceed_code(l)), 0.0, l.max() + 1)
    return r


out = {}
for n in ("ceed", "huidurep"):
    E = np.load(CACHE / f"emb_{n}.npy")[idx]
    out[n] = variants(E)
for g in ("vicreg_weak", "joint_l1", "joint_arcproj_l1", "joint_supcon_l1"):
    for s in range(3):
        out[f"{g}_s{s}"] = variants(ours(f"{g}_s{s}"))
        print(g, s, flush=True)

res = Path(sys.argv[1]); res.write_text(json.dumps({k: {a: [float(x) for x in b] for a, b in v.items()} for k, v in out.items()}, indent=1))
keys = list(out["ceed"])
groups = {"ceed": ["ceed"], "huidurep": ["huidurep"]}
for g in ("vicreg_weak", "joint_l1", "joint_arcproj_l1", "joint_supcon_l1"):
    groups[g] = [f"{g}_s{s}" for s in range(3)]
for k in keys:
    print(f"\n{k}")
    for g, ms in groups.items():
        a = np.array([out[m][k] for m in ms])
        print(f"  {g:18s} ARI {a[:,0].mean():.3f} (seeds {' '.join(f'{x:.3f}' for x in a[:,0])})  noise {a[:,1].mean():.2f}  n_clusters {a[:,2].mean():.1f}")
