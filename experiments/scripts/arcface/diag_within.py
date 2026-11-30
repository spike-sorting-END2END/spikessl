"""
Why are ArcFace clusters looser (higher within-unit variance fraction) than VICReg's, although kNN purity
is higher? Geometry diagnostics, no training. CPU only.

Spaces per encoder: h (encoder output, what is clustered), z (projector output, if the checkpoint has one).
Two unit sets: TRAIN units (stageA/sim_train session_00, seen by the sim-trained encoders) and TEST units
(stageA/drifting, unseen except by vicreg-test, which was trained on it without labels).

Metrics (per space)
  wf_raw     within-unit variance / total variance, Euclidean, raw embedding
  wf_l2      same after L2-normalising every embedding (the geometry ArcFace actually optimises)
  radial     share of the raw within-unit variance lying along the unit's mean direction (norm changes)
  norm_cv    within-unit coefficient of variation of the embedding norm
  ang_in     mean angle (deg) of a spike to its unit's mean direction
  ang_nn     mean angle (deg) between a unit centre and its nearest other unit centre
  wf_pca     within fraction after std -> PCA-10 -> std (the clustering input; = open_set_eval "within")
  sep_pca    median over units of  d(centre, nearest centre) / (rms radius_u + rms radius_nn)  in PCA-10
  knn_pca / knn_cos   k=10 kNN purity in PCA-10 / in cosine space

  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/arcface/diag_within.py [NAME ...]
Output: stageA/analysis/diag_within.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import collect_views, embed  # noqa: E402
from exp_fair_eval import std_pca  # noqa: E402
from spike_dataset import SpikeCache, EvalSpikeDataset  # noqa: E402
from train import load_encoder, load_projector  # noqa: E402

torch.set_num_threads(48)
A = ROOT / "stageA"
CKPT = {
    "arcface": lambda s: A / "arcface_runs" / f"arcface_s{s}",
    "arcface-proj": lambda s: A / "arcface_runs" / f"arcface_s{s}_proj",
    "vicreg-simtrain": lambda s: A / "arcface_runs" / f"vicreg_s{s}",
    "vicreg-test": lambda s: A / "runs" / f"vicreg_com_neuron_s{s}_cmp6weak",
    "joint": lambda s: A / "ibl_runs" / f"joint_l1_s{s}",
    "arcface-c10": lambda s: A / "arcface_runs" / f"arcface_s{s}_c10",
    "supcon": lambda s: A / "arcface_runs" / f"supcon_s{s}",
    "supvicreg": lambda s: A / "arcface_runs" / f"supvicreg_s{s}",
    "fpr": lambda s: A / "arcface_runs" / f"fpr_s{s}",
    "fpr-sphere": lambda s: A / "arcface_runs" / f"fpr-sphere_s{s}",
    "joint-supcon": lambda s: A / "ibl_runs" / f"joint_supcon_l1_s{s}",
}


def wfrac(X, y):
    us = np.unique(y)
    w = np.mean([((X[y == u] - X[y == u].mean(0)) ** 2).sum(1).mean() for u in us])
    return w / ((X - X.mean(0)) ** 2).sum(1).mean()


def knn(X, y, metric="euclidean"):
    _, nn = NearestNeighbors(n_neighbors=11, metric=metric).fit(X).kneighbors(X)
    return (y[nn[:, 1:]] == y[:, None]).mean()


def metrics(H, y):
    us = np.unique(y)
    n = np.linalg.norm(H, axis=1)
    Hn = H / n[:, None]
    rad, cv, ang = [], [], []
    C = np.stack([Hn[y == u].mean(0) for u in us]); C /= np.linalg.norm(C, axis=1, keepdims=True)
    for i, u in enumerate(us):
        X = H[y == u]; D = X - X.mean(0)
        rad.append(((D @ C[i]) ** 2).mean() / (D ** 2).sum(1).mean())
        cv.append(n[y == u].std() / n[y == u].mean())
        ang.append(np.degrees(np.arccos(np.clip(Hn[y == u] @ C[i], -1, 1))).mean())
    cc = C @ C.T; np.fill_diagonal(cc, -1)
    E = std_pca(H)
    mu = np.stack([E[y == u].mean(0) for u in us])
    r = np.array([np.sqrt(((E[y == u] - mu[i]) ** 2).sum(1).mean()) for i, u in enumerate(us)])
    d = np.linalg.norm(mu[:, None] - mu[None], axis=2); np.fill_diagonal(d, np.inf)
    j = d.argmin(1)
    return dict(wf_raw=wfrac(H, y), wf_l2=wfrac(Hn, y), radial=np.mean(rad), norm_cv=np.mean(cv),
                ang_in=np.mean(ang), ang_nn=np.degrees(np.arccos(cc.max(1))).mean(),
                wf_pca=wfrac(E, y), sep_pca=np.median(d[np.arange(len(us)), j] / (r + r[j])),
                knn_pca=knn(E, y), knn_cos=knn(Hn, y, "cosine"))


def views(folder):
    c = SpikeCache(folder, sessions=[0]) if folder.name == "sim_train" else SpikeCache(folder)
    wf, xy, mask, lab = collect_views(EvalSpikeDataset(c, origin="com"), max_n=20000)
    return wf, xy, mask, lab["global_id"]


def main():
    data = {"train": views(A / "sim_train"), "test": views(A / "drifting")}
    f_out = A / "analysis" / "diag_within.json"
    out = json.loads(f_out.read_text()) if f_out.exists() else {}
    names = sys.argv[1:] or list(CKPT)                        # default: all; results are merged
    for name in names:
        f = CKPT[name]
        for s in range(3):
            d = f(s)
            enc, _ = load_encoder(str(d / "encoder.pt"))
            proj = load_projector(str(d / "encoder.pt"))
            for split, (wf, xy, mask, y) in data.items():
                H = np.asarray(embed(enc, wf, xy, mask), np.float64)
                spaces = {"h": H}
                if proj is not None:
                    with torch.no_grad():
                        spaces["z"] = proj(torch.from_numpy(H).float()).numpy().astype(np.float64)
                for sp, X in spaces.items():
                    k = f"{name}_s{s}|{split}|{sp}"
                    out[k] = {m: float(v) for m, v in metrics(X, y).items()}
                    print(k.ljust(34), "  ".join(f"{m} {v:.3f}" for m, v in out[k].items()), flush=True)
            f_out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
