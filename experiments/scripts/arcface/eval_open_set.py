"""
Open-set experiment, evaluation side: every encoder is evaluated on the test recording
stageA/drifting (91 units, never seen by the arcface / vicreg-simtrain encoders), with the same
protocol as scripts/exp_fair_eval.py (20,000 spikes, std -> PCA-10 -> std, 18-setting HDBSCAN sweep,
units with accuracy >= 0.8; + drift-registered COM location block: loc_iter3, loc_knn).

Representations
  arcface_s<k>          supervised, trained on stageA/sim_train            (stageA/arcface_runs)
  arcface-l2_s<k>       same encoder, embedding L2-normalised before std -> PCA (ArcFace's own metric)
  arcface-proj_s<k>     ArcFace on the projector output z (encoder output h clustered)
  vicreg-simtrain_s<k>  self-supervised, trained on stageA/sim_train      (stageA/arcface_runs)
  vicreg-test_s<k>      self-supervised, trained on the test recording itself (first 80% of time,
                        no labels; stageA/runs/vicreg_com_neuron_s<k>_cmp6weak = fair_eval "vicreg-weak")
  joint_s<k>            ArcFace on sim_train + VICReg on IBL train (scripts/arcface/train_joint.py)
  joint-inv_s<k>        same, IBL VICReg with the invariance term only (--inv-only)
  joint-supcon_s<k>     SupCon (P x K batches) on sim_train + VICReg on IBL train (--sup supcon)
  joint-vicreg_s<k>     VICReg WITHOUT labels on sim_train + VICReg on IBL train (--sup vicreg, A1)
  joint-arcproj_s<k>    ArcFace on its own projector output + VICReg on IBL train (--sup arcface-proj, A3)
  arcface-c10_s<k>      ArcFace + 10 * angular centre loss          (docs/notes/supervised_objectives.md)
  supcon_s<k>, supvicreg_s<k>, fpr_s<k>, fpr-sphere_s<k>   the other supervised objectives, same data
Extra diagnostics on the embedding (std -> PCA-10): within-unit variance fraction, kNN (k=10) purity.

  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/arcface/eval_open_set.py
Output: stageA/analysis/open_set_eval.json (existing entries kept)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import collect_views, embed  # noqa: E402
from exp_fair_eval import std_pca, build, evaluate_features  # noqa: E402
from exp_loc_features import estimate_drift  # noqa: E402
from spike_dataset import SpikeCache, EvalSpikeDataset  # noqa: E402
from train import load_encoder  # noqa: E402

OUT = ROOT / "stageA" / "analysis" / "open_set_eval.json"
FEATS = ("base", "loc_iter3", "loc_knn")


def ckpt(name, s):
    if name in ("arcface", "arcface-l2"):
        return ROOT / "stageA" / "arcface_runs" / f"arcface_s{s}" / "encoder.pt"
    if name == "arcface-proj":
        return ROOT / "stageA" / "arcface_runs" / f"arcface_s{s}_proj" / "encoder.pt"
    if name == "arcface-c10":
        return ROOT / "stageA" / "arcface_runs" / f"arcface_s{s}_c10" / "encoder.pt"
    if name in ("supcon", "supvicreg", "fpr", "fpr-sphere"):
        return ROOT / "stageA" / "arcface_runs" / f"{name}_s{s}" / "encoder.pt"
    if name == "vicreg-simtrain":
        return ROOT / "stageA" / "arcface_runs" / f"vicreg_s{s}" / "encoder.pt"
    if name == "vicreg-test":
        return ROOT / "stageA" / "runs" / f"vicreg_com_neuron_s{s}_cmp6weak" / "encoder.pt"
    if name == "joint":
        return ROOT / "stageA" / "ibl_runs" / f"joint_l1_s{s}" / "encoder.pt"
    if name in ("joint-vicreg", "joint-arcproj"):
        return ROOT / "stageA" / "ibl_runs" / f"joint_{name.split('-')[1]}_l1_s{s}" / "encoder.pt"
    if name == "joint-supcon":
        return ROOT / "stageA" / "ibl_runs" / f"joint_supcon_l1_s{s}" / "encoder.pt"
    if name == "joint-inv":
        return ROOT / "stageA" / "ibl_runs" / f"joint_inv_l1_s{s}" / "encoder.pt"


def diagnostics(E, y):
    mu = {u: E[y == u].mean(0) for u in np.unique(y)}
    within = np.mean([((E[y == u] - mu[u]) ** 2).sum(1).mean() for u in mu])
    tot = ((E - E.mean(0)) ** 2).sum(1).mean()
    _, nn = NearestNeighbors(n_neighbors=11).fit(E).kneighbors(E)
    return dict(within_frac=float(within / tot), knn_purity=float((y[nn[:, 1:]] == y[:, None]).mean()))


def main():
    cache = SpikeCache(ROOT / "stageA" / "drifting")
    sc = cache.sessions[cache.session_ids[0]]
    wf, xy, mask, lab = collect_views(EvalSpikeDataset(cache, origin="com"), max_n=20000)
    idx, y = lab["index"], lab["global_id"]
    com = np.asarray(sc.loc_com).copy()
    com[:, 1] -= estimate_drift(com[:, 1], np.asarray(sc.amp), np.asarray(sc.frame))
    L = com[idx]

    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    for name in ("arcface", "arcface-l2", "arcface-proj", "vicreg-simtrain", "vicreg-test", "joint", "joint-inv", "joint-supcon", "joint-vicreg", "joint-arcproj",
                 "arcface-c10", "supcon", "supvicreg", "fpr", "fpr-sphere"):
        for s in range(3):
            key, f = f"{name}_s{s}", ckpt(name, s)
            if key in out or not (f.parent / "history.json").exists():   # history.json = training finished
                continue
            enc, _ = load_encoder(str(f), "cuda")
            H = np.asarray(embed(enc, wf, xy, mask, "cuda"), np.float64)
            if name == "arcface-l2":
                H = H / np.linalg.norm(H, axis=1, keepdims=True)
            E = std_pca(H)
            res = dict(diag=diagnostics(E, y))
            for how in FEATS:
                res[how] = evaluate_features(build(E, L, how), y)["summary"]
            out[key] = res
            OUT.write_text(json.dumps(out, indent=1, default=float))
            b, i3, kn = res["base"], res["loc_iter3"], res["loc_knn"]
            print(f"{key:20s} emb units {b['units_ge80_default']:3d}/{b['units_ge80_best']:3d} "
                  f"ARI_nn {b['ari_nonnoise_default']:.3f} cov {b['coverage_default']:.3f} | "
                  f"within {res['diag']['within_frac']:.3f} kNN {res['diag']['knn_purity']:.3f} | "
                  f"+loc iter3 {i3['units_ge80_default']}/{i3['units_ge80_best']} "
                  f"knn {kn['units_ge80_default']}/{kn['units_ge80_best']}", flush=True)


if __name__ == "__main__":
    main()
