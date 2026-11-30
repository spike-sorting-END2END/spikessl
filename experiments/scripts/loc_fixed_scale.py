"""
Fixed-physical-scale location weighting (replaces the iter3 bootstrap, which can lock in coarse clusters).

  X = [ E / s_E , (L - mean L) / s_L ]
  E    embedding, standardised PCA-10 (as everywhere)
  s_E  unsupervised local scale of E: median 10-NN distance / sqrt(dim)   (exp_fair_eval.knn_scale)
  s_L  a FIXED physical length in um, the same for every encoder and dataset

Protocol (no test-set tuning): s_L is chosen on the simulated drifting session (mean units >= 0.8 at the
default HDBSCAN setting over the sim encoders), then applied unchanged to IBL P4 (session_02, 400 units).
Reported next to iter3 and the GT oracle (blocks scaled by their within-unit std; label-using upper bound).
HDBSCAN default setting only (min_cluster_size 20).

  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/loc_fixed_scale.py
Output: stageA/analysis/loc_fixed_scale.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from joblib import Parallel, delayed
from sklearn.cluster import HDBSCAN

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    sys.path.insert(0, str(p))
from evaluate import collect_views, embed, unit_accuracy  # noqa: E402
from exp_fair_eval import std_pca, build, knn_scale, run_dir, DEFAULT  # noqa: E402
from exp_loc_features import estimate_drift, within_std  # noqa: E402
from spike_dataset import SpikeCache, EvalSpikeDataset  # noqa: E402
from train import load_encoder  # noqa: E402

torch.set_num_threads(8)
OUT = ROOT / "stageA" / "analysis" / "loc_fixed_scale.json"
GRID = [5.0, 7.5, 10.0, 15.0, 20.0, 30.0]
SIM = [(m, s) for m in ("vicreg", "vicreg-weak", "lejepa", "lejepa-weak", "dino", "simclr-tau0.5",
                        "nat-N", "nat-1000", "nat-400", "nat-100", "nat-sup",
                        "vicreg-noproj", "vicreg-regh", "vicreg-invh", "lejepa-noproj", "lejepa-regh",
                        "lejepa-invh") for s in (0, 1, 2)]
IBL = [f"{m}_s{s}" for m in ("vicreg_weak", "vicreg_default", "localejepa_weak", "lejepa_weak", "simclr_default",
                             "joint_supcon_l1", "vicreg_weak_nocoords", "simclr_weak_tau05",
                             "joint_fprsphere_l1", "joint_fprsphere_nat_l1",
                             "simclr_default_tau05", "lejepa_default", "dino_default") for s in (0, 1, 2)] + \
      ["simsort", "ceed", "huidurep"]          # external embeddings: stageA/ibl/emb_<name>.npy (zero-shot / released)


def features(E, L, y):
    Lc = L - L.mean(0)
    f = {"base": E, "iter3": build(E, L, "loc_iter3"),
         "oracle": np.concatenate([E / within_std(E, y), Lc / within_std(Lc, y)], 1)}
    sE = knn_scale(E)
    for sl in GRID:
        f[f"fixed{sl:g}"] = np.concatenate([E / sE, Lc / sl], 1)
    return f


def units(X, y):
    lab = HDBSCAN(min_cluster_size=DEFAULT[0]).fit_predict(X)
    return int((unit_accuracy(y, lab) >= 0.8).sum())


def score(E, L, y):
    f = features(E, L, y)
    vals = Parallel(n_jobs=len(f))(delayed(units)(X, y) for X in f.values())
    r = dict(zip(f, vals))
    r["sL_oracle_um"] = float(within_std(L - L.mean(0), y))
    return r


def main():
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    # ---- simulation (drifting session, drift-registered COM, as exp_fair_eval)
    cache = SpikeCache(ROOT / "stageA" / "drifting")
    sc = cache.sessions[cache.session_ids[0]]
    wf, xy, mask, lab = collect_views(EvalSpikeDataset(cache, origin="com"), max_n=20000)
    idx, y = lab["index"], lab["global_id"]
    com = np.asarray(sc.loc_com).copy()
    com[:, 1] -= estimate_drift(com[:, 1], np.asarray(sc.amp), np.asarray(sc.frame))
    L = com[idx]
    sim = res.setdefault("sim", {})
    for m, s in SIM:
        k = f"{m}_s{s}"
        if k in sim or not (run_dir(m, s) / "stage_a_results.json").exists():   # missing or still training
            continue
        enc, _ = load_encoder(str(run_dir(m, s) / "encoder.pt"), "cuda")
        sim[k] = score(std_pca(embed(enc, wf, xy, mask, "cuda")), L, y)
        print("sim", k, sim[k], flush=True)
        OUT.write_text(json.dumps(res, indent=1))
    mean = {f"fixed{sl:g}": np.mean([sim[k][f"fixed{sl:g}"] for k in sim]) for sl in GRID}
    best = max(mean, key=mean.get)
    res["sim_mean"], res["chosen"] = mean, best
    print("sim mean over encoders:", mean, "-> chosen", best, flush=True)

    # ---- IBL P4 (session_02), s_L fixed from the simulation
    ic = SpikeCache(ROOT / "stageA" / "ibl", sessions=[2])
    isc = ic.sessions[2]
    yi, Li = np.asarray(isc.global_id), np.asarray(isc.loc_com, np.float64)
    views = collect_views(EvalSpikeDataset(ic, origin="com"))
    ibl = res.setdefault("ibl", {})
    for m in IBL:
        if m in ibl:
            continue
        ext = ROOT / "stageA" / "ibl" / f"emb_{m}.npy"
        if ext.exists():
            E = np.load(ext)
        elif (ROOT / "stageA" / "ibl_runs" / m / "history.json").exists():     # written when training ends
            enc, _ = load_encoder(str(ROOT / "stageA" / "ibl_runs" / m / "encoder.pt"), "cuda")
            E = embed(enc, *views[:3], "cuda")
        else:
            continue
        ibl[m] = score(std_pca(np.asarray(E, np.float64)), Li, yi)
        print("ibl", m, ibl[m], flush=True)
        OUT.write_text(json.dumps(res, indent=1))
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
