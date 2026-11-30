"""
k-means given the true K (400) on the IBL test split (session_02), as on the simulation (exp_kmeans_eval):
std -> PCA-10 -> std of h, sklearn KMeans(n_init 10), units with Hungarian accuracy >= 0.8.

Representations: released models (stageA/ibl/emb_<name>.npy: ceed, huidurep, simsort) and our runs
(stageA/ibl_runs/<name>_s<seed>/encoder.pt); names without a finished run are skipped, re-running adds them.

  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=16 .venv/bin/python scripts/ibl/ibl_kmeans.py
Output: stageA/analysis/ibl_kmeans.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts"):
    sys.path.insert(0, str(p))
OUT = ROOT / "stageA" / "analysis" / "ibl_kmeans.json"
EXT = ["ceed", "huidurep", "simsort"]
RUNS = ["simclr_default", "simclr_default_tau05", "simclr_weak_tau05", "dino_default", "lejepa_default",
        "lejepa_weak", "vicreg_default", "vicreg_weak"]


def main():
    from evaluate import collect_views, embed, unit_accuracy
    from exp_fair_eval import std_pca
    from spike_dataset import SpikeCache, EvalSpikeDataset
    from train import load_encoder
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    ic = SpikeCache(ROOT / "stageA" / "ibl", sessions=[2])
    y = np.asarray(ic.sessions[2].global_id)
    views = None
    jobs = [(n, ROOT / "stageA" / "ibl" / f"emb_{n}.npy") for n in EXT] + \
           [(f"{m}_s{s}", ROOT / "stageA" / "ibl_runs" / f"{m}_s{s}") for m in RUNS for s in (0, 1, 2)]
    for key, src in jobs:
        if key in res:
            continue
        if src.suffix == ".npy":
            if not src.exists():
                continue
            E = np.load(src)
        else:
            if not (src / "history.json").exists():
                continue
            if views is None:
                views = collect_views(EvalSpikeDataset(ic, origin="com"))
            enc, _ = load_encoder(str(src / "encoder.pt"), "cpu")
            E = embed(enc, *views[:3], "cpu")
        X = std_pca(np.asarray(E, np.float64))
        lab = KMeans(400, n_init=10, random_state=0).fit_predict(X)
        res[key] = int((unit_accuracy(y, lab) >= 0.8).sum())
        print(key, res[key], flush=True)
        OUT.write_text(json.dumps(res, indent=1))
    for m in EXT + RUNS:
        v = [res[k] for k in res if k == m or k.rsplit("_s", 1)[0] == m]
        if v:
            print(f"{m:24s} n={len(v)} k-means units {np.mean(v):.1f} +- {np.std(v):.1f}")


if __name__ == "__main__":
    main()
