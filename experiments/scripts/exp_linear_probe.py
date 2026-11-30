"""
Linear probe for the decoupled evaluation (docs/notes/aaai-neuroai-workshop.md §4.4): is unit identity
linearly readable from h?  Same evaluation spikes as exp_fair_eval (simulated drifting session, com origin).

  splits   random : each unit's spikes split in half at random (as experiments.md E12)
           time   : first 80% of the recording -> train, last 20% -> test (drift between train and test)
  features raw    : h (128-d), standardised
           pca10  : standardised PCA-10 of h (what HDBSCAN / GMM see)
  probe    multinomial logistic regression (lbfgs, C = 1), accuracy on the held-out part

  OPENBLAS_NUM_THREADS=8 env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=6 .venv/bin/python scripts/exp_linear_probe.py
Output: stageA/analysis/linear_probe.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    sys.path.insert(0, str(p))
from evaluate import collect_views, embed  # noqa: E402
from exp_fair_eval import std_pca, run_dir  # noqa: E402
from spike_dataset import SpikeCache, EvalSpikeDataset  # noqa: E402
from train import load_encoder  # noqa: E402

OUT = ROOT / "stageA" / "analysis" / "linear_probe.json"
OBJ = ("vicreg", "lejepa", "lejepa-weak", "dino", "simclr", "simclr-tau0.5", "vicreg-weak", "nat-N", "nat-1000", "nat-400", "nat-100", "nat-sup",
       "vicreg-noproj", "vicreg-regh", "vicreg-invh", "lejepa-noproj", "lejepa-regh", "lejepa-invh")
SETS = ("", "-augnopos", "-augceed", "-nc", "-ncaugnopos", "-ncaugceed")
SEEDS = (0, 1, 2)


def probe(X, y, tr):
    clf = LogisticRegression(max_iter=3000).fit(X[tr], y[tr])
    return float(clf.score(X[~tr], y[~tr]))


def main():
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    cache = SpikeCache(ROOT / "stageA" / "drifting")
    wf, xy, mask, lab = collect_views(EvalSpikeDataset(cache, origin="com"), max_n=20000)
    y, frame = lab["global_id"], lab["frame"]
    rng = np.random.default_rng(0)
    rand = np.zeros(len(y), bool)                       # random half of every unit -> train
    for u in np.unique(y):
        i = np.flatnonzero(y == u)
        rand[rng.permutation(i)[: len(i) // 2]] = True
    time = frame < np.quantile(frame, 0.8)
    keep = np.isin(y, np.intersect1d(y[time], y[~time]))   # time split: units present on both sides
    splits = {"random": (np.ones(len(y), bool), rand), "time": (keep, time)}

    for m in OBJ:
        for st in SETS:
            for s in SEEDS:
                key = f"{m}{st}_s{s}"
                try:
                    if key in res or not (run_dir(m + st, s) / "stage_a_results.json").exists():
                        continue
                except KeyError:                       # variant not registered for this objective
                    continue
                enc, _ = load_encoder(str(run_dir(m + st, s) / "encoder.pt"), "cuda")
                h = np.asarray(embed(enc, wf, xy, mask, "cuda"), np.float64)
                feats = {"raw": StandardScaler().fit_transform(h), "pca10": std_pca(h)}
                jobs = [(f, sp) for f in feats for sp in splits]
                acc = Parallel(n_jobs=len(jobs))(
                    delayed(probe)(feats[f][splits[sp][0]], y[splits[sp][0]], splits[sp][1][splits[sp][0]])
                    for f, sp in jobs)
                res[key] = {f"{f}_{sp}": a for (f, sp), a in zip(jobs, acc)}
                print(key, res[key], flush=True)
                OUT.write_text(json.dumps(res, indent=1))

    keys = ("raw_random", "raw_time", "pca10_random", "pca10_time")
    print(f"\n{'run':22s} " + " ".join(f"{k:>14s}" for k in keys))
    for m in OBJ:
        for st in SETS:
            rs = [res[f"{m}{st}_s{s}"] for s in SEEDS if f"{m}{st}_s{s}" in res]
            if rs:
                print(f"{m + st:22s} " + " ".join(
                    f"{np.mean([r[k] for r in rs]):8.3f}±{np.std([r[k] for r in rs]):.3f}" for k in keys))


if __name__ == "__main__":
    main()
