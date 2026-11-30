"""
IBL P4 by template SNR (appendix table): units recovered (accuracy >= 0.8) by HDBSCAN with K unknown, VICReg-LV,
embedding alone and with the location block at the fixed scale s_L = 5 um (as loc_fixed_scale.py), 3 seeds.
Groups (hard_case_breakdown.py): template peak-to-peak in noise s.d. < 8, 8-12, >= 12; units with a similar
neighbour (< 30 um, template cosine >= 0.7, ptp ratio <= 1.5).

  CUDA_VISIBLE_DEVICES=4 env -u LD_LIBRARY_PATH .venv/bin/python scripts/ibl/snr_breakdown.py
Output: stageA/analysis/snr_breakdown.json
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.cluster import HDBSCAN
ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts", ROOT / "scripts" / "ibl"):
    sys.path.insert(0, str(p))
from evaluate import collect_views, embed  # noqa: E402
from exp_fair_eval import std_pca, knn_scale, unit_accuracy, DEFAULT  # noqa: E402
from hard_case_breakdown import groups  # noqa: E402
from spike_dataset import SpikeCache, EvalSpikeDataset  # noqa: E402
from train import load_encoder  # noqa: E402

CACHE = ROOT / "stageA" / "ibl"
sc = SpikeCache(CACHE, sessions=[2]).sessions[2]
y = np.asarray(sc.global_id); L = np.asarray(sc.loc_com, np.float64)
G = groups(sc, y)
views = collect_views(EvalSpikeDataset(SpikeCache(CACHE, sessions=[2]), origin="com"))
out = {"groups": {k: len(v) for k, v in G.items()}}
for s in (0, 1, 2):
    enc, _ = load_encoder(str(ROOT / "stageA" / "ibl_runs" / f"vicreg_weak_s{s}" / "encoder.pt"), "cuda")
    E = std_pca(np.asarray(embed(enc, *views[:3], "cuda"), np.float64))
    feats = {"base": E, "fixed5": np.concatenate([E / knn_scale(E), (L - L.mean(0)) / 5.0], 1)}
    r = {}
    for how, X in feats.items():
        acc = dict(zip(np.unique(y), unit_accuracy(y, HDBSCAN(min_cluster_size=DEFAULT[0]).fit_predict(X))))
        r[how] = {k: int(sum(acc[u] >= 0.8 for u in v)) for k, v in G.items()}
        r[how]["all"] = int(sum(a >= 0.8 for a in acc.values()))
    out[f"s{s}"] = r
    print(s, r, flush=True)
(ROOT / "stageA" / "analysis" / "snr_breakdown.json").write_text(json.dumps(out, indent=1))
