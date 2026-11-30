"""
X5 of docs/workshop-arxiv-mechanism/arxiv_v2_content_plan.md (prediction P9 of T4): are DINO's errors concentrated on the
units with the highest and lowest firing rates?
Existing DINO runs on stageA/drifting (dino_com_neuron_s{0-4}_cmp6, 30 epochs, K = 256 prototypes) and, for X4,
any run folder given on the command line. For every unit of the evaluation recording:
  rate        true firing rate (spikes in the uncapped cache stageA/drifting_full / 600 s); the training cache
              stageA/drifting keeps at most 500 spikes per unit, so its training distribution is near balanced
  n_train     spikes of the unit in the training cache
  protos      prototypes (teacher head argmax) holding >= 10% of the unit's spikes (split if > 1)
  shared      the unit's main prototype is also the main prototype of another unit (merged)
  hdb_acc     HDBSCAN default per-unit accuracy on h (fair_eval protocol: std -> PCA-10 -> std)
Summary: these quantities by firing-rate tercile, and Spearman correlations with the rate.

  CUDA_VISIBLE_DEVICES=6 env -u LD_LIBRARY_PATH .venv/bin/python scripts/theory/dino_by_rate.py [run_dir cache ...]
Output stageA/analysis/dino_by_rate.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts"):
    sys.path.insert(0, str(p))
OUT = ROOT / "stageA" / "analysis" / "dino_by_rate.json"


def rates(full=ROOT / "stageA" / "drifting_full"):
    g = np.load(full / "session_00" / "global_id.npy")
    return {int(u): c / 600.0 for u, c in zip(*np.unique(g, return_counts=True))}


def analyse(run, cache, rate):
    from evaluate import collect_views, embed
    from exp_fair_eval import std_pca, DEFAULT
    from models import DINOHead
    from sklearn.cluster import HDBSCAN
    from evaluate import unit_accuracy
    from spike_dataset import EvalSpikeDataset, SpikeCache
    from train import load_encoder
    from scipy.stats import spearmanr
    ck = torch.load(Path(run) / "encoder.pt", map_location="cuda", weights_only=False)
    enc, cfg = load_encoder(str(Path(run) / "encoder.pt"), "cuda")
    K = ck["head"]["prototypes"].shape[0]
    head = DINOHead(enc.embed_dim, K).cuda().eval()
    head.load_state_dict(ck["head"])
    c = SpikeCache(cache)
    wf, xy, mask, lab = collect_views(EvalSpikeDataset(c, origin="com"), max_n=20000)
    y = np.asarray(lab["global_id"])
    H = embed(enc, wf, xy, mask, "cuda")
    with torch.no_grad():
        a = head(torch.from_numpy(H).cuda()).argmax(1).cpu().numpy()
    acc = unit_accuracy(y, HDBSCAN(min_cluster_size=DEFAULT[0]).fit_predict(std_pca(H)))
    units = np.unique(y)
    gtr = np.asarray(c.sessions[c.session_ids[0]].global_id)
    main = {}
    rows = []
    for u in units:
        cnt = np.bincount(a[y == u], minlength=K) / (y == u).sum()
        main[u] = int(cnt.argmax())
        rows.append(dict(unit=int(u), rate=rate.get(int(u), np.nan), n_train=int((gtr == u).sum()),
                         protos=int((cnt >= 0.1).sum()), main_frac=float(cnt.max())))
    owners = {}
    for u, m in main.items():
        owners.setdefault(m, []).append(u)
    for r, ac in zip(rows, acc):
        r["shared"] = int(len(owners[main[r["unit"]]]) > 1)
        r["hdb_acc"] = float(ac)
    R = np.array([r["rate"] for r in rows])
    out = dict(run=str(run), cache=str(cache), K=int(K), protos_used=int(len(np.unique(a))),
               units_ge80=int((acc >= 0.8).sum()), rows=rows)
    terc = np.quantile(R, [1 / 3, 2 / 3])
    grp = np.digitize(R, terc)
    out["by_tercile"] = {str(g): {k: float(np.mean([r[k] for r, gg in zip(rows, grp) if gg == g]))
                                  for k in ("rate", "n_train", "protos", "shared", "hdb_acc")} for g in range(3)}
    out["spearman_rate"] = {k: float(spearmanr(R, [r[k] for r in rows]).correlation)
                            for k in ("protos", "shared", "hdb_acc", "main_frac")}
    print(Path(run).name, "protos used", out["protos_used"], "units>=0.8", out["units_ge80"],
          "by tercile", {g: {k: round(v, 2) for k, v in d.items()} for g, d in out["by_tercile"].items()},
          "spearman", {k: round(v, 2) for k, v in out["spearman_rate"].items()}, flush=True)
    return out


def main(args):
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    rate = rates()
    jobs = ([(args[i], args[i + 1]) for i in range(0, len(args), 2)] if args else
            [(ROOT / "stageA" / "runs" / f"dino_com_neuron_s{s}_cmp6", ROOT / "stageA" / "drifting") for s in range(5)])
    for run, cache in jobs:
        key = f"{Path(run).name}@{Path(cache).name}"
        if key not in res:
            res[key] = analyse(run, cache, rate)
            OUT.write_text(json.dumps(res, default=float))


if __name__ == "__main__":
    main(sys.argv[1:])
