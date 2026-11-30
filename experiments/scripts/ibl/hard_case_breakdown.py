"""
Where do models differ? Per-unit accuracy on IBL P4 (session_02, all 400 units, HDBSCAN default) broken
down by the hard cases of the sim audit (scripts/ibl/sim_audit.py):
  snr        template SNR bin: < 8 (half of the IBL units), 8-12, >= 12
  similar    the unit has a close (< 30 um) neighbour with full-template cosine >= 0.7 and ptp ratio <= 1.5
             (the B1 case: units the location block cannot separate and the waveform barely can)
Reported: units >= 0.8 and mean accuracy per group, embedding alone and + location iter3.
For the causal test (docs/notes/sim_v2.md): if sim v2 labels teach these cases, joint SupCon on v2 should
gain over v1 mainly in the low-SNR and similar-neighbour groups.

  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/ibl/hard_case_breakdown.py <models ...>
  model names: stageA/ibl_runs_hou/<name> or stageA/ibl_runs/<name>
Output: stageA/analysis/hard_case_breakdown.json (existing entries kept)
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import HDBSCAN

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts", ROOT / "scripts" / "ibl"):
    sys.path.insert(0, str(p))
from evaluate import collect_views, embed  # noqa: E402
from exp_fair_eval import std_pca, build, unit_accuracy, unit_templates, DEFAULT  # noqa: E402
from sim_audit import st_cos  # noqa: E402
from spike_dataset import SpikeCache, EvalSpikeDataset  # noqa: E402
from train import load_encoder  # noqa: E402

torch.set_num_threads(16)
CACHE = ROOT / "stageA" / "ibl"
OUT = ROOT / "stageA" / "analysis" / "hard_case_breakdown.json"
GROUPS_FILE = ROOT / "stageA" / "ibl_hou" / "hard_case_groups.json"


def groups(sc, y):
    if GROUPS_FILE.exists():
        return json.loads(GROUPS_FILE.read_text())
    units = np.unique(y)
    tmpl = unit_templates(sc, units, n_per=200)
    L = np.asarray(sc.loc_com, np.float64)
    C = np.array([L[y == u].mean(0) for u in units])
    snr = np.array([np.ptp(tmpl[u], 0).max() for u in units])
    D = np.linalg.norm(C[:, None] - C[None], axis=-1)
    similar = np.zeros(len(units), bool)
    for i in range(len(units)):
        for j in range(i + 1, len(units)):
            if D[i, j] < 30:
                pa, pb = snr[i], snr[j]
                if max(pa, pb) / min(pa, pb) <= 1.5 and st_cos(tmpl[units[i]], tmpl[units[j]]) >= 0.7:
                    similar[i] = similar[j] = True
    g = {"snr<8": units[snr < 8], "snr8-12": units[(snr >= 8) & (snr < 12)], "snr>=12": units[snr >= 12],
         "similar": units[similar], "not_similar": units[~similar]}
    g = {k: [int(u) for u in v] for k, v in g.items()}
    GROUPS_FILE.write_text(json.dumps(g))
    return g


def run_dir(m):
    d = ROOT / "stageA" / "ibl_runs_hou" / m
    return d if d.exists() else ROOT / "stageA" / "ibl_runs" / m


def main():
    sc = SpikeCache(CACHE, sessions=[2]).sessions[2]
    y = np.asarray(sc.global_id)
    L = np.asarray(sc.loc_com, np.float64)
    G = groups(sc, y)
    print({k: len(v) for k, v in G.items()}, flush=True)
    views = collect_views(EvalSpikeDataset(SpikeCache(CACHE, sessions=[2]), origin="com"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for m in sys.argv[1:]:
        enc, _ = load_encoder(str(run_dir(m) / "encoder.pt"))
        Ep = std_pca(np.asarray(embed(enc, *views[:3], dev), np.float64))
        r = {}
        for how in ("base", "loc_iter3"):
            lab = HDBSCAN(min_cluster_size=DEFAULT[0]).fit_predict(build(Ep, L, how))
            acc = dict(zip(np.unique(y), unit_accuracy(y, lab)))
            r[how] = {k: {"n": len(v), "ge80": int(sum(acc[u] >= 0.8 for u in v)),
                          "mean_acc": float(np.mean([acc[u] for u in v]))} for k, v in G.items()}
        res[m] = r
        OUT.write_text(json.dumps(res, indent=1))
        print(m, " | ".join(f"{how}: " + " ".join(f"{k} {v['ge80']}/{v['n']}" for k, v in r[how].items())
                            for how in r), flush=True)


if __name__ == "__main__":
    main()
