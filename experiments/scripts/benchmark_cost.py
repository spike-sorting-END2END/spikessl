"""
Training speed, inference cost and stability-free timings, measured on one otherwise idle GPU.

Training (per objective, the views of our method's comparison: default cmp6 views; our method: weak views):
  2 epochs on the simulated training set (31,480 spikes, batch 256); throughput = spikes / s of epoch 2
  (epoch 1 includes data-loader start-up); peak GPU memory (torch.cuda.max_memory_allocated).
  Time to reach a clustering level = (epoch at which HDBSCAN units first reach 90% of the run's final value,
  from stageA/analysis/train_dynamics.json) x measured seconds per epoch.
Inference (trained encoders): embedding throughput (spikes / s, batch 1024, after warm-up) and peak memory on
  the 20,000 simulated evaluation spikes; full pipeline time = embedding + std-PCA-10 + HDBSCAN (default) for
  20,000 simulated and 80,000 IBL spikes. Parameter count of the encoder.

  CUDA_VISIBLE_DEVICES=6 env -u LD_LIBRARY_PATH .venv/bin/python scripts/benchmark_cost.py
Output: stageA/analysis/benchmark_cost.json
"""
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    sys.path.insert(0, str(p))
OUT = ROOT / "stageA" / "analysis" / "benchmark_cost.json"
WEAK = dict(R_local=70.0, C_local=16, strong=dict(drift=15.0, origin_noise=4.0))
# label -> (method, train kwargs, trained run for inference, dynamics key)
CFG = {
    "VICReg (our method, weak views)": ("vicreg", dict(view_kwargs=WEAK), "runs/vicreg_com_neuron_s0_cmp6weak", None),
    "VICReg": ("vicreg", {}, "runs/vicreg_com_neuron_s0_cmp6", "vicreg"),
    "LeJEPA": ("lejepa", dict(lamb=0.05), "runs/lejepa_com_neuron_s0_cmp6", "lejepa"),
    "DINO": ("dino", {}, "runs/dino_com_neuron_s0_cmp6", "dino"),
    "SimCLR tau 0.1": ("simclr", dict(tau=0.1), "runs/simclr_com_neuron_s0_cmp6", "simclr-tau0.1"),
    "SimCLR tau 0.5": ("simclr", dict(tau=0.5), "runs/simclr_com_neuron_s0_cmp6tau05", "simclr-tau0.5"),
    "VICReg weak, d = 64": (None, None, "runs_scaling/M_vicreg_d64_s0", None),
    "VICReg weak, d = 256": (None, None, "runs_scaling/M_vicreg_d256_s0", None),
}


def train_speed(method, kw):
    from train import train
    torch.cuda.reset_peak_memory_stats()
    with tempfile.TemporaryDirectory() as d:
        train(ROOT / "stageA" / "drifting", d, method=method, origin="com", epochs=2, seed=0, keep_every=0, **kw)
        hist = json.loads((Path(d) / "history.json").read_text())
        n = json.loads((Path(d) / "config.json").read_text())["n_train_spikes"]
    sec = hist[-1]["seconds"]
    return dict(train_spikes_per_s=n / sec, sec_per_epoch=sec, train_peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9)


def time_to_level(key, sec_per_epoch):
    dy = json.loads((ROOT / "stageA" / "analysis" / "train_dynamics.json").read_text()).get(key)
    if not dy:
        return None
    out = []
    for s, eps in dy.items():
        e = sorted(eps, key=int)
        final = eps[e[-1]]["hdb_units"]
        if final <= 0:
            continue
        first = next(int(x) for x in e if eps[x]["hdb_units"] >= 0.9 * final)
        out.append(first)
    return None if not out else dict(epochs_to_90pct=float(np.mean(out)), minutes_to_90pct=float(np.mean(out)) * sec_per_epoch / 60)


def inference(run, sim, ibl):
    from sklearn.cluster import HDBSCAN
    from evaluate import embed
    from exp_fair_eval import std_pca
    from train import load_encoder
    enc, _ = load_encoder(str(ROOT / "stageA" / run / "encoder.pt"), "cuda")
    n_par = sum(p.numel() for p in enc.parameters())
    embed(enc, *[a[:2048] for a in sim], "cuda")                     # warm-up
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t = time.time(); E = embed(enc, *sim, "cuda"); torch.cuda.synchronize(); te = time.time() - t
    mem = torch.cuda.max_memory_allocated() / 1e9
    r = dict(params_m=n_par / 1e6, infer_spikes_per_s=len(E) / te, infer_peak_mem_gb=mem)
    for name, data in (("sim20k", sim), ("ibl80k", ibl)):
        t = time.time()
        E = embed(enc, *data, "cuda")
        HDBSCAN(min_cluster_size=20).fit_predict(std_pca(np.asarray(E, np.float64)))
        r[f"pipeline_s_{name}"] = time.time() - t
    return r


def main():
    from evaluate import collect_views
    from spike_dataset import SpikeCache, EvalSpikeDataset
    sim = collect_views(EvalSpikeDataset(SpikeCache(ROOT / "stageA" / "drifting"), origin="com"), max_n=20000)[:3]
    ibl = collect_views(EvalSpikeDataset(SpikeCache(ROOT / "stageA" / "ibl", sessions=[2]), origin="com"))[:3]
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for label, (method, kw, run, dkey) in CFG.items():
        if label in res or not (ROOT / "stageA" / run / "encoder.pt").exists():
            continue
        r = {}
        if method is not None:
            r.update(train_speed(method, kw))
            if dkey:
                r["time_to_90pct"] = time_to_level(dkey, r["sec_per_epoch"])
        r.update(inference(run, sim, ibl))
        res[label] = r
        OUT.write_text(json.dumps(res, indent=1))
        print(label, r, flush=True)


if __name__ == "__main__":
    main()
