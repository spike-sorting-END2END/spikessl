"""
Retrain CEED (authors' code, external/CEED) on the stage-A simulation exported by
export_ceed_format.py, then embed the 20 000 evaluation spikes.

Settings = the released 400neur_11c_200s model: fc_encoder (MLP), out_dim 5, num_extra_chans 5
(11 channels), the authors' default augmentation probabilities, lr 1e-3, batch 256, Adam.
Epochs: authors' default 400 (pass --epochs to change; the value is recorded).

  CUDA_VISIBLE_DEVICES=1 env -u LD_LIBRARY_PATH external/ceed-venv/bin/python \
      scripts/baselines/train_ceed.py --seed 0 [--epochs 400]

Output: stageA/runs_external/ceed_s<seed>/<exp>/checkpoint.pth and
        stageA/raw/emb_ceedsim_s<seed>.npy (aligned with eval_spikes.npz)
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "external" / "CEED"))
DATA = ROOT / "stageA" / "raw" / "ceed_data"
RAW = ROOT / "stageA" / "raw"


def main(a):
    import torch
    from ceed.models.ceed import CEED
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    out = ROOT / "stageA" / "runs_external" / f"ceed_s{a.seed}"
    exp = f"sim_e{a.epochs}"
    out.mkdir(parents=True, exist_ok=True)
    m = CEED(model_arch="fc_encoder", out_dim=5, proj_dim=5, num_extra_chans=5, gpu=0)
    t0 = time.time()
    if not (out / exp / "checkpoint.pth").exists() or a.retrain:
        m.train(data_dir=str(DATA), exp_name=exp, log_dir=str(out / "logs"), ckpt_dir=str(out),
                gpu=0, epochs=a.epochs, lr=1e-3, batch_size=256)
    t_train = time.time() - t0
    m.load(str(out / exp))
    X = np.load(DATA / "spikes_test.npy")
    E = np.asarray(m.transform(X))
    np.save(RAW / f"emb_ceedsim_s{a.seed}.npy", E.astype(np.float32))
    (out / "run.json").write_text(json.dumps(dict(seed=a.seed, epochs=a.epochs, train_seconds=t_train,
                                                  emb_shape=list(E.shape)), indent=1))
    print(f"ceed s{a.seed}: trained {a.epochs} epochs in {t_train/60:.1f} min, embeddings {E.shape}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--retrain", action="store_true")
    main(ap.parse_args())
