"""
Retrain HuiduRep (authors' code, external/HuiduRep, AGPL-3.0, not copied here) FROM SCRATCH on the
stage-A simulation exported by export_ceed_format.py, then embed the 20 000 evaluation spikes.

The released train.ipynb does not ship its training data and fine-tunes from the released
checkpoint with num_layers=3, which does not match that checkpoint (4 layers). We therefore train
from scratch with the released architecture (num_layers=4, as used for inference) and the
notebook's optimisation settings: AdamW lr 4e-4, weight decay 1e-4, batch 1024, 32 epochs,
WarmupCosineLR with 4 warm-up epochs (warmup_start_lr 1e-5, eta_min 5e-6). The notebook's
scheduler assumes 16 steps per epoch; we use the actual number of steps per epoch.

  CUDA_VISIBLE_DEVICES=1 env -u LD_LIBRARY_PATH .venv/bin/python scripts/baselines/train_huidurep.py --seed 0

Output: stageA/runs_external/huidurep_s<seed>/final.pt and stageA/raw/emb_huidurepsim_s<seed>.npy
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HUIDU = ROOT / "external" / "HuiduRep"
sys.path.insert(0, str(HUIDU))
DATA = ROOT / "stageA" / "raw" / "ceed_data"
RAW = ROOT / "stageA" / "raw"


def model_ctor():
    from model.CMAES import CMAES
    return CMAES(T=0.2, mask_ratio=0.0, use_embedding=True, n_heads=4, m=0.99, use_avg_pool=True, K=4096,
                 embedding_dim=64, ff_dim=128, num_layers=4, dropout=0.1, moco_v3=True)


def main(a):
    import torch
    import torch.optim as optim
    from train.CMAES_trainer import CMAESTrainer
    from utils.CMAES_utils import initialize_weights
    from utils.scheduler_utils import WarmupCosineLR
    from utils.monitor_utils import inference_in_chunks
    import utils.spike_argument as _aug
    _aug.print = lambda *x, **k: None      # TorchSmartNoise.__call__ prints every noise tensor
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    out = ROOT / "stageA" / "runs_external" / f"huidurep_s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    # the authors' augmentation reads noise covariances from the hard-coded relative path
    # ./resources/dataset/ds/covariances/ (utils/spike_argument.py): run inside `out` with a link
    link = out / "resources" / "dataset" / "ds"
    link.parent.mkdir(parents=True, exist_ok=True)
    if not link.exists():
        link.symlink_to(DATA)
    import os
    os.chdir(out)

    # training dataset items are [channels, samples] (SpikeDataset permutes each view to
    # [samples, channels]); inference input is [N, samples, channels]
    train_x = np.load(DATA / "spikes_train.npy")                             # (N, 21, 121)
    train_y = np.load(DATA / "labels_train.npy")
    test_x = np.load(DATA / "spikes_test.npy").transpose(0, 2, 1).copy()
    test_y = np.load(DATA / "labels_test.npy")

    model = model_ctor()
    initialize_weights(model)
    opt = optim.AdamW(model.parameters(), weight_decay=1e-4, lr=4e-4)
    spe = math.ceil(len(train_x) / a.batch_size)
    sched = WarmupCosineLR(opt, warmup_epochs=4 * spe, max_epochs=a.epochs * spe,
                           warmup_start_lr=1e-5, eta_min=5e-6)
    t0 = time.time()
    if not (out / "final.pt").exists() or a.retrain:
        trainer = CMAESTrainer(model, optimizer=opt, train_dataset=train_x, val_dataset=None,
                               train_labels=train_y, val_labels=test_y, test_labels=list(np.unique(test_y)[:10]),
                               eval_epochs=10 ** 6, save_epochs=10 ** 6, batch_size=a.batch_size,
                               epochs=a.epochs, tensorboard=False, save_path=str(out), scheduler=sched,
                               total_steps=a.epochs * spe, valid=False)
        trainer.train()
        torch.save({"state_dict": model.state_dict()}, out / "final.pt")
    t_train = time.time() - t0
    model = model_ctor().to("cuda")
    model.load_state_dict(torch.load(out / "final.pt", map_location="cuda")["state_dict"])
    model.eval()
    with torch.no_grad():
        E = inference_in_chunks(model, torch.tensor(test_x, dtype=torch.float))
    E = np.asarray(E.cpu())
    np.save(RAW / f"emb_huidurepsim_s{a.seed}.npy", E.astype(np.float32))
    (out / "run.json").write_text(json.dumps(dict(seed=a.seed, epochs=a.epochs, steps_per_epoch=spe,
                                                  train_seconds=t_train, emb_shape=list(E.shape)), indent=1))
    print(f"huidurep s{a.seed}: trained {a.epochs} epochs in {t_train/60:.1f} min, embeddings {E.shape}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--retrain", action="store_true")
    main(ap.parse_args())
