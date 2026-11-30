"""
Zero-shot embeddings of the 20 000 stage-A evaluation spikes with the AUTHORS' released
checkpoints (trained on IBL Neuropixels data), using the same input format as the IBL dataset
(21 channels in probe-index order centred on the peak channel, 121 samples, peak at 42).
Snippets come from scripts/baselines/build_raw_drifting.py (noise-normalised traces).

  CEED     (external/ceed-venv)  : external/ceed-venv/bin/python scripts/baselines/embed_ceed_huidurep.py ceed
  HuiduRep (.venv)               : .venv/bin/python scripts/baselines/embed_ceed_huidurep.py huidurep

Optional --match-scale: rescale snippets so the median peak-channel ptp equals the IBL test set's.
Output: stageA/raw/emb_<model>[_scaled].npy  (aligned with eval_spikes.npz)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "stageA" / "raw"
IBL = ROOT / "external" / "CEED-data" / "IBL_400neuron_200spike_dataset"


def load_snippets(match_scale):
    X = np.load(RAW / "eval_spikes.npz")["snippets"].astype(np.float32)
    if match_scale:
        ibl = np.asarray(np.load(IBL / "spikes_test.npy", mmap_mode="r")[:5000])
        s = np.median(np.ptp(ibl[:, 10], -1)) / np.median(np.ptp(X[:, 10], -1))
        print(f"rescale factor {s:.3f}")
        X = X * s
    return X


def ceed(X):
    sys.path.insert(0, str(ROOT / "external" / "CEED"))
    from ceed.models.ceed import CEED
    m = CEED(num_extra_chans=5)
    m.load(str(ROOT / "external" / "CEED-data" / "model_ckpts" / "400neur_11c_200s_new"))
    return np.asarray(m.transform(X))


def huidurep(X):
    import torch
    sys.path.insert(0, str(ROOT / "external" / "HuiduRep"))
    from model.CMAES import CMAES
    from utils.CMAES_utils import load_model
    from utils.monitor_utils import inference_in_chunks
    torch.manual_seed(42)
    model = CMAES(T=0.2, mask_ratio=0.0, use_embedding=True, n_heads=4, m=0.99, use_avg_pool=True, K=4096,
                  embedding_dim=64, ff_dim=128, num_layers=4, dropout=0.1, moco_v3=True).to("cuda")
    model = load_model(model, str(ROOT / "external" / "HuiduRep" / "resources" / "checkpoint" / "HuiduRep.pt")).to("cuda")
    model.eval()
    with torch.no_grad():
        E = inference_in_chunks(model, torch.tensor(X).permute(0, 2, 1).contiguous())
    return np.asarray(E.cpu() if hasattr(E, "cpu") else E)


if __name__ == "__main__":
    name = sys.argv[1]
    scaled = "--match-scale" in sys.argv
    X = load_snippets(scaled)
    E = {"ceed": ceed, "huidurep": huidurep}[name](X)
    out = RAW / f"emb_{name}{'_scaled' if scaled else ''}.npy"
    np.save(out, E.astype(np.float32))
    print(f"{name}: embeddings {E.shape} -> {out}")
