"""
SimSort (Zhang et al. 2025, NeurIPS; github.com/SimSortTool/SimSort-Tetrode, release v1.0.0) embeddings of
the IBL test split, with the authors' released identifier (extractor_bbp_L1-L5-8192: GRU, 512-d, trained by a
triplet loss on simulated BBP tetrode data only, i.e. zero-shot on IBL).

Preprocessing copied from the authors' IBL script (model/compare_with_ceed.py):
  samples 20:70 of the 121-sample CEED snippet; 4 channels around the peak (peak - 2 .. peak + 1; their
  11-channel file has the peak at index 5, ours has 21 channels with the peak at index 10 -> channels 8..11);
  transpose to (time, channel); per-batch SVD reconstruction (utils.tool.reconstruct, see below); GRU final
  hidden state.

Batch order matters: the SVD reconstruction is computed over each batch of 128 spikes. The data file is sorted
by unit (200 consecutive spikes per unit), so batches in file order contain one or two units and the rank-5
reconstruction pulls spikes of a unit together using the unit grouping, i.e. label information. SimSort's own
IBL script also batches unit-sorted spikes. We therefore export
  emb_simsort         as in SimSort's sorting pipeline (task/exp_sorting.py: RepresentationExtractor.test): k = 8,
                      batches of 256 spikes that mix units (their batches follow detection time; ours: spikes
                      shuffled with a fixed seed, then put back in file order)                     (used in our tables)
  emb_simsort_k5      k = 5, batches of 128 (their IBL script's settings), units mixed
  emb_simsort_grouped k = 5, batches of 128 in file order, as in their IBL script (compare_with_ceed.py)  (leakage)

  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=6 .venv/bin/python scripts/ibl/embed_simsort_ibl.py
Output: stageA/ibl/emb_simsort.npy, emb_simsort_grouped.npy (same spike order as session_02 = spikes_test.npy)
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / "external" / "simsort" / "repo" / "model"
CKPT = ROOT / "external" / "simsort" / "models" / "extractor" / "extractor_bbp_L1-L5-8192" / "saved_models" / "checkpoint.pth"
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("simsort_gru", REPO / "model" / "GRU.py")   # the file only;
_mod = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_mod)           # the package __init__
GRU = _mod.GRU                                                                           # imports spikeforest


def reconstruct(data, k=8):
    """Verbatim copy of SimSort utils/tool.py::reconstruct (rank-k SVD reconstruction of a batch; importing
    utils.tool would pull in spikeforest)."""
    data_trans = data.view(data.size(0), -1)
    data_centered = data_trans - data_trans.mean(dim=1, keepdim=True)
    u, d, v = torch.svd(data_centered)
    u_k = u[:, :k]
    d_k = torch.diag(d[:k])
    v_k = v[:, :k]
    data_reconstructed = torch.mm(torch.mm(u_k, d_k), v_k.t())
    return data_reconstructed.view(data.size())


def main():
    X = np.load(ROOT / "external" / "CEED-data" / "IBL_400neuron_200spike_dataset" / "spikes_test.npy")
    peak = X.shape[1] // 2                                   # 10 for 21 channels
    X = np.ascontiguousarray(X[:, peak - 2:peak + 2, 20:70].transpose(0, 2, 1), dtype=np.float32)  # (N, 50, 4)
    dev = "cuda"
    model = GRU(input_size=4, hidden_size=512, num_layers=1).to(dev)
    model.load_state_dict(torch.load(CKPT, map_location=dev, weights_only=True)["model_state_dict"])
    model.eval()
    def run(order, k, bs):
        out = np.zeros((len(X), 512), np.float32)
        with torch.no_grad():
            for s in range(0, len(X), bs):
                j = order[s:s + bs]
                x = reconstruct(torch.from_numpy(X[j]).to(dev), k=k)
                out[j] = model(x).cpu().numpy()
        return out
    mixed = np.random.default_rng(0).permutation(len(X))
    for name, order, k, bs in (("simsort", mixed, 8, 256),                 # as in their sorting pipeline
                               ("simsort_k5", mixed, 5, 128),              # their IBL script's k / batch, mixed
                               ("simsort_grouped", np.arange(len(X)), 5, 128)):   # their IBL script (unit-sorted)
        E = run(order, k, bs)
        np.save(ROOT / "stageA" / "ibl" / f"emb_{name}.npy", E)
        print(name, E.shape, "finite", np.isfinite(E).all())

if __name__ == "__main__":
    main()
