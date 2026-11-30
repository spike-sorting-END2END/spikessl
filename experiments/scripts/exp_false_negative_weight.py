"""
How much of the InfoNCE repulsion falls on same-unit ("false") negatives?

For each trained contrastive encoder (SimCLR tau sweep, SimCLR-oracle, DCL), on the 20 000
evaluation spikes (un-augmented, one view per spike):
  z = normalise(proj(h)), the space the loss acts on, and the run's own training tau.
  For random batches of 256 spikes (same batch size as training), each anchor's negatives are all
  other spikes in the batch; the InfoNCE repulsion weight of negative j is
      w_j = exp(s_j / tau) / sum_k exp(s_k / tau)          (s = cosine similarity)
  share_same  = sum of w_j over negatives of the anchor's own unit (GT), averaged over anchors
  frac_same   = fraction of negatives that are same-unit (what share_same would be if all
                negatives were weighted equally)
  cos_same / cos_diff = mean cosine similarity to same-unit / other-unit negatives
  uniformity  = log E exp(-2 ||z_i - z_j||^2) over random pairs (Wang & Isola 2020; lower = more uniform)
  silhouette  = GT-label silhouette of h after std -> PCA-10 (the clustering space), 5000 spikes
Training used 6 views per spike (positives = other views of the same spike); here there are no
positives, so share_same is the share of the NEGATIVE term of the loss.

Also: share_same over training epochs for seed 0 of tau 0.1 and tau 0.5.

  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/exp_false_negative_weight.py
Output: stageA/analysis/false_negative_weight.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import collect_views, embed  # noqa: E402
from exp_fair_eval import std_pca  # noqa: E402
from spike_dataset import SpikeCache, EvalSpikeDataset  # noqa: E402
from train import load_encoder, load_projector  # noqa: E402

RUNS = {  # label -> (run-folder prefix, tag, seeds)
    "simclr tau0.05": ("simclr", "cmp6tau005", [0, 1, 2]),
    "simclr tau0.1": ("simclr", "cmp6", [0, 1, 2]),
    "simclr tau0.2": ("simclr", "cmp6tau02", [0, 1, 2]),
    "simclr tau0.5": ("simclr", "cmp6tau05", [0, 1, 2]),
    "simclr-oracle tau0.1": ("simclr-oracle", "cmp6", [0, 1, 2]),
    "dcl tau0.1": ("dcl", "cmp6", [0, 1, 2]),
}
EPOCHS = [1, 2, 5, 10, 20, 30]
OUT = ROOT / "stageA" / "analysis" / "false_negative_weight.json"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def run_dir(meth, tag, s):
    return ROOT / "stageA" / "runs" / f"{meth}_com_neuron_s{s}_{tag}"


@torch.no_grad()
def batch_stats(z, y, tau, n_batches=100, B=256, seed=0):
    rng = np.random.default_rng(seed)
    z = torch.as_tensor(z, device=DEV)
    y = torch.as_tensor(y, device=DEV)
    share, frac, cs, cd = [], [], [], []
    for _ in range(n_batches):
        i = torch.as_tensor(rng.choice(len(z), B, replace=False), device=DEV)
        zb, yb = z[i], y[i]
        s = zb @ zb.t()
        eye = torch.eye(B, dtype=torch.bool, device=DEV)
        same = (yb[:, None] == yb[None, :]) & ~eye
        w = torch.softmax((s / tau).masked_fill(eye, float("-inf")), 1)
        has = same.any(1)                                       # anchors with >= 1 same-unit negative
        share.append((w * same).sum(1)[has].mean().item())
        frac.append((same.sum(1).float() / (B - 1)).mean().item())
        cs.append(s[same].mean().item())
        cd.append(s[~same & ~eye].mean().item())
    return dict(share_same=float(np.mean(share)), frac_same=float(np.mean(frac)),
                cos_same=float(np.mean(cs)), cos_diff=float(np.mean(cd)))


@torch.no_grad()
def uniformity(z, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    zt = torch.as_tensor(z[rng.choice(len(z), n, replace=False)], device=DEV)
    d2 = torch.cdist(zt, zt).square()
    iu = torch.triu_indices(n, n, 1, device=DEV)
    return float(torch.log(torch.exp(-2 * d2[iu[0], iu[1]]).mean()).item())


def project(ckpt, wf, xy, mask):
    enc, cfg = load_encoder(str(ckpt), DEV)
    h = embed(enc, wf, xy, mask, DEV)
    proj = load_projector(str(ckpt), DEV)
    with torch.no_grad():
        z = torch.cat([proj(torch.as_tensor(h[k:k + 4096], device=DEV)) for k in range(0, len(h), 4096)])
    return h, F.normalize(z, dim=-1).cpu().numpy()


def main():
    cache = SpikeCache(ROOT / "stageA" / "drifting")
    wf, xy, mask, lab = collect_views(EvalSpikeDataset(cache, origin="com"), max_n=20000)
    y = np.asarray(lab["global_id"])
    rng = np.random.default_rng(0)
    sil_idx = rng.choice(len(y), 5000, replace=False)
    out = {"final": {}, "epochs": {}}
    for label, (meth, tag, seeds) in RUNS.items():
        rows = []
        for s in seeds:
            d = run_dir(meth, tag, s)
            tau = json.loads((d / "config.json").read_text())["model_kwargs"]["tau"]
            h, z = project(d / "encoder.pt", wf, xy, mask)
            r = batch_stats(z, y, tau)
            r.update(tau=tau, uniformity=uniformity(z),
                     silhouette_h=float(silhouette_score(std_pca(h)[sil_idx], y[sil_idx])))
            rows.append(r)
        out["final"][label] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        out["final"][label]["per_seed"] = rows
        print(label, {k: round(v, 4) for k, v in out["final"][label].items() if k != "per_seed"}, flush=True)
    for label in ("simclr tau0.1", "simclr tau0.5", "simclr-oracle tau0.1"):
        meth, tag, _ = RUNS[label]
        d = run_dir(meth, tag, 0)
        tau = json.loads((d / "config.json").read_text())["model_kwargs"]["tau"]
        out["epochs"][label] = {}
        for ep in EPOCHS:
            h, z = project(d / f"encoder_ep{ep:03d}.pt", wf, xy, mask)
            r = batch_stats(z, y, tau, n_batches=30)
            r["silhouette_h"] = float(silhouette_score(std_pca(h)[sil_idx], y[sil_idx]))
            out["epochs"][label][ep] = r
            print(f"  {label} epoch {ep}: share_same {r['share_same']:.3f} cos_same {r['cos_same']:.3f} "
                  f"cos_diff {r['cos_diff']:.3f} silhouette {r['silhouette_h']:.3f}", flush=True)
    OUT.write_text(json.dumps(out, indent=1))

    print("\nvariant                tau   frac_same share_same  cos_same cos_diff uniformity silhouette(h)")
    for label, r in out["final"].items():
        print(f"{label:22s} {r['tau']:4.2f}  {r['frac_same']:8.3f}  {r['share_same']:9.3f}  {r['cos_same']:8.3f} "
              f"{r['cos_diff']:8.3f} {r['uniformity']:9.3f}  {r['silhouette_h']:8.3f}")


if __name__ == "__main__":
    main()
