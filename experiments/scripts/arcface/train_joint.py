"""
Joint training: supervised identity structure from simulation + self-supervised adaptation to real data.

  L = L_sup(simulated, GT unit labels)  +  lambda * L_VICReg(real, unlabeled)
  L_sup = ArcFace on h (default, --sup arcface) or SupCon on the projector output z (--sup supcon;
          the simulated loader then draws P x K = 64 x 4 batches, train.PKBatchSampler)
  Controls (future_work.md 1.1):
    --sup vicreg        A1: simulated branch WITHOUT labels (VICReg on its own projector, random batches):
                        same data as joint SupCon, only the labels are removed
    --sup arcface-proj  A3: ArcFace on the output of its own projector (128 -> 512, as arcface --proj):
                        same loss as joint_l1, moved from h to z

One shared SpikeEncoder. Each step takes one batch from stageA/sim_train (8 simulated recordings,
~757 labelled units; ArcFace head directly on the encoder output h) and one batch from the IBL training split
stageA/ibl/session_00 (labels never used; VICReg projector + loss). Same views for both (COM origin,
weak views: local 70 um / 16 channels, drift 15, origin noise 4).
An epoch = one pass over the simulated data; the IBL loader cycles (8 sim epochs ~ 31 IBL epochs,
close to the 30 epochs of the IBL-only VICReg runs).

The checkpoint has the train.py format, written to stageA/ibl_runs/joint_l<lambda>_s<seed>/, so that
scripts/ibl/eval_ibl.py (IBL test split) and scripts/arcface/eval_open_set.py (simulated test
recording) evaluate it like any other encoder.

  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/arcface/train_joint.py 0 [--lam 1.0]
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models import ArcFace, Contrastive, VICReg, FixedPrototypeRegression, NAT, effective_rank  # noqa: E402
from spike_dataset import SpikeCache, SSLSpikeDataset, worker_init_fn  # noqa: E402
from train import PKBatchSampler, cosine, to_device  # noqa: E402

WEAK = dict(R_local=70.0, C_local=16, strong=dict(drift=15.0, origin_noise=4.0))

ap = argparse.ArgumentParser()
ap.add_argument("seed", type=int)
ap.add_argument("--lam", type=float, default=1.0)
ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--arc-s", type=float, default=30.0)
ap.add_argument("--arc-m", type=float, default=0.2)
ap.add_argument("--sup", choices=["arcface", "supcon", "vicreg", "arcface-proj", "fpr-sphere"], default="arcface",
                help="fpr-sphere = supervised NAT: every simulated unit has a fixed target on the unit sphere")
ap.add_argument("--real", choices=["vicreg", "nat"], default="vicreg",
                help="real-data branch. nat: Noise As Targets with per-batch Hungarian re-assignment, one target per\n"
                     "real training spike, sharing the projector and the unit sphere of --sup fpr-sphere; its loss is\n"
                     "scaled to the same MSE-to-target form, 1/2 |z_hat - t|^2 = 1 - cos")
ap.add_argument("--tau", type=float, default=0.1, help="supcon temperature")
ap.add_argument("--inv-only", action="store_true",
                help="real-data VICReg keeps only the invariance term (var_w = cov_w = 0): no explicit\n                anti-collapse term; only the shared encoder + simulated ArcFace keep h informative")
ap.add_argument("--hou-split", choices=["rand", "depth"], default=None,
                help="HOU held-out-unit test: IBL branch uses group A of stageA/ibl_hou/splits.json only; "
                     "output to stageA/ibl_runs_hou/hou_<split>_<name>")
ap.add_argument("--sim", choices=["v1", "v2"], default="v1",
                help="simulated training set: v1 stageA/sim_train, v2 stageA/sim_train_v2 (IBL-matched, "
                     "docs/notes/sim_v2.md); v2 adds the suffix _simv2 to the run name")
a = ap.parse_args()

torch.manual_seed(a.seed)
dev = "cuda"
tag = "" if a.sup == "arcface" else "_" + {"arcface-proj": "arcproj", "fpr-sphere": "fprsphere"}.get(a.sup, a.sup)
tag += "_nat" if a.real == "nat" else ""
assert a.real == "vicreg" or (a.sup == "fpr-sphere" and not a.inv_only), "--real nat needs --sup fpr-sphere"
name = f"joint{tag}{'_inv' if a.inv_only else ''}_l{a.lam:g}{'_simv2' if a.sim == 'v2' else ''}_s{a.seed}"
hou_units = None
if a.hou_split:
    hou_units = json.loads((ROOT / "stageA" / "ibl_hou" / "splits.json").read_text())[a.hou_split]["A"]
    name = f"hou_{a.hou_split}_{name}"
out = ROOT / "stageA" / ("ibl_runs_hou" if a.hou_split else "ibl_runs") / name
out.mkdir(parents=True, exist_ok=True)


def loader(cache, seed, pk=None, units=None):
    ds = SSLSpikeDataset(cache, time_range=None, origin="com", n_local=4, seed=seed, units=units, **WEAK)
    kw = dict(num_workers=4, collate_fn=ds.collate_fn, worker_init_fn=worker_init_fn,
              persistent_workers=True, pin_memory=True)
    if pk is None:
        return ds, DataLoader(ds, batch_size=256, shuffle=True, drop_last=True, **kw)
    units = np.array([cache.sessions[int(s)].global_id[int(i)] for s, i in ds.index])
    return ds, DataLoader(ds, batch_sampler=PKBatchSampler(units, *pk, len(ds) // 256, seed), **kw)


sim_cache = SpikeCache(ROOT / "stageA" / ("sim_train" if a.sim == "v1" else "sim_train_v2"))
real_cache = SpikeCache(ROOT / "stageA" / "ibl", sessions=[0])
sim_ds, sim_dl = loader(sim_cache, a.seed, pk=(64, 4) if a.sup == "supcon" else None)
real_ds, real_dl = loader(real_cache, a.seed + 1000, units=hou_units)
T = sim_cache.sessions[sim_cache.session_ids[0]].info["T"]
assert T == real_cache.sessions[0].info["T"]
n_classes = int(max(np.max(sc.global_id) for sc in sim_cache.sessions.values())) + 1

arc = {"arcface": lambda: ArcFace(T, n_classes=n_classes, s=a.arc_s, m=a.arc_m),
       "arcface-proj": lambda: ArcFace(T, n_classes=n_classes, s=a.arc_s, m=a.arc_m, projector=True),
       "supcon": lambda: Contrastive(T, tau=a.tau, supcon=True),
       "vicreg": lambda: VICReg(T),
       "fpr-sphere": lambda: FixedPrototypeRegression(T, n_classes=n_classes, sphere=True)}[a.sup]().to(dev)
uses_labels = a.sup != "vicreg"
if a.real == "nat":                                           # same projector, same unit sphere as the sim targets
    vic = NAT(T, n_spikes=len(real_cache.sessions[0]), train_idx=real_ds.index[:, 1], n_targets=0,
              proj_dim=arc.targets.shape[1], hidden=512, target_seed=1000 + a.seed).to(dev)
    vic.proj = arc.proj
else:
    vic = VICReg(T, var_w=0.0, cov_w=0.0).to(dev) if a.inv_only else VICReg(T).to(dev)
vic.encoder = arc.encoder                                     # one shared encoder
params = list({id(p): p for p in itertools.chain(arc.parameters(), vic.parameters())}.values())
decay = [p for p in params if p.ndim >= 2]
no_decay = [p for p in params if p.ndim < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.04},
                         {"params": no_decay, "weight_decay": 0.0}], lr=5e-4)

spe = len(sim_dl)
total = a.epochs * spe
config = dict(method=f"joint-{a.sup}-{a.real}", sup=a.sup, real=a.real, tau=a.tau, pk=[64, 4] if a.sup == "supcon" else None, origin="com", frame=sim_ds.gen_kwargs["frame"], seed=a.seed,
              epochs=a.epochs, batch_size=256, lr=5e-4, lam=a.lam, inv_only=a.inv_only, arc_s=a.arc_s, arc_m=a.arc_m,
              n_classes=n_classes, T=T, encoder_kwargs={}, view_kwargs=WEAK,
              sim_cache=str(sim_cache.folder), real_cache=str(real_cache.folder),
              n_sim_spikes=len(sim_ds), n_real_spikes=len(real_ds), sim=a.sim, hou_split=a.hou_split,
              n_real_units=None if hou_units is None else len(hou_units))
(out / "config.json").write_text(json.dumps(config, indent=2))
print(f"[joint sup={a.sup} lam={a.lam} inv_only={a.inv_only}] sim {len(sim_ds)} spikes ({n_classes} classes), real {len(real_ds)} spikes, "
      f"{spe} steps/epoch", flush=True)


def cycle(dl):
    while True:
        yield from dl


real_it = cycle(real_dl)
history, step = [], 0
for ep in range(a.epochs):
    arc.train(); vic.train()
    t0, agg = time.time(), {}
    for sb in sim_dl:
        rb = next(real_it)
        lr = cosine(step, total, 5e-4, 1e-6, 2 * spe)
        for g in opt.param_groups:
            g["lr"] = lr
        lab = dict(labels=sb["global_id"].to(dev)) if uses_labels else {}
        l_arc, s_arc = arc(to_device(sb["global_views"], dev), to_device(sb["local_views"], dev), **lab)
        s_arc = {f"sim_{k}": v for k, v in s_arc.items()}
        if a.real == "nat":
            l_vic, s_vic = vic(to_device(rb["global_views"], dev), to_device(rb["local_views"], dev),
                               index=rb["index"].to(dev))
            l_vic = 0.5 * l_vic                               # 1/2 |z_hat - t|^2, the form of the sim branch
        else:
            l_vic, s_vic = vic(to_device(rb["global_views"], dev), to_device(rb["local_views"], dev))
        loss = l_arc + a.lam * l_vic
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 3.0)
        opt.step()
        step += 1
        st = dict(loss=loss.item(), arc=l_arc.item(), vic=l_vic.item(), **s_arc,
                  **{f"vic_{k}": v for k, v in s_vic.items()})
        for k, v in st.items():
            agg[k] = agg.get(k, 0.0) + float(v)
    rec = {k: v / spe for k, v in agg.items()}
    enc = arc.encoder
    enc.eval()
    with torch.no_grad():
        rec["eff_rank_real"] = effective_rank(enc(*to_device(rb["global_views"], dev)[0]))
    enc.train()
    rec.update(epoch=ep + 1, lr=lr, seconds=time.time() - t0)
    print("epoch {:2d}  ".format(ep + 1) + "  ".join(f"{k} {v:.3f}" for k, v in rec.items() if k != "epoch"),
          flush=True)
    history.append(rec)
    torch.save(dict(encoder=enc.state_dict(), config=config, epoch=ep + 1), out / "encoder.pt")
(out / "history.json").write_text(json.dumps(history, indent=2, default=float))
