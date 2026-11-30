"""
Open-set experiment, training side: encoders trained on stageA/sim_train (8 recordings, ~730 units,
none of them in the test recording stageA/drifting).

  method  arcface   supervised (GT unit labels), additive angular margin on the encoder output h
                    (--proj: on the projector output z instead, h still clustered)
          vicreg    self-supervised, same data, same views (inductive: never sees the test recording)
          supcon, supvicreg, fpr, fpr-sphere   supervised objectives of docs/notes/supervised_objectives.md
                    (supcon / supvicreg: batches of 64 units x 4 spikes; the others: random batches)
          arcface --center L   ArcFace + L * angular centre loss (detached class centres)
The transductive reference (VICReg trained on the test recording itself, no labels) is the existing
stageA/runs/vicreg_com_neuron_s<seed>_cmp6weak.

All runs: COM origin, weak views (local 70 um / 16 channels, drift 15, origin noise 4), batch 256.

  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/arcface/train_open_set.py arcface 0
Output: stageA/arcface_runs/<method>_s<seed>[_proj][_c<L>]/
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from train import train  # noqa: E402

WEAK = dict(R_local=70.0, C_local=16, strong=dict(drift=15.0, origin_noise=4.0))

ap = argparse.ArgumentParser()
ap.add_argument("method", choices=["arcface", "vicreg", "supcon", "supvicreg", "fpr", "fpr-sphere"])
ap.add_argument("seed", type=int)
ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--arc-s", type=float, default=30.0)
ap.add_argument("--arc-m", type=float, default=0.2)
ap.add_argument("--tag", default="")
ap.add_argument("--proj", action="store_true", help="arcface on the projector output (VICReg projector)")
ap.add_argument("--center", type=float, default=0.0, help="arcface: weight of the angular centre loss")
a = ap.parse_args()

out = ROOT / "stageA" / "arcface_runs" / (f"{a.method}_s{a.seed}{'_proj' if a.proj else ''}"
                                         f"{f'_c{a.center:g}' if a.center else ''}{a.tag}")
PK = (64, 4) if a.method in ("supcon", "supvicreg") else None
train(ROOT / "stageA" / "sim_train", out, method=a.method, origin="com", epochs=a.epochs,
      batch_size=256, lr=5e-4, seed=a.seed, time_range=None, view_kwargs=WEAK,
      arc_s=a.arc_s, arc_m=a.arc_m, arc_proj=a.proj, arc_center=a.center, pk=PK, keep_every=0)
