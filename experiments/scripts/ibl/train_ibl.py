"""
Self-supervised training on the IBL train split (stageA/ibl/session_00; labels never used by the loss).

Variants (augmentation as on the simulation, view generator spike_views.SpikeViewGenerator, neuron frame):
  default   local views 40 um / 10 ch, drift 40, origin noise 8
  weak      local views 70 um / 16 ch, drift 15, origin noise 4   (best on the simulation, R1.2)

  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/ibl/train_ibl.py vicreg weak 0
Output: stageA/ibl_runs/<method>_<variant>[_<extra>]_s<seed>/
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from train import train  # noqa: E402

VIEWS = {"default": None, "weak": dict(R_local=70.0, C_local=16, strong=dict(drift=15.0, origin_noise=4.0))}

ap = argparse.ArgumentParser()
ap.add_argument("method"); ap.add_argument("variant", choices=list(VIEWS)); ap.add_argument("seed", type=int)
ap.add_argument("--tau", type=float, default=0.1); ap.add_argument("--loca-k", type=int, default=4)
ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--extra", default="")
ap.add_argument("--no-coords", action="store_true", help="ablation: encoder ignores channel coordinates")
ap.add_argument("--hou-split", choices=["rand", "depth"], default=None,
                help="HOU held-out-unit test: train on group A of stageA/ibl_hou/splits.json only; output to "
                     "stageA/ibl_runs_hou/hou_<split>_<name>. Use --epochs 60 (half the spikes, same steps)")
a = ap.parse_args()
if a.no_coords:
    a.extra = "nocoords" + (f"_{a.extra}" if a.extra else "")
name = f"{a.method}_{a.variant}" + (f"_{a.extra}" if a.extra else "") + f"_s{a.seed}"
units = None
if a.hou_split:
    units = json.loads((ROOT / "stageA" / "ibl_hou" / "splits.json").read_text())[a.hou_split]["A"]
    name = f"hou_{a.hou_split}_{name}"
out = ROOT / "stageA" / ("ibl_runs_hou" if a.hou_split else "ibl_runs") / name
if (out / "encoder.pt").exists():
    print(name, "exists"); raise SystemExit
train(ROOT / "stageA" / "ibl", out, method=a.method, origin="com", epochs=a.epochs, batch_size=256,
      num_workers=4, seed=a.seed, sessions=[0], time_range=None, view_kwargs=VIEWS[a.variant],
      tau=a.tau, loca_k=a.loca_k, encoder_kwargs={"use_coords": False} if a.no_coords else None,
      units=units)
