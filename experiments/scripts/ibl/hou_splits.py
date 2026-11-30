"""
HOU (held-out units) test: split the 400 IBL units into group A (the IBL branch trains on these)
and group B (never seen in training; evaluated). Unit depth and amplitude from the TRAIN split
(session_00), so the test split is not used to build the split.

  rand   stratified random: 20 depth bins of 20 units; within a bin, units sorted by amplitude and
         assigned alternately (random start), so A and B match in depth and amplitude
  depth  A = upper half of the probe (larger y), B = lower half (different depths / brain regions)

  env -u LD_LIBRARY_PATH .venv/bin/python scripts/ibl/hou_splits.py
Output: stageA/ibl_hou/splits.json  {split: {"A": [...], "B": [...]}}
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from spike_dataset import SpikeCache  # noqa: E402

OUT = ROOT / "stageA" / "ibl_hou" / "splits.json"


def main():
    sc = SpikeCache(ROOT / "stageA" / "ibl", sessions=[0]).sessions[0]
    g = np.asarray(sc.global_id)
    units = np.unique(g)
    y = np.array([np.asarray(sc.loc_com)[g == u, 1].mean() for u in units])
    amp = np.array([np.median(np.asarray(sc.amp)[g == u]) for u in units])
    rng = np.random.default_rng(0)
    A = []
    order = np.argsort(y)
    for b in np.array_split(order, 20):
        b = b[np.argsort(amp[b])]
        start = int(rng.integers(2))
        A += [int(units[k]) for k in b[start::2]]
    rand_A = sorted(A)
    depth_A = sorted(int(u) for u in units[order[len(units) // 2:]])
    res = {}
    for name, a in (("rand", rand_A), ("depth", depth_A)):
        b = sorted(int(u) for u in units if u not in set(a))
        res[name] = {"A": a, "B": b}
        ia, ib = np.isin(units, a), np.isin(units, b)
        print(f"{name}: |A|={len(a)} |B|={len(b)}  depth A {np.median(y[ia]):.0f} B {np.median(y[ib]):.0f} um  "
              f"amp A {np.median(amp[ia]):.2f} B {np.median(amp[ib]):.2f}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res))


if __name__ == "__main__":
    main()
