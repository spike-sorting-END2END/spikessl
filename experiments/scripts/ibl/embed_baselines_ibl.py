"""
CEED and HuiduRep embeddings of the IBL test split (stageA/ibl/session_02 order = spikes_test.npy order),
with the authors' released checkpoints, which were trained on this dataset's train split (as published).

  external/ceed-venv/bin/python scripts/ibl/embed_baselines_ibl.py ceed
  .venv/bin/python scripts/ibl/embed_baselines_ibl.py huidurep
Output: stageA/ibl/emb_<model>.npy
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "baselines"))
from embed_ceed_huidurep import ceed, huidurep  # noqa: E402

name = sys.argv[1]
X = np.load(ROOT / "external" / "CEED-data" / "IBL_400neuron_200spike_dataset" / "spikes_test.npy")
X = X.astype(np.float32)                                    # [N, 21, 121], the format embed_ceed_huidurep expects
E = {"ceed": ceed, "huidurep": huidurep}[name](X)
np.save(ROOT / "stageA" / "ibl" / f"emb_{name}.npy", E.astype(np.float32))
print(name, E.shape)
