"""
Finding 4 table: location alone vs embedding alone vs both, on the simulation (100 units) and IBL (400 units).
Same protocol as loc_fixed_scale.py: HDBSCAN (min_cluster_size 20), units with accuracy >= 0.8;
location = drift-registered centre of mass (simulation) / centre of mass (IBL, as loc_fixed_scale), standardised;
+loc = [E / s_E, (L - mean L) / 5 um].

  CUDA_VISIBLE_DEVICES=4 env -u LD_LIBRARY_PATH .venv/bin/python scripts/loc_only.py
Output: stageA/analysis/loc_only.json
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from loc_fixed_scale import units, score  # noqa: E402
from evaluate import collect_views, embed  # noqa: E402
from exp_fair_eval import std_pca, run_dir  # noqa: E402
from exp_loc_features import estimate_drift  # noqa: E402
from spike_dataset import SpikeCache, EvalSpikeDataset  # noqa: E402
from train import load_encoder  # noqa: E402

out = {}
cache = SpikeCache(ROOT / "stageA" / "drifting"); sc = cache.sessions[cache.session_ids[0]]
wf, xy, mask, lab = collect_views(EvalSpikeDataset(cache, origin="com"), max_n=20000)
idx, y = lab["index"], lab["global_id"]
com = np.asarray(sc.loc_com).copy()
com[:, 1] -= estimate_drift(com[:, 1], np.asarray(sc.amp), np.asarray(sc.frame))
L = com[idx]
out["sim_loc_only"] = units(StandardScaler().fit_transform(L), y)
for m in ("vicreg-weak", "vicreg", "vicreg-nc"):
    for s in (0, 1, 2):
        enc, _ = load_encoder(str(run_dir(m, s) / "encoder.pt"), "cuda")
        r = score(std_pca(embed(enc, wf, xy, mask, "cuda")), L, y)
        out[f"sim_{m}_s{s}"] = {k: r[k] for k in ("base", "fixed5", "oracle")}
        print(m, s, out[f"sim_{m}_s{s}"], flush=True)
ic = SpikeCache(ROOT / "stageA" / "ibl", sessions=[2]); isc = ic.sessions[2]
yi, Li = np.asarray(isc.global_id), np.asarray(isc.loc_com, np.float64)
out["ibl_loc_only"] = units(StandardScaler().fit_transform(Li), yi)
print(out["sim_loc_only"], out["ibl_loc_only"])
(ROOT / "stageA" / "analysis" / "loc_only.json").write_text(json.dumps(out, indent=1))
