"""
Regression test: the package reproduces the paper's numbers for a trained VICReg-LV encoder on the simulated test
recording (same 20,000 evaluation spikes as the paper's evaluation). Needs the spike cache and the trained encoder,
given by environment variables (they are part of the released data):

  SPIKESSL_SIM_CACHE   folder of the simulated test recording's spike cache (paper: stageA/drifting)
  SPIKESSL_ENCODER     encoder.pt of VICReg-LV seed 0 (paper: stageA/runs/vicreg_com_neuron_s0_cmp6weak)

  SPIKESSL_SIM_CACHE=... SPIKESSL_ENCODER=... python -m pytest tests/test_paper_numbers.py -s
"""
import os

import numpy as np
import pytest

CACHE, ENC = os.environ.get("SPIKESSL_SIM_CACHE"), os.environ.get("SPIKESSL_ENCODER")
pytestmark = pytest.mark.skipif(not (CACHE and ENC), reason="set SPIKESSL_SIM_CACHE and SPIKESSL_ENCODER")


def test_vicreg_lv_seed0():
    import spikessl
    from spikessl.cluster import features, hdbscan
    from spikessl.data import EvalSpikeDataset
    from spikessl.evaluate import collect_views, embed
    from spikessl.metrics import hdbscan_units, units_recovered

    spikes = spikessl.SpikeSet(CACHE)
    enc = spikessl.Encoder.load(ENC)
    wf, xy, mask, lab = collect_views(EvalSpikeDataset(spikes.cache, origin="com"), max_n=20000, seed=0)
    h = embed(enc.net, wf, xy, mask, enc.device)
    y, idx = np.asarray(lab["global_id"]), np.asarray(lab["index"])
    u = hdbscan_units(features(h), y)
    loc = units_recovered(y, hdbscan(features(h, spikes.location()[idx])))
    print("HDBSCAN default", u["default"], "best of 18", u["best"], "+loc", loc)
    assert u["default"] == 54 and u["best"] == 56          # paper run: fair_eval vicreg-weak_s0
    assert loc == 78                                       # paper run: loc_fixed_scale fixed5
