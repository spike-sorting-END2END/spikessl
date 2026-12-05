"""
Public interface of spikessl: the method of "What Makes a Representation Clusterable?" in a few calls.

    import spikeinterface.full as si, spikessl
    rec = si.bandpass_filter(si.read_spikeglx(path), 300, 6000)
    spikes = spikessl.extract(rec, spikessl.detect(rec), "cache/")   # or your own spike times
    enc = spikessl.Encoder.train(spikes, "runs/my_recording")        # VICReg-LV, 30 epochs, no labels
    labels = enc.sort(spikes)                                        # h -> PCA-10 + location -> HDBSCAN

    # real time: calibrate a pretrained encoder on the first 30 s, then assign spikes online
    enc = spikessl.Encoder.load("vicreg_lv_sim16.pt").calibrate(spikes, "runs/calib", seconds=30)
    assigner = enc.online(spikes, seconds=30)
    labels = assigner.assign(enc.embed(spikes))
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

# The larger local views of the paper's method (VICReg-LV): 16 channels within 70 um, drift 15 um, origin jitter 4 um
LV_VIEWS = dict(R_local=70.0, C_local=16, strong=dict(drift=15.0, origin_noise=4.0))


class SpikeSet:
    """A spike cache folder written by spikessl.extract (or by the paper's simulation scripts)."""

    def __init__(self, folder):
        from .data import SpikeCache
        self.folder = Path(folder)
        self.cache = SpikeCache(self.folder)
        self.session = self.cache.sessions[self.cache.session_ids[0]]

    def __len__(self):
        return len(self.session)

    @property
    def frames(self):
        return np.asarray(self.session.frame)

    @property
    def labels(self):
        """Unit labels if given at extraction (-1 = unknown)."""
        return np.asarray(self.session.global_id)

    @property
    def fs(self):
        return float(self.session.info.get("fs", 30000.0))

    def location(self, registered=True):
        """Per-spike centre of mass (um, probe coordinates); depth registered for drift by default."""
        from .cluster import registered_location
        L = np.asarray(self.session.loc_com, np.float64)
        return registered_location(L, self.session.amp, self.session.frame, self.fs) if registered else L

    def fraction_before(self, seconds):
        """Share of spikes in the first `seconds` (the time ranges of the training code are spike quantiles)."""
        return float(np.mean(self.frames < seconds * self.fs))


class Encoder:
    """A trained spike encoder (neuron-centred channel-token Transformer; h is its 128-d output)."""

    def __init__(self, ckpt, device=None):
        import torch
        from .train import load_encoder
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.ckpt = str(ckpt)
        self.net, self.config = load_encoder(self.ckpt, self.device)

    # ---------------------------------------------------------------- construction
    @classmethod
    def load(cls, ckpt, device=None):
        """Load a checkpoint (encoder.pt written by Encoder.train / calibrate, or a released model file)."""
        return cls(ckpt, device)

    @classmethod
    def train(cls, spikes: SpikeSet, out, epochs=30, seed=0, views=LV_VIEWS, init=None, max_steps=None,
              time_range=(0.0, 1.0), lr=5e-4, batch_size=256, num_workers=4, device=None, **kw):
        """Train without labels with the paper's method (VICReg on a projector, neuron-centred coordinates, random
        batches of `batch_size` spikes, AdamW at `lr`; paper: 256, 5e-4). `init`: start from a pretrained checkpoint."""
        from .train import train
        out = Path(out)
        n_train = max(1, int(len(spikes) * (time_range[1] - time_range[0])))
        warm = 2.0 if max_steps is None else min(2.0, 0.25 * max_steps / max(1, n_train // batch_size))
        train(spikes.folder, out, method="vicreg", origin="com", epochs=epochs, batch_size=batch_size, lr=lr, seed=seed,
              time_range=time_range, view_kwargs=views, warmup_epochs=warm, keep_every=0, max_steps=max_steps,
              init=None if init is None else str(init), init_proj=True, num_workers=num_workers, device=device, **kw)
        return cls(out / "encoder.pt", device)

    def calibrate(self, spikes: SpikeSet, out, seconds=30.0, steps=366, seed=0, lr=5e-4, batch_size=256, **kw):
        """Fine-tune this (pretrained) encoder on the first `seconds` of a session (paper: 30 s, 366 steps,
        lr 5e-4, batch 256). Other keywords (e.g. `views`) are passed to `Encoder.train`."""
        q = spikes.fraction_before(seconds)
        return Encoder.train(spikes, out, seed=seed, init=self.ckpt, max_steps=steps, time_range=(0.0, q),
                             lr=lr, batch_size=batch_size, device=self.device, **kw)

    # ---------------------------------------------------------------- use
    def embed(self, spikes: SpikeSet, time_range=None, chunk=50000):
        """Encoder output h (N x 128) for the un-augmented view of every spike (or of a time range)."""
        from .data import EvalSpikeDataset
        from .evaluate import embed
        from .views import collate
        ds = EvalSpikeDataset(spikes.cache, time_range=time_range, origin="com")
        out = []
        for a in range(0, len(ds), chunk):
            items = [ds[k]["view"] for k in range(a, min(a + chunk, len(ds)))]
            wf, xy, mask = collate(items, ds.C_global)
            out.append(embed(self.net, wf, xy, mask, self.device))
        return np.concatenate(out) if out else np.zeros((0, 128), np.float32)

    def sort(self, spikes: SpikeSet, location=True, min_cluster_size=20):
        """Offline sorting with K unknown: std -> PCA-10 -> std of h, plus the drift-registered location at
        5 um (location=True), HDBSCAN at its default setting. Returns labels (-1 = noise)."""
        from .cluster import features, hdbscan
        X = features(self.embed(spikes), spikes.location() if location else None)
        return hdbscan(X, min_cluster_size)

    def online(self, spikes: SpikeSet, seconds=30.0):
        """Cluster the calibration window and return an OnlineAssigner for the following spikes."""
        from .cluster import OnlineAssigner
        return OnlineAssigner(self.embed(spikes, time_range=(0.0, spikes.fraction_before(seconds))))
