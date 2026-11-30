"""
Clustering stage of the method: standardised first 10 principal components of h, the drift-registered spike
location appended at a fixed physical scale, HDBSCAN at its default setting; and online assignment to the nearest
cluster centre after calibration.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

MIN_CLUSTER_SIZE = 20      # HDBSCAN default setting used throughout the paper
LOC_SCALE_UM = 5.0         # s_L, chosen once on the simulation and kept for real data


def std_pca(h, n=10):
    """h -> standardise -> first n principal components -> standardise."""
    Z = StandardScaler().fit_transform(np.asarray(h, np.float64))
    if Z.shape[1] > n:
        Z = PCA(n, random_state=0).fit_transform(Z)
    return StandardScaler().fit_transform(Z)


def knn_scale(B, k=10):
    """Median distance to the k-th nearest neighbour divided by sqrt(dim): the scale s_E of the embedding block."""
    d, _ = NearestNeighbors(n_neighbors=k + 1).fit(B).kneighbors(B)
    return np.median(d[:, -1]) / np.sqrt(B.shape[1])


def estimate_drift(y, amp, frame, fs=30000.0, bin_s=4.0, dy=1.0, max_shift=40, n_iter=5, smooth_bins=1.0):
    """Displacement d(t) per spike (um): depth histograms weighted by log amplitude in time bins, each shifted to
    best match the iteratively updated mean histogram."""
    t = np.asarray(frame) / fs
    tb = np.floor((t - t.min()) / bin_s).astype(int)
    nb = tb.max() + 1
    edges = np.arange(y.min() - max_shift - 5, y.max() + max_shift + 5, dy)
    w = np.log1p(np.maximum(amp, 0))
    H = np.stack([np.histogram(y[tb == b], edges, weights=w[tb == b])[0] for b in range(nb)])
    H = gaussian_filter1d(H.astype(float), 2.0, axis=1)
    shifts = np.arange(-max_shift, max_shift + 1)
    d = np.zeros(nb)
    for _ in range(n_iter):
        ref = np.mean([np.roll(H[b], -int(round(d[b] / dy))) for b in range(nb)], 0)
        for b in range(nb):
            d[b] = shifts[int(np.argmax([np.dot(np.roll(H[b], -s), ref) for s in shifts]))] * dy
        d = gaussian_filter1d(d, smooth_bins) if smooth_bins else d
        d -= np.median(d)
    return d[tb]


def registered_location(loc_com, amp, frame, fs=30000.0):
    """Centre of mass with its depth registered for drift (as used by the location block)."""
    L = np.asarray(loc_com, np.float64).copy()
    L[:, 1] -= estimate_drift(L[:, 1], np.asarray(amp), np.asarray(frame), fs=fs)
    return L


def features(h, location=None, s_L=LOC_SCALE_UM):
    """Clustering features: std_pca(h), optionally with the location block [E / s_E, (L - mean L) / s_L]."""
    E = std_pca(h)
    if location is None:
        return E
    L = np.asarray(location, np.float64)
    return np.concatenate([E / knn_scale(E), (L - L.mean(0)) / s_L], 1)


def hdbscan(X, min_cluster_size=MIN_CLUSTER_SIZE, min_samples=None):
    """Labels (-1 = noise)."""
    return HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples).fit_predict(X)


class OnlineAssigner:
    """Nearest-centre assignment of new spikes to the clusters found on a calibration window (Section 8.4).
    The standardiser and PCA are fitted on the calibration embeddings. With reject=True a spike farther from its
    nearest centre than that cluster's 95th-percentile member distance is left unassigned (-1); the paper shows
    that this fixed radius loses units when the probe drifts beyond the calibration window."""

    def __init__(self, h_calib, labels=None, min_cluster_size=MIN_CLUSTER_SIZE):
        h = np.asarray(h_calib, np.float64)
        self.s1 = StandardScaler().fit(h)
        self.pca = PCA(min(10, h.shape[1]), random_state=0).fit(self.s1.transform(h))
        self.s2 = StandardScaler().fit(self.pca.transform(self.s1.transform(h)))
        X = self._f(h)
        lab = hdbscan(X, min_cluster_size) if labels is None else np.asarray(labels)
        self.cluster_ids = np.unique(lab[lab >= 0])
        self.centres = np.stack([X[lab == k].mean(0) for k in self.cluster_ids])
        self.radius = np.array([np.percentile(np.linalg.norm(X[lab == k] - c, axis=1), 95)
                                for k, c in zip(self.cluster_ids, self.centres)])

    def _f(self, h):
        return self.s2.transform(self.pca.transform(self.s1.transform(np.asarray(h, np.float64))))

    def assign(self, h, reject=False):
        X = self._f(h)
        d = np.linalg.norm(X[:, None] - self.centres[None], axis=2)
        j = d.argmin(1)
        if reject:
            j = np.where(d[np.arange(len(j)), j] <= self.radius[j], j, -1)
        return np.where(j >= 0, self.cluster_ids[np.maximum(j, 0)], -1)
