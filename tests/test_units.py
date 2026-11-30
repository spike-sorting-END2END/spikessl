"""Fast tests without data: clustering features, metrics and online assignment on synthetic clusters."""
import numpy as np

from spikessl.cluster import OnlineAssigner, features, hdbscan, std_pca
from spikessl.metrics import kmeans_units, units_recovered


def _blobs(k=8, n=200, d=32, seed=0):
    rng = np.random.default_rng(seed)
    mu = rng.normal(0, 6, (k, d))
    y = np.repeat(np.arange(k), n)
    return mu[y] + rng.normal(0, 1, (k * n, d)), y


def test_std_pca_shape():
    h, _ = _blobs()
    X = std_pca(h)
    assert X.shape == (len(h), 10) and np.allclose(X.std(0), 1, atol=1e-6)


def test_hdbscan_recovers_separated_units():
    h, y = _blobs()
    assert units_recovered(y, hdbscan(features(h))) == 8
    assert kmeans_units(features(h), y) == 8


def test_location_block_and_online():
    h, y = _blobs()
    L = np.c_[np.zeros(len(y)), y * 40.0]                    # units 40 um apart in depth
    assert units_recovered(y, hdbscan(features(h, L))) == 8
    a = OnlineAssigner(h[::2])
    lab = a.assign(h[1::2])
    assert units_recovered(y[1::2], lab) == 8
