"""
Figure 3: one simulated spike under each augmentation, applied alone at local-view (strong) strength.

Every panel draws the view's traces at the channel coordinates the encoder receives (relative to the
neuron-centred origin); the un-augmented view is drawn in grey underneath for reference.

  env -u LD_LIBRARY_PATH .venv/bin/python scripts/fig_aug.py [spike_index]
Output: aaai2027_neruoai_overleaf/Figures/fig3.pdf (+ stageA/analysis/figA1.png preview)
"""
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spike_dataset import SpikeCache, SSLSpikeDataset  # noqa: E402
from spike_views import STRONG  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
                     "font.size": 7, "axes.linewidth": 0.5, "pdf.fonttype": 42})

OFF = dict(drift=0.0, noise=(0.0, 0.0), amp=0.0, jitter=0, p_collision=0.0, origin_noise=0.0)
PANELS = [  # title, overrides of OFF, view kind
    ("No augmentation", {}, "global"),
    ("Background noise", dict(noise=(1.0, 1.0)), "global"),
    ("Collision", dict(p_collision=1.0), "global"),
    ("Amplitude ×0.85", dict(amp=STRONG["amp"]), "global"),
    ("Temporal jitter", dict(jitter=STRONG["jitter"]), "global"),
    ("Drift", dict(drift=STRONG["drift"]), "global"),
    ("Origin jitter", dict(origin_noise=STRONG["origin_noise"]), "global"),
    ("Local view", {}, "local"),
]
COL = "#2f6fb0"
SX, SY = 0.22, 0.8          # trace width (um per sample) and height (um per noise std)


class PinnedRNG:
    """numpy Generator whose uniform(lo, hi) returns a fixed value for the given (lo, hi) pairs."""
    def __init__(self, seed, fix):
        self.g, self.fix = np.random.default_rng(seed), fix

    def uniform(self, lo, hi, *a):
        return self.fix.get((lo, hi), None) if (lo, hi) in self.fix else self.g.uniform(lo, hi, *a)

    def __getattr__(self, n):
        return getattr(self.g, n)


def draw(ax, wf, xy, color, lw, z):
    T = wf.shape[0]
    t = (np.arange(T) - T / 2) * SX
    for c in range(wf.shape[1]):
        ax.plot(xy[c, 0] * 100 + t, xy[c, 1] * 100 + wf[:, c] * SY, color=color, lw=lw, zorder=z,
                solid_capstyle="round")


def main():
    cache = SpikeCache(ROOT / "stageA" / "drifting")
    ds = SSLSpikeDataset(cache, time_range=(0.0, 0.8), origin="com", seed=0)
    s = cache.session_ids[0]
    sc, gen = cache.sessions[s], ds.gens[s]
    if len(sys.argv) > 1:
        i = int(sys.argv[1])
    else:                                   # a clear, mid-amplitude spike
        cand = ds.index[ds.index[:, 0] == s, 1][:3000]
        amp = np.array([np.abs(sc.superset(int(k), "com")["wf"]).max() for k in cand])
        i = int(cand[np.argsort(amp)[int(0.93 * len(amp))]])
    x = sc.superset(i, "com")
    gen.Rl, gen.Cl = 40.0, 10               # default local view (40 um / 10 channels)

    views = []
    for k, (title, over, kind) in enumerate(PANELS):
        a = {**OFF, **over}
        fix = {}                              # pin the draws that make each augmentation visible
        if title == "Amplitude ×0.85":
            fix = {(-a["amp"], a["amp"]): -a["amp"]}
        if title == "Drift":                   # 30 um along the probe
            fix = {(-0.1, 0.1): 0.0, (-1, 1): 0.75}
        gen.rng = PinnedRNG(k + 3, fix)
        if title == "Local view":
            gen.lc = 40.0
        views.append(gen._view(x, a, kind))
    ref_wf, ref_xy = views[0]

    fig, axes = plt.subplots(1, len(PANELS), figsize=(7.0, 1.5), sharex=True, sharey=True)
    for ax, (title, _, _), (wf, xy) in zip(axes, PANELS, views):
        if title != "No augmentation":
            draw(ax, ref_wf, ref_xy, "#c4c4c4", 0.6, 1)
        draw(ax, wf, xy, COL if title != "No augmentation" else "#333333", 0.6, 2)
        ax.scatter([0], [0], marker="*", s=14, color="#d1495b", zorder=3, lw=0)
        # arXiv re-render (scripts/render_arxiv_figs.py sets ARXIV_FIG): two-line titles so larger text does not overlap
        ax.set_title(title.replace(" ", "\n", 1) if os.environ.get("ARXIV_FIG") else title, fontsize=7, pad=2)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    allxy = np.concatenate([v[1] for v in views]) * 100
    axes[0].set_xlim(allxy[:, 0].min() - 25, allxy[:, 0].max() + 25)
    axes[0].set_ylim(allxy[:, 1].min() - 16, allxy[:, 1].max() + 10)
    ax = axes[0]                             # 20 um scale bar
    x0, y0 = allxy[:, 0].min() - 20, allxy[:, 1].min() - 9
    ax.plot([x0, x0 + 20], [y0, y0], color="k", lw=0.8)
    ax.text(x0 + 23, y0, "20 µm", ha="left", va="center", fontsize=6)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.88, bottom=0.01, wspace=0.0)
    out = ROOT / "figures" / "fig3.pdf"
    fig.savefig(out)
    fig.savefig(ROOT / "stageA" / "analysis" / "figA1.png", dpi=250)
    print("spike", i, "->", out)


if __name__ == "__main__":
    main()
