"""
Density profile between neighbouring units (arXiv Part I, Table gap depth: a picture of the gaps).

Same space and density estimate as exp_gap_depth.py (20 000 evaluation spikes of the simulated test recording,
h -> std -> PCA-10 -> std; density from the distance to the k-th nearest spike, k = 10, rho ~ r_k^-d), but instead of
the midpoint only, the density is read along the whole segment between the means of every unit and its nearest
unit, at positions t in [-0.25, 1.25] (t = 0 and 1 are the two unit means). Each profile is normalised by the
geometric mean of the densities at the two means, so 0 = centre density and the dip at t = 0.5 is the gap depth of
exp_gap_depth.py. Reported per run: the median and quartiles over pairs; per method: mean over seeds.

  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=16 .venv/bin/python scripts/exp_gap_profile.py
  .venv/bin/python scripts/exp_gap_profile.py plot [out.pdf]
Output: stageA/analysis/gap_profile.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    sys.path.insert(0, str(p))
OUT = ROOT / "stageA" / "analysis" / "gap_profile.json"
METHODS = ["vicreg", "lejepa", "vicreg-weak", "lejepa-weak", "vicreg-e270", "lejepa-e270", "vicreg-weak-e270"]
K = 10
T = np.linspace(-0.25, 1.25, 31)


def profile(X, y):
    units = np.unique(y)
    mu = np.stack([X[y == u].mean(0) for u in units])
    d = np.linalg.norm(mu[:, None] - mu[None], axis=2)
    np.fill_diagonal(d, np.inf)
    pairs = sorted({tuple(sorted((i, int(j)))) for i, j in enumerate(d.argmin(1))})
    a = np.array([p[0] for p in pairs]); b = np.array([p[1] for p in pairs])
    knn = NearestNeighbors(n_neighbors=K).fit(X)
    dim = X.shape[1]

    def log_rho(P):
        return -dim * np.log10(knn.kneighbors(P)[0][:, -1])

    centre = (log_rho(mu[a]) + log_rho(mu[b])) / 2
    prof = np.stack([log_rho(mu[a] + t * (mu[b] - mu[a])) - centre for t in T], 1)   # [pairs, T]
    q25, q50, q75 = np.percentile(prof, [25, 50, 75], axis=0)
    return dict(t=T.tolist(), median=q50.tolist(), q25=q25.tolist(), q75=q75.tolist(), n_pairs=len(pairs))


def main():
    from evaluate import collect_views, embed
    from exp_fair_eval import std_pca, run_dir, seeds_of
    from spike_dataset import SpikeCache, EvalSpikeDataset
    from train import load_encoder
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    wf, xy, mask, lab = collect_views(EvalSpikeDataset(SpikeCache(ROOT / "stageA" / "drifting"), origin="com"),
                                      max_n=20000)
    y = np.asarray(lab["global_id"])
    for m in METHODS:
        for s in seeds_of(m):
            key = f"{m}_s{s}"
            if key in res:
                continue
            enc, _ = load_encoder(str(run_dir(m, s) / "encoder.pt"), "cpu")
            X = std_pca(np.asarray(embed(enc, wf, xy, mask, "cpu"), np.float64))
            res[key] = profile(X, y)
            print(key, "mid", round(res[key]["median"][len(T) // 2], 2), flush=True)
            OUT.write_text(json.dumps(res, indent=1))


def mean_profile(res, m, k="median"):
    rs = [v[k] for key, v in res.items() if key.rsplit("_s", 1)[0] == m]
    return np.mean(rs, 0), np.std(rs, 0), len(rs)


def plot(out):
    """Figure in the style of fig_extended.py (serif 7 pt, the paper's colours)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
                         "font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                         "xtick.major.size": 2, "ytick.major.size": 2, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 6})
    res = json.loads(OUT.read_text())
    t = np.array(next(iter(res.values()))["t"])
    VIC, VLV, LEJ = "#0072B2", "#0B3C7A", "#D55E00"
    panels = [("a", "30 epochs", [("vicreg", VIC, "-", "VICReg"), ("vicreg-weak", VLV, "--", "VICReg-LV"),
                                  ("lejepa", LEJ, "-", "LeJEPA"), ("lejepa-weak", LEJ, "--", "LeJEPA-LV")]),
              ("b", "270 epochs", [("vicreg-e270", VIC, "-", "VICReg"), ("vicreg-weak-e270", VLV, "--", "VICReg-LV"),
                                   ("lejepa-e270", LEJ, "-", "LeJEPA")])]
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.75), sharey=True)
    for ax, (letter, title, ms) in zip(axes, panels):
        for m, c, ls, lab in ms:
            if not any(k.rsplit("_s", 1)[0] == m for k in res):
                continue
            mu, sd, _ = mean_profile(res, m)
            ax.plot(t, mu, color=c, ls=ls, lw=1.1, label=lab)
            ax.fill_between(t, mu - sd, mu + sd, color=c, alpha=0.15, lw=0)
        for x in (0, 1):
            ax.axvline(x, color="#DDDDDD", lw=0.5, zorder=0)
        ax.axhline(0, color="#DDDDDD", lw=0.5, zorder=0)
        ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["unit A", "mid", "unit B"])
        ax.set_title(title, fontsize=7, loc="left", pad=3)
        ax.text(-0.18 if letter == "a" else -0.08, 1.06, letter, transform=ax.transAxes, fontsize=8,
                fontweight="bold", va="bottom")
    axes[0].set_ylabel("log$_{10}$ density / density at means")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=6, handlelength=1.8, columnspacing=1.0,
               bbox_to_anchor=(0.55, 1.08))
    fig.tight_layout(w_pad=0.6)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(str(out).rsplit(".", 1)[0] + ".png", dpi=200, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "plot":
        plot(sys.argv[2] if len(sys.argv) > 2 else str(ROOT / "figures" / "gap_profile.pdf"))
    else:
        main()
