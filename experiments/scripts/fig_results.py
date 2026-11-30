"""
Figure 4 (Results): mechanism, learning dynamics and scaling, all on the simulated recording (HDBSCAN with K unknown,
default setting, units with accuracy >= 0.8; means over seeds, bars = s.d.).

  (a) SimCLR temperature: units vs tau, labelled with the share of repulsion on same-unit negatives; open marker =
      same-unit negatives removed with labels (tau = 0.1)
  (b) SIGReg strength: fraction of units recovered vs lambda, 100 units and 10-unit subsets
  (c) learning curves: checkpoints of the 30-epoch runs (epochs 1-30) and separate 90-epoch runs (dotted)
  (d) scaling of VICReg-LV (SimCLR tau 0.5 / SupCon for reference): training-spike fraction, training recordings
      (unseen units), encoder width, epochs

  env -u LD_LIBRARY_PATH .venv/bin/python scripts/fig_results.py
Output: aaai2027_neruoai_overleaf/Figures/fig4.pdf (+ stageA/analysis/fig4.png)
"""
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "stageA" / "analysis"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
                     "font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2, "ytick.major.size": 2, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 6})
INK, MUTED = "#222222", "#777777"
COL = {"VICReg-LV": "#0B3C7A", "VICReg": "#0072B2", "SimCLR τ=0.1": "#D55E00", "SimCLR τ=0.5": "#E69F00",
       "DINO": "#009E73", "LeJEPA": "#CC79A7", "MoCo v3": "#7F7F7F", "SupCon (labels)": "#222222",
       "SimCLR τ=0.5, LV views": "#E69F00"}

fe = json.load(open(A / "fair_eval.json"))
td = json.load(open(A / "train_dynamics.json"))
fn = json.load(open(A / "false_negative_weight.json"))["final"]
ds = json.load(open(A / "data_scaling.json"))
lk = json.load(open(A / "lowk_lambda.json"))


def fe_units(run):
    v = [fe[k]["base"]["summary"]["units_ge80_default"] for k in fe if k.rsplit("_s", 1)[0] == run]
    return np.mean(v), np.std(v), len(v)


def ms(v):
    return np.mean(v), np.std(v)


def style(ax, title, letter):
    ax.set_title(title, fontsize=7, loc="left", pad=3)
    ax.text(-0.2, 1.06, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")
    ax.grid(axis="y", lw=0.3, color="#DDDDDD")
    ax.set_axisbelow(True)


def panel_tau(ax, letter="a", small=False):
    taus = [0.05, 0.1, 0.2, 0.5]
    runs = ["simclr-tau0.05", "simclr", "simclr-tau0.2", "simclr-tau0.5"]
    keys = ["simclr tau0.05", "simclr tau0.1", "simclr tau0.2", "simclr tau0.5"]
    m = np.array([fe_units(r)[:2] for r in runs])
    ax.errorbar(taus, m[:, 0], m[:, 1], color=COL["SimCLR τ=0.1"], marker="o", ms=3.5, lw=1.2, capsize=1.5,
                elinewidth=0.6)
    for t, (u, _), k in zip(taus, m, keys):
        ax.annotate(f"{100 * fn[k]['share_same']:.0f}%", (t, u), xytext=(0, 4.5),
                    textcoords="offset points", ha="center", va="bottom", fontsize=6, color=INK)
    o = fe_units("simclr-oracle")
    ax.errorbar([0.1], [o[0]], [o[1]], color=COL["SimCLR τ=0.1"], marker="o", mfc="white", ms=3.5, lw=0,
                elinewidth=0.6, capsize=1.5)
    if small:
        ax.annotate("same-neuron\nnegatives\nremoved", (0.1, o[0]), xytext=(-5, 0), textcoords="offset points",
                    fontsize=5.5, color=MUTED, va="center", ha="right")
    else:
        # arXiv re-render (larger text): put the label above the marker so it clears the "38%" share label
        ax.annotate("same-unit negatives\nremoved (labels)", (0.1, o[0]),
                    xytext=(6, 5) if os.environ.get("ARXIV_FIG") else (6, -2), textcoords="offset points",
                    fontsize=5.5, color=MUTED, va="bottom" if os.environ.get("ARXIV_FIG") else "center")
    ax.set_xscale("log"); ax.set_xticks(taus); ax.set_xticklabels(["0.05", "0.1", "0.2", "0.5"])
    ax.minorticks_off()
    ax.set_xlabel("temperature τ"); ax.set_ylabel("units recovered (K unknown)")
    ax.set_ylim(0, 50)
    if not small:
        ax.text(0.98, 0.30, "% = share of repulsion\nbetween spikes of\nthe same neuron", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=5.5, color=MUTED)
    style(ax, "SimCLR temperature", letter)


def panel_lambda(ax, letter="b", small=False):
    lams = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
    runs = {l: f"lejepa-lam{l}" for l in lams}; runs[0.05] = "lejepa"
    m = np.array([fe_units(runs[l])[:2] for l in lams]) / 100
    ax.errorbar(lams, m[:, 0], m[:, 1], color=COL["LeJEPA"], marker="o", ms=3.5, lw=1.2, capsize=1.5,
                elinewidth=0.6, label="100 units")
    by = defaultdict(list)
    for v in lk.values():
        by[v["lam"]].append(v["frac_units"])
    ll = sorted(by)
    mk = np.array([ms(by[l]) for l in ll])
    ax.errorbar(ll, mk[:, 0], mk[:, 1], color=COL["LeJEPA"], marker="s", ms=3, mfc="white", lw=1.0, ls="--",
                capsize=1.5, elinewidth=0.6, label="10-unit subsets")
    tk = [0.01, 0.1, 1] if small else [0.01, 0.05, 0.1, 0.5, 1]
    ax.set_xscale("log"); ax.set_xticks(tk); ax.set_xticklabels([f"{t:g}" for t in tk])
    ax.minorticks_off()
    ax.set_xlabel("SIGReg weight λ"); ax.set_ylabel("fraction of units recovered")
    ax.set_ylim(0, 1.0)
    ax.legend(loc="upper right", handlelength=2.2)
    style(ax, "LeJEPA (SIGReg) strength", letter)


def panel_curves(ax, letter="c"):
    series = [("VICReg", "vicreg", "vicreg-e90"), ("LeJEPA", "lejepa", "lejepa-e90"), ("DINO", "dino", "dino-e90"),
              ("SimCLR τ=0.5", "simclr-tau0.5", "simclr-tau0.5-e90"), ("SimCLR τ=0.1", "simclr-tau0.1", "simclr-e90")]
    for name, k, k90 in series:
        eps = sorted(map(int, td[k]["0"]))
        u = np.array([[td[k][s][str(e)]["hdb_units"] for e in eps] for s in td[k]])
        ax.plot(eps, u.mean(0), color=COL[name], lw=1.2, label=name)
        u30, u90 = fe_units(k if k != "simclr-tau0.1" else "simclr")[0], fe_units(k90)[0]
        ax.plot([30, 90], [u.mean(0)[-1], u90], color=COL[name], lw=0.8, ls=(0, (1.5, 1.5)))
        ax.plot([90], [u90], "o", color=COL[name], ms=3)
    for name, k30, k90 in [("VICReg-LV", "vicreg-weak", "vicreg-weak-e90"), ("MoCo v3", "mocov3", "mocov3-e90")]:
        u30, u90 = fe_units(k30)[0], fe_units(k90)[0]
        ax.plot([30, 90], [u30, u90], color=COL[name], lw=0.8, ls=(0, (1.5, 1.5)))
        ax.plot([30, 90], [u30, u90], "o", color=COL[name], ms=3, label=name)
    ax.set_xscale("log"); ax.set_xticks([1, 3, 10, 30, 90]); ax.set_xticklabels(["1", "3", "10", "30", "90"])
    ax.minorticks_off()
    ax.set_xlabel("epoch"); ax.set_ylabel("units recovered (K unknown)")
    ax.set_ylim(0, 85)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 0.88), ncol=2, handlelength=1.6, columnspacing=0.8, borderaxespad=0.1)
    ax.text(0.99, 0.99, "solid: checkpoints of 30-epoch runs\ndotted: separate 90-epoch runs", transform=ax.transAxes,
            ha="right", va="top", fontsize=5.5, color=MUTED)
    style(ax, "Learning curves", letter)


def scal(axis, key_fn, xs, method=None):
    out = []
    for x in xs:
        v = [r["hdb_default"] for k, r in ds.items() if key_fn(k, x, method)]
        out.append(ms(v) if v else (np.nan, np.nan))
    return np.array(out)


def panel_scaling(axes, letter="d"):
    lab = {"vicreg": "VICReg-LV", "simclr": "SimCLR τ=0.5, LV views", "supcon": "SupCon (labels)"}
    # data fraction (VICReg-LV only)
    ax = axes[0]
    fr = [0.0625, 0.125, 0.25, 0.5, 1.0]
    m = scal("A", lambda k, x, _: k.startswith(f"A_f{x:g}_"), fr)
    ax.errorbar(fr, m[:, 0], m[:, 1], color=COL["VICReg-LV"], marker="o", ms=3, lw=1.2, capsize=1.5, elinewidth=0.6)
    ax.set_xscale("log"); ax.set_xticks(fr); ax.set_xticklabels(["1/16", "1/8", "1/4", "1/2", "1"]); ax.minorticks_off()
    ax.set_xlabel("fraction of training spikes"); ax.set_ylabel("units recovered (K unknown)")
    style(ax, "Training data", letter)
    # recordings (open set)
    ax = axes[1]
    ns = [1, 2, 4, 8]
    for meth in ("vicreg", "simclr", "supcon"):
        m = scal("B", lambda k, x, mm: k.startswith(f"B_{mm}_n{x}_"), ns, meth)
        ax.errorbar(ns, m[:, 0], m[:, 1], color=COL[lab[meth]], marker="o", ms=3, lw=1.2, capsize=1.5,
                    elinewidth=0.6, ls="--" if meth == "supcon" else "-", label=lab[meth])
    ax.set_xscale("log", base=2); ax.set_xticks(ns); ax.set_xticklabels(ns); ax.minorticks_off()
    ax.set_xlabel("training recordings (unseen units)")
    style(ax, "Other recordings", "")
    # width
    ax = axes[2]
    dd = [64, 128, 256]
    for meth in ("vicreg", "simclr"):
        m = scal("M", lambda k, x, mm: k.startswith(f"M_{mm}_d{x}_"), dd, meth)
        ax.errorbar(dd, m[:, 0], m[:, 1], color=COL[lab[meth]], marker="o", ms=3, lw=1.2, capsize=1.5, elinewidth=0.6)
    ax.set_xscale("log", base=2); ax.set_xticks(dd); ax.set_xticklabels(dd); ax.minorticks_off()
    ax.set_xlabel("encoder width d")
    style(ax, "Model size", "")
    # epochs
    ax = axes[3]
    ee = [10, 30, 90]
    for meth in ("vicreg", "simclr"):
        m = scal("C", lambda k, x, mm: k.startswith(f"C_{mm}_e{x}_"), ee, meth)
        ax.errorbar(ee, m[:, 0], m[:, 1], color=COL[lab[meth]], marker="o", ms=3, lw=1.2, capsize=1.5, elinewidth=0.6,
                    label=lab[meth])
    ax.set_xscale("log"); ax.set_xticks(ee); ax.set_xticklabels(ee); ax.minorticks_off()
    ax.set_xlabel("epochs")
    style(ax, "Training length", "")
    for ax in axes:
        ax.set_ylim(0, 70)
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    h, l = axes[1].get_legend_handles_labels()
    axes[1].legend(h, l, loc="lower right", handlelength=2.0)


def main():
    fig = plt.figure(figsize=(7.0, 4.3))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1], hspace=0.62, left=0.065, right=0.99, top=0.93, bottom=0.09)
    top = gs[0].subgridspec(1, 3, width_ratios=[1, 1, 1.35], wspace=0.38)
    bot = gs[1].subgridspec(1, 4, wspace=0.1)
    panel_tau(fig.add_subplot(top[0]))
    panel_lambda(fig.add_subplot(top[1]))
    panel_curves(fig.add_subplot(top[2]))
    panel_scaling([fig.add_subplot(bot[i]) for i in range(4)])
    out = ROOT / "figures" / "fig4.pdf"
    fig.savefig(out)
    fig.savefig(A / "fig4.png", dpi=250)
    print(out)

    # main text: mechanism only (a, b), single column
    fig = plt.figure(figsize=(3.3, 1.45))
    gs = fig.add_gridspec(1, 2, wspace=0.5, left=0.12, right=0.99, top=0.84, bottom=0.24)
    a0, a1 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    panel_tau(a0, "a", small=True)
    panel_lambda(a1, "b", small=True)
    a0.set_ylabel("neurons recovered"); a1.set_ylabel("fraction recovered")
    a1.set_yticks([0, 0.5, 1.0]); a0.set_yticks([0, 20, 40])
    for t, n in zip(a1.get_legend().get_texts(), ("100 neurons", "10-neuron subsets")):
        t.set_text(n)
    for ax in (a0, a1):
        for t in ax.texts:
            if t.get_text() in ("a", "b"):
                t.set_position((-0.28, 1.04))
    fig.savefig(ROOT / "figures" / "fig4a.pdf")
    fig.savefig(A / "fig4a.png", dpi=300)
    # appendix: learning curves and scaling
    fig = plt.figure(figsize=(7.0, 4.3))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1], hspace=0.62, left=0.065, right=0.99, top=0.93, bottom=0.09)
    top = gs[0].subgridspec(1, 2, width_ratios=[2.6, 1], wspace=0.05)
    bot = gs[1].subgridspec(1, 4, wspace=0.1)
    axc = fig.add_subplot(top[0])
    panel_curves(axc, "a")
    axc.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), ncol=1, handlelength=2.0, borderaxespad=0.0)
    axc.set_ylim(0, 70)
    for t in axc.texts:                      # move the solid/dotted note under the legend, the letter to the margin
        if t.get_text().startswith("solid"):
            t.set_position((1.02, 0.30)); t.set_ha("left"); t.set_va("top")
        elif t.get_text() == "a":
            t.set_position((-0.07, 1.06))
    panel_scaling([fig.add_subplot(bot[i]) for i in range(4)], "b")
    fig.savefig(ROOT / "figures" / "figA3.pdf")
    fig.savefig(A / "figA3.png", dpi=250)


def panel_pk(ax, letter="c"):
    """Units recovered vs units per batch P (PK sampling, stageA/analysis/mechanism.json x3); random batches
    (about 91 units per batch) from fair_eval."""
    m = json.load(open(A / "mechanism.json"))
    by = defaultdict(list)
    for v in m.values():
        if v.get("exp") == "x3":
            by[(v["obj"], v["P"])].append(v["units_default"])
    Ps = [8, 32, 64]
    xr = 150   # random batches (about 91 units per batch), drawn apart from P = 64
    series = [("simclr0.2", "simclr-tau0.2", "SimCLR τ=0.2", COL["SimCLR τ=0.5"], "-", "o", None),
              ("vicreg", "vicreg", "VICReg on z", COL["VICReg"], "-", "o", None),
              ("vicregh", "vicreg-noproj", "VICReg on h", COL["VICReg"], "--", "s", "white")]
    for obj, ref, lab, c, ls, mk, mfc in series:
        mu = [np.mean(by[(obj, P)]) for P in Ps] + [fe_units(ref)[0]]
        sd = [np.std(by[(obj, P)]) for P in Ps] + [fe_units(ref)[1]]
        ax.errorbar(Ps + [xr], mu, sd, color=c, ls=ls, marker=mk, mfc=mfc or c, ms=3.2, lw=1.1, capsize=1.5,
                    elinewidth=0.6, label=lab)
    ax.set_xscale("log"); ax.set_xticks(Ps + [xr]); ax.set_xticklabels(["8", "32", "64", "random\n(≈91)"])
    ax.minorticks_off()
    ax.set_xlabel("units per batch P"); ax.set_ylabel("units recovered (K unknown)")
    ax.set_ylim(0, 60)
    ax.legend(loc="upper left", handlelength=2.2)
    style(ax, "Batch composition", letter)


def fig_mech():
    """Figure 4 of the arXiv Part I (single column): the anti-collapse term, (a) tau, (b) lambda, (c) units per batch.
    Output: aaai2027_neruoai_overleaf/aaai2027-neuroai-arxiv/figures/fig4_mech.pdf (fig4.pdf stays for the workshop)."""
    fig = plt.figure(figsize=(6.5, 2.05))
    gs = fig.add_gridspec(1, 3, wspace=0.42, left=0.07, right=0.97, top=0.88, bottom=0.24)
    a0 = fig.add_subplot(gs[0])
    panel_tau(a0, "a")
    a0.set_xlim(0.04, 0.65)
    for t in a0.texts:                       # keep the share labels clear of the axis and the line
        if t.get_text() in ("56%", "50%"):
            t.set_position((5, 4.5)); t.set_ha("left")
    panel_lambda(fig.add_subplot(gs[1]), "b")
    panel_pk(fig.add_subplot(gs[2]), "c")
    out = ROOT / "figures" / "fig4_mech.pdf"
    fig.savefig(out)
    fig.savefig(A / "fig4_mech.png", dpi=250)
    print(out)


if __name__ == "__main__":
    import sys
    fig_mech() if sys.argv[1:] == ["mech"] else main()
