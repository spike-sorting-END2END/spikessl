"""
Draft figures for the extended (arXiv) version, from the experiments of docs/notes/2026-11-22_plan.md. They are
written to stageA/analysis/figs_ext/ only (the workshop figures in aaai2027_neruoai_overleaf/Figures stay frozen).
Style as scripts/fig_results.py. Means over 3 seeds, bars = s.d.

  ext_curves   (a) learning curves, every point a separate run (3-270 epochs), HDBSCAN default
               (b) MoCo v3 vs VICReg: share of between-unit variance in h and effective rank (test recording)
  ext_scaling  (a) B1 transductive: units vs epochs per width, all spikes / 1/16
               (b) B2 unseen units: units vs training recordings per width (10840 steps)
               (c) B2 steps at n = 1 / 8 / 16 (d = 128; 3613 at n 8 / 16 = exact-step rerun)
               (d) B3 kNN error vs number of training units, fixed total spikes (log-log)
  ext_exp2     (a) IBL, no fine-tuning: + location 5 um per pretraining source (equal / all)
               (b) IBL, HDBSCAN default vs fine-tuning epochs, sources grouped (sim / real / mixtures) and scratch

  env -u LD_LIBRARY_PATH .venv/bin/python scripts/fig_extended.py [curves|scaling|exp2]
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "stageA" / "analysis"
OUT = A / "figs_ext"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
                     "font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2, "ytick.major.size": 2, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 6})
INK, MUTED = "#222222", "#777777"
COL = {"VICReg-LV": "#0B3C7A", "VICReg": "#0072B2", "SimCLR τ=0.1": "#D55E00", "SimCLR τ=0.5": "#E69F00",
       "DINO": "#009E73", "LeJEPA": "#CC79A7", "MoCo v3": "#7F7F7F"}
WCOL = {64: "#9ECAE1", 128: "#4292C6", 256: "#08519C", 512: "#08306B"}
EB = dict(marker="o", ms=3, lw=1.2, capsize=1.5, elinewidth=0.6)


def style(ax, title, letter):
    ax.set_title(title, fontsize=7, loc="left", pad=3)
    if letter:
        ax.text(-0.22, 1.06, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")
    ax.grid(axis="y", lw=0.3, color="#DDDDDD")
    ax.set_axisbelow(True)


def logx(ax, ticks, base=10):
    ax.set_xscale("log", base=base); ax.set_xticks(ticks); ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.minorticks_off()


def ms(v):
    return (np.mean(v), np.std(v)) if len(v) else (np.nan, np.nan)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf"); fig.savefig(OUT / f"{name}.png", dpi=250)
    print(OUT / f"{name}.pdf")


# ---------------------------------------------------------------- learning curves
def curves():
    fe = json.load(open(A / "fair_eval.json"))
    mc = json.load(open(A / "moco_collapse_check.json"))

    def u(run):
        return ms([fe[k]["base"]["summary"]["units_ge80_default"] for k in fe if k.rsplit("_s", 1)[0] == run])

    # (a) main text (fig:curves), (b) appendix (fig:moco): two separate figures
    fig, ax = plt.subplots(figsize=(4.6, 2.4), constrained_layout=True)
    series = [("VICReg-LV", "vicreg-weak"), ("VICReg", "vicreg"), ("LeJEPA", "lejepa"), ("DINO", "dino"),
              ("SimCLR τ=0.5", "simclr-tau0.5"), ("SimCLR τ=0.1", "simclr"), ("MoCo v3", "mocov3")]
    for name, k in series:
        eps = [e for e in (3, 10, 30, 90, 270) if any(r.rsplit("_s", 1)[0] == (k if e == 30 else f"{k}-e{e}") for r in fe)]
        m = np.array([u(k if e == 30 else f"{k}-e{e}") for e in eps])
        ax.errorbar(eps, m[:, 0], m[:, 1], color=COL[name], label=name, **EB)
    logx(ax, [3, 10, 30, 90, 270])
    ax.set_xlabel("epochs (each point a separate run)"); ax.set_ylabel("units recovered (K unknown)")
    ax.set_ylim(0, 75)
    ax.legend(ncol=2, loc="upper left", handlelength=1.6, columnspacing=0.8)
    style(ax, "Learning curves (simulated test recording)", "")
    save(fig, "ext_curves")
    fig, ax = plt.subplots(figsize=(3.6, 2.4), constrained_layout=True)
    eps = [3, 10, 30, 90]
    suf = {3: "cmp6e3", 10: "cmp6e10", 30: "cmp6", 90: "cmp6e90"}
    for name, m in (("MoCo v3", "mocov3"), ("VICReg", "vicreg")):
        ax.plot(eps, [mc[f"{m}_{suf[e]}"]["between_frac"] for e in eps], "o-", color=COL[name], ms=3, lw=1.2, label=name)
    logx(ax, eps)
    ax.set_ylim(0.5, 1.0); ax.set_xlabel("epochs"); ax.set_ylabel("between-unit share of variance of h")
    ax2 = ax.twinx()
    for name, m in (("MoCo v3", "mocov3"), ("VICReg", "vicreg")):
        ax2.plot(eps, [mc[f"{m}_{suf[e]}"]["eff_rank"] for e in eps], "s:", color=COL[name], ms=2.5, lw=0.8)
    ax2.set_ylabel("effective rank of h (dotted)", color=MUTED); ax2.spines["right"].set_visible(True)
    ax.legend(loc="center left")
    style(ax, "MoCo v3: no collapse, spikes pushed apart", "")
    save(fig, "ext_moco")


# ---------------------------------------------------------------- scaling
def scaling():
    ds = json.load(open(A / "data_scaling.json"))
    pick = lambda key, **c: [r[key] for r in ds.values() if all(r.get(k) == v for k, v in c.items())]
    fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.1), constrained_layout=True)
    ax = axs[0]
    for d in (64, 128, 256, 512):
        for f, ls in ((1.0, "-"), (0.0625, "--")):
            m = np.array([ms(pick("hdb_default", axis="G", d=d, epochs=e, frac=f)) for e in (10, 30, 90)])
            ax.errorbar([10, 30, 90], m[:, 0], m[:, 1], color=WCOL[d], ls=ls, label=f"d={d}" if f == 1 else None, **EB)
    logx(ax, [10, 30, 90]); ax.set_xlabel("epochs"); ax.set_ylabel("units recovered (K unknown)")
    ax.set_ylim(30, 70); ax.legend(loc="lower right")
    ax.text(0.02, 0.98, "solid: all spikes\ndashed: 1/16", transform=ax.transAxes, va="top", fontsize=5.5, color=MUTED)
    style(ax, "B1 transductive", "a")
    ax = axs[1]
    ns = [1, 2, 4, 8, 16]
    for d in (64, 128, 256, 512):
        m = np.array([ms(pick("hdb_default", axis="B2", method="vicreg", d=d, steps=10840, n_rec=n)) for n in ns])
        ax.errorbar(ns, m[:, 0], m[:, 1], color=WCOL[d], label=f"d={d}", **EB)
    logx(ax, ns, 2); ax.set_xlabel("training recordings"); ax.set_ylim(15, 60)
    style(ax, "B2 unseen units", "b")
    ax = axs[2]
    tt = [3613, 10840, 32520]
    for n, c in ((1, "#C6DBEF"), (8, "#4292C6"), (16, "#08306B")):
        v = []
        for t in tt:
            x = pick("hdb_default", axis="B2x", d=128, n_rec=n, steps=t) if (t == 3613 and n > 1) else \
                pick("hdb_default", axis="B2", method="vicreg", d=128, n_rec=n, steps=t)
            v.append(ms(x))
        v = np.array(v)
        ax.errorbar(tt, v[:, 0], v[:, 1], color=c, label=f"n={n}", **EB)
    logx(ax, [3613, 10840, 32520]); ax.set_xticklabels(["3.6k", "10.8k", "32.5k"])
    ax.set_xlabel("training steps (d = 128)"); ax.set_ylim(15, 60); ax.legend(loc="lower right")
    style(ax, "B2 steps", "c")
    ax = axs[3]
    nu = [24, 48, 95, 190, 380, 757]
    m = np.array([ms([1 - k for k in pick("knn", axis="U", n_units=n)]) for n in nu])
    m1517 = ms([1 - k for k in pick("knn", axis="U2", total=11000, n_units=1517)])
    x = nu + ([1517] if not np.isnan(m1517[0]) else [])
    m = np.vstack([m, [m1517]]) if len(x) > len(nu) else m
    ax.errorbar(x, m[:, 0], m[:, 1], color="#0B3C7A", label="11k spikes", **EB)
    nu2 = [95, 190, 384, 757, 1517]
    m2 = np.array([ms([1 - k for k in pick("knn", axis="U2", total=40000, n_units=n)]) for n in nu2])
    if not np.isnan(m2[:, 0]).all():
        ax.errorbar(nu2, m2[:, 0], m2[:, 1], color="#E69F00", label="40k spikes", **EB)
    ax.set_yscale("log"); logx(ax, [24, 95, 380, 1517])
    ax.set_yticks([0.04, 0.06, 0.1]); ax.set_yticklabels(["0.04", "0.06", "0.10"]); ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("training units (total spikes fixed)"); ax.set_ylabel("kNN error, unseen units")
    ax.legend(loc="upper right")
    style(ax, "B3 units vs spikes", "d")
    save(fig, "ext_scaling")


# ---------------------------------------------------------------- experiment II
def exp2():
    r = json.load(open(A / "exp2_pretrain_dist.json"))
    ft = json.load(open(A / "ibl_finetune.json"))
    G = ["S1", "S2", "M1", "S3", "S4", "S5", "S6", "M2", "M3"]
    lab = dict(S1="sim v1", S2="sim v2", M1="sim mix", S3="same mice\nother days", S4="same day\nother probe",
               S5="other mice\nsame site", S6="other mice\nother sites", M2="real mix", M3="sim + real")
    gm = lambda g, m, e, k: ms([r[f"{g}_{m}_s{s}_e{e}"][k] for s in range(3) if f"{g}_{m}_s{s}_e{e}" in r])
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4), gridspec_kw=dict(width_ratios=[1.4, 1]), constrained_layout=True)
    ax = axs[0]
    x = np.arange(len(G))
    for j, (m, c) in enumerate((("equal", "#9ECAE1"), ("all", "#08519C"))):
        v = np.array([gm(g, m, 0, "loc5") for g in G])
        ax.bar(x + (j - 0.5) * 0.38, v[:, 0], 0.36, yerr=v[:, 1], color=c, error_kw=dict(lw=0.5, capsize=1),
               label="400 units" if m == "equal" else "all units")
    sc30 = ms([ft[f"scratch_e30_s{s}"]["loc5"] for s in range(3) if f"scratch_e30_s{s}" in ft])
    if not np.isnan(sc30[0]):
        ax.axhline(sc30[0], color=MUTED, lw=0.6, ls="--")
        ax.text(len(G) - 0.5, sc30[0] + 2, "from scratch, 30 epochs", ha="right", fontsize=5.5, color=MUTED)
    ax.set_xticks(x); ax.set_xticklabels([lab[g] for g in G], fontsize=5, rotation=45 if os.environ.get("ARXIV_FIG") else 30,
                                         ha="right", rotation_mode="anchor")
    ax.axvline(2.5, color="#DDDDDD", lw=0.5)
    ax.set_ylabel("units recovered, + location (K unknown)"); ax.legend(loc="upper left", bbox_to_anchor=(0, 0.9))
    style(ax, "IBL, pretrained encoder used without fine-tuning", "a")
    ax = axs[1]
    eps = [1, 3, 10, 30]
    for g, c in (("S1", "#E69F00"), ("S2", "#D55E00"), ("S3", "#4292C6"), ("S6", "#08519C"), ("M2", "#08306B")):
        v = np.array([gm(g, "all", e, "hdb_default") for e in eps])
        ax.errorbar(eps, v[:, 0], v[:, 1], color=c, label=lab[g].replace("\n", " "), **EB)
    sc = np.array([ms([ft[f"scratch_e{e}_s{s}"]["hdb_default"] for s in range(3) if f"scratch_e{e}_s{s}" in ft])
                   for e in eps])
    ax.errorbar(eps, sc[:, 0], sc[:, 1], color=INK, ls="--", label="from scratch", **EB)
    logx(ax, eps); ax.set_xlabel("fine-tuning epochs on the target"); ax.set_ylabel("units recovered (K unknown)")
    ax.legend(loc="upper left", fontsize=5.5)
    style(ax, "IBL, fine-tuned (all units pretraining)", "b")
    save(fig, "ext_exp2")



# ---------------------------------------------------------------- calibration (main text, Sec. 7.3-7.4)
def calib():
    d = json.load(open(A / "calibration.json"))
    T = [30, 60, 120, 300, 480]

    def m(key, st, k):
        v = [[d[x][key] for x in d if x.startswith(f"cal_t{t}_{st}_k{k}_s") and "_from" not in x] for t in T]
        return np.array([np.mean(a) for a in v]), np.array([np.std(a) for a in v])

    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3), constrained_layout=True)
    ax = axs[0]
    for lab, st, k, c, ls in (("pretrained, 366 steps", "pre", 366, COL["VICReg-LV"], "-"),
                              ("scratch, 3,660 steps", "scratch", 3660, COL["SimCLR τ=0.5"], "-"),
                              ("scratch, 366 steps", "scratch", 366, COL["SimCLR τ=0.5"], "--")):
        mu, sd = m("hdb_default", st, k)
        ax.errorbar(T, mu, sd, color=c, ls=ls, label=lab, **EB)
    # windows of the same length that lie within the drift (drift starts at 60 s): [60, 90) and [60, 120) s
    dr = [[d[x]["hdb_default"] for x in d if x.startswith(f"cal_t{t1}_pre_k366_s") and x.endswith("_from60")]
          for t1 in (90, 120)]
    if all(dr):
        ax.errorbar([30, 60], [np.mean(a) for a in dr], [np.std(a) for a in dr], color=COL["VICReg-LV"], ls="none",
                    marker="o", mfc="white", ms=3, capsize=1.5, elinewidth=0.6, label="pretrained, window within drift")
    z = np.mean([d[x]["hdb_default"] for x in d if x.startswith("cal_zero")])
    ax.axhline(z, color=MUTED, lw=0.6, ls=":")
    ax.text(32, z - 4.5, "pretrained, zero-shot", ha="left", fontsize=5.5, color=MUTED)
    logx(ax, T)
    ax.set_xlabel("calibration window (s)"); ax.set_ylabel("units recovered (K unknown)"); ax.set_ylim(0, 70)
    ax.legend(loc="lower center", ncol=2, columnspacing=1.0)
    style(ax, "Calibration on the first seconds of a session", "a")
    ax = axs[1]
    for lab, key, ls in (("offline HDBSCAN", "hdb_default", "-"), ("online, nearest centre", "online_units_noreject", "--"),
                         ("online, fixed rejection radius", "online_units", ":")):
        mu, sd = m(key, "pre", 366)
        ax.errorbar(T, mu, sd, color=COL["VICReg-LV"], ls=ls, label=lab, **EB)
    logx(ax, T)
    ax.set_xlabel("calibration window (s)"); ax.set_ylabel("units recovered (K unknown)"); ax.set_ylim(0, 70)
    ax.legend(loc="lower right")
    style(ax, "Online assignment after calibration (pretrained)", "b")
    save(fig, "ext_calib")

if __name__ == "__main__":
    which = sys.argv[1:] or ["curves", "scaling", "exp2", "calib"]
    for w in which:
        globals()[w]()
