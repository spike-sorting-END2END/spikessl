"""
Re-render figures for the single-column arXiv paper with larger text, without touching the frozen workshop figures.

The figure scripts were written for the AAAI two-column page (7.0 in wide, 7-pt text). The arXiv text width is
6.6 in, so those figures print at ~6.6-pt text. This wrapper runs a figure script with every figure at least
MIN_W inches wide shrunk by SCALE (fonts unchanged), so that text and marks print SCALE times larger once the figure
is scaled to the text width. Outputs that the script would write to the workshop folder
(aaai2027_neruoai_overleaf/Figures/) go to the arXiv folder instead; PNG previews go to stageA/analysis/arxiv_figs/.

  env -u LD_LIBRARY_PATH .venv/bin/python scripts/render_arxiv_figs.py <scale> <script.py> [script args...]
e.g. scripts/render_arxiv_figs.py 1.25 scripts/fig_intro.py
"""
import os
import runpy
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.figure as mfig  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WORKSHOP = ROOT / "figures"
ARXIV = ROOT / "figures"
PREVIEW = ROOT / "stageA" / "analysis" / "arxiv_figs"
MIN_W = 6.0

scale, script, args = float(sys.argv[1]), sys.argv[2], sys.argv[3:]


def shrink(figsize):
    if figsize is not None and figsize[0] >= MIN_W:
        return (figsize[0] / scale, figsize[1] / scale)
    return figsize


_figure, _subplots = plt.figure, plt.subplots
plt.figure = lambda *a, figsize=None, **k: _figure(*a, figsize=shrink(figsize), **k)
plt.subplots = lambda *a, figsize=None, **k: _subplots(*a, figsize=shrink(figsize), **k)

_savefig = mfig.Figure.savefig


def savefig(self, fname, *a, **k):
    p = Path(fname)
    if p.parent.resolve() == WORKSHOP.resolve():
        p = ARXIV / p.name
    elif p.suffix == ".png":
        PREVIEW.mkdir(parents=True, exist_ok=True)
        p = PREVIEW / p.name
    k.setdefault("bbox_inches", "tight")          # larger text must not be clipped at the figure edge
    k.setdefault("pad_inches", 0.02)
    print("saved", p)
    return _savefig(self, p, *a, **k)


mfig.Figure.savefig = savefig
os.environ["ARXIV_FIG"] = "1"
# legends drawn over data stay readable with larger text (the scripts set legend.frameon False in rcParams at import,
# so the frame is forced on each legend call)
import matplotlib.axes as maxes  # noqa: E402
_legend = maxes.Axes.legend


def legend(self, *a, **k):
    if os.environ.get("LEGEND_BELOW") and "bbox_to_anchor" not in k:
        # below the axes, so that no data are hidden (LEGEND_BELOW=1 in the environment)
        n = len(self.get_legend_handles_labels()[0])
        k.update(loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=2 if n > 2 else n, frameon=False,
                 columnspacing=0.8, handlelength=1.6)
    else:
        k.update(frameon=True, framealpha=0.85, edgecolor="none", facecolor="white")
    return _legend(self, *a, **k)


maxes.Axes.legend = legend
sys.argv = [script] + args
runpy.run_path(script, run_name="__main__")
