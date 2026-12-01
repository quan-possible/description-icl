"""llm_ess.pdf, Figure 4: each main language model's ESS against the Bayesian reference's.

One small panel per model, three lines a panel: the reference's ESS (wide gray), the model's with reasoning (blue)
and without it (orange), with 95% bootstrap intervals over tasks as bands. Top row: a reliable description of
precision c = 36. Bottom row: the same description when it is irrelevant one time in ten and the prompt says so
(p = 0.9). The columns are the models run in both modes whose error without a description matches the reference's
in both, so every ESS here is defined and comparable with the reference's. The other models are in the appendix's
companion figure, by error (llm_error_figure.py).

Data: results/llm-test/extension/extension.csv (extension/score.py --partial).

    python3 docs/paper/figs/llm_figure.py
"""
import csv
import math
import pathlib

from matplotlib.lines import Line2D

import paper_style as ps

here = pathlib.Path(__file__).resolve().parent
DATA = here.parents[2] / "results/llm-test/extension/extension.csv"
WITH = {"GPT-6 Sol": "high", "GPT-6.1 Terra": "high", "Opus 4.6": "high", "Gemma 4 31B": "reasoning"}
ROWS = [("reliable, c = 36", "reliable", (0, 1, 2, 4), (-3, 56), (0, 20, 40)),
        ("unreliable (10%), c = 36", "$p = 0.9$", (0, 1, 2, 4, 8, 16), (-6, 30), (0, 10, 20))]
ON, OFF = "#3682b9", "#d08a4e"  # with reasoning, without it: the error figure's two colors
REF = dict(color="#8f8f8f", lw=3.4, solid_capstyle="round", zorder=1)
LINE = {"on": dict(color=ON, lw=1.4, marker="o", ms=3, mfc=ON, mec=ON, mew=0.9, zorder=5),
        "off": dict(color=OFF, lw=1.4, marker="o", ms=3, mfc="white", mec=OFF, mew=0.9, zorder=4)}

val = {(r["run"], r["description"], int(r["n"])): tuple(float(r[k]) for k in ("ess", "lo", "hi")) for r in csv.DictReader(open(DATA))}

ps.use_style()
fig, axes = ps.plt.subplots(2, 4, figsize=(ps.WIDE, 2.5), layout="constrained", sharey="row")
fig.get_layout_engine().set(w_pad=0.02, h_pad=0.06, wspace=0.03, hspace=0.06)
for i, (desc, label, ns, ylim, ticks) in enumerate(ROWS):
    x = list(range(len(ns)))
    for j, (model, effort) in enumerate(WITH.items()):
        ax = axes[i, j]
        ax.plot(x, [val["Reference", desc, n][0] for n in ns], **REF)
        for mode, run in (("off", f"{model}, none"), ("on", f"{model}, {effort}")):
            y, lo, hi = ([val[run, desc, n][k] for n in ns] for k in range(3))
            assert all(math.isfinite(v) and v < 1e8 for v in y), (run, desc)  # these four have every ESS
            hi = [min(h, ylim[1]) for h in hi]  # an interval with no upper end runs to the top of the panel
            ax.fill_between(x, lo, hi, color=LINE[mode]["color"], alpha=0.13, lw=0, zorder=2)
            ax.plot(x, y, **LINE[mode])
        if i == 0:
            ax.set_title(model, fontsize=8.2, color=ps.TEXT)
        ax.set_ylim(*ylim)
        ax.set_yticks(ticks)
        ax.set_xticks(x, [str(n) for n in ns])
        ax.set_xlim(-0.35, len(ns) - 0.65)
        ax.tick_params(labelsize=7, length=0, pad=2)
        ps.style_axes(ax, grid_axis="y")
    axes[i, 0].set_ylabel(f"ESS, {label}", fontsize=8)
fig.supxlabel("demonstrations in the prompt, $n$", fontsize=8.4, color=ps.MUTED)
key = lambda d: {k: v for k, v in d.items() if k != "zorder"}
h = [Line2D([], [], label="with reasoning", **key(LINE["on"])), Line2D([], [], label="without reasoning", **key(LINE["off"])),
     Line2D([], [], label="Bayesian reference", **key(REF))]
fig.legend(handles=h, loc="outside upper center", ncol=3, fontsize=8, handlelength=2.6, handletextpad=0.5, columnspacing=2)
ps.save(fig, str(here / "llm_ess"))
