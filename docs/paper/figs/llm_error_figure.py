"""llm_error.pdf, the appendix's companion to Figure 4: each language model's error against the Bayesian reference's.

One small panel per model, so that each panel asks one question: does the model's line lie on the reference's? The
two wide gray lines are the reference: its error with the description (dark) and with demonstrations alone (light).
Over them, the model's error with the description, with reasoning (blue) and without it (orange), with 95% bootstrap
intervals over tasks as bands; the dotted lines are the same two runs with demonstrations alone. In each block of
two rows, the upper row is a reliable description of precision c = 36 and the lower row the same description when
it is irrelevant one time in ten and the prompt says so (p = 0.9). The upper block holds the four models of Figure
4; the lower block the four models reported only in the appendix.

Figure 4 shows ESS, the paper's measure. An ESS is read on a model's own no-description curve, so it is undefined
or not comparable for the runs whose curve departs from the reference's. This figure shows the errors the ESS is
computed from, which are defined for every run: the dotted lines show each run's own curve beside the reference's,
and so which runs Figure 4 can include.

Data: results/llm-test/extension/errors.csv (extension/baseline_check.py).

    python3 docs/paper/figs/llm_error_figure.py
"""
import csv
import pathlib

from matplotlib.lines import Line2D

import paper_style as ps

here = pathlib.Path(__file__).resolve().parent
DATA = here.parents[2] / "results/llm-test/extension/errors.csv"
BLOCKS = [{"GPT-6 Sol": "high", "GPT-6.1 Terra": "high", "Opus 4.6": "high", "Gemma 4 31B": "reasoning"},  # Figure 4's models
          {"Qwen3.8 27B": "reasoning", "Qwen3.5 9B": "reasoning", "gpt-oss-20b": "medium", "Haiku 5.5": "high"}]
ROWS = [("reliable, c = 36", "reliable description", (0, 1, 2, 4)), ("unreliable (10%), c = 36", "may be wrong ($p = 0.9$)", (0, 1, 2, 4, 8, 16))]
ON, OFF = "#3682b9", "#d08a4e"  # with reasoning, without it
REF, REF_NONE = dict(color="#8f8f8f", lw=3.4, solid_capstyle="round", zorder=1), dict(color="#d2d2d2", lw=3.4, solid_capstyle="round", zorder=1)
LINE = {"on": dict(color=ON, lw=1.4, marker="o", ms=3, mfc=ON, mec=ON, mew=0.9, zorder=5),
        "off": dict(color=OFF, lw=1.4, marker="o", ms=3, mfc="white", mec=OFF, mew=0.9, zorder=4)}
DOTS = dict(lw=1, ls=(0, (1, 1.7)), zorder=3)  # a run with demonstrations alone

val = {(r["run"], r["description"], int(r["n"])): tuple(float(r[k]) for k in ("rmse", "lo", "hi")) for r in csv.DictReader(open(DATA))}

ps.use_style()
fig, axes = ps.plt.subplots(4, 4, figsize=(ps.WIDE, 6.4), layout="constrained", sharey=True)
fig.get_layout_engine().set(w_pad=0.02, h_pad=0.06, wspace=0.03, hspace=0.06)
for b, block in enumerate(BLOCKS):
    for i, (desc, label, ns) in enumerate(ROWS):
        x = list(range(len(ns)))
        shown = [(k, n) for k, n in zip(x, ns) if n >= 1]  # the no-description curves start at one demonstration
        for j, (model, effort) in enumerate(block.items()):
            ax = axes[2 * b + i, j]
            ax.plot([k for k, _ in shown], [val["Reference", "none", n][0] for _, n in shown], **REF_NONE)
            ax.plot(x, [val["Reference", desc, n][0] for n in ns], **REF)
            for mode, run in (("off", f"{model}, none"), ("on", f"{model}, {effort}")):
                if (run, desc, ns[0]) not in val:  # Haiku 5.5 runs only with reasoning
                    continue
                y, lo, hi = ([val[run, desc, n][k] for n in ns] for k in range(3))
                ax.plot([k for k, _ in shown], [val[run, "none", n][0] for _, n in shown], color=LINE[mode]["color"], **DOTS)
                ax.fill_between(x, lo, hi, color=LINE[mode]["color"], alpha=0.13, lw=0, zorder=2)
                ax.plot(x, y, **LINE[mode])
            if i == 0:
                ax.set_title(model, fontsize=8.2, color=ps.TEXT)
            if (i, model) == (0, "Haiku 5.5"):  # why this column has no orange line
                ax.text(0.42, 0.42, "runs only\nwith reasoning", transform=ax.transAxes, ha="center", va="center", fontsize=6.6, color=ps.SUBTLE, linespacing=1.2)
            ax.set_yscale("log")
            ax.set_ylim(7, 95)
            ax.set_yticks([10, 20, 40, 80], ["10", "20", "40", "80"])
            ax.minorticks_off()
            ax.set_xticks(x, [str(n) for n in ns])
            ax.set_xlim(-0.35, len(ns) - 0.65)
            ax.tick_params(labelsize=7, length=0, pad=2)
            ps.style_axes(ax, grid_axis="y")
        axes[2 * b + i, 0].set_ylabel(f"{label}\nerror (RMSE)", fontsize=8, linespacing=1.3)
fig.supxlabel("demonstrations in the prompt, $n$", fontsize=8.4, color=ps.MUTED)
key = lambda d: {k: v for k, v in d.items() if k != "zorder"}
h = [Line2D([], [], label="with reasoning", **key(LINE["on"])), Line2D([], [], label="Bayesian reference", **key(REF)),
     Line2D([], [], label="without reasoning", **key(LINE["off"])), Line2D([], [], label="Bayesian reference, no description", **key(REF_NONE)),
     Line2D([], [], label="the same runs, no description", color=ps.MUTED, **key(DOTS))]  # three columns, filled downward
fig.legend(handles=h, loc="outside upper center", ncol=3, fontsize=8, handlelength=2.6, handletextpad=0.5, columnspacing=2, labelspacing=0.35)
ps.save(fig, str(here / "llm_error"))
