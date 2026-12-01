"""ess.pdf, Figure 2 of the paper: the Bayes-optimal ESS of a description; d = 5, a0 = 10.

(a) With no demonstrations given, against tau, the standard deviation of the task around the description's mean
(the paper's measure of specificity; the axis is reversed so that more specific is to the right; a0 = tau_0^2 in
the paper's notation), for a reliable description (p = 1, green)
and one that is relevant with probability 0.9 (pink). Dotted: the limit of the p = 0.9 ESS as tau -> 0 (the
r = 0 row of ess_curve.csv). Both ESS axes are logarithmic, so the capped p = 0.9 values (2 to 5) stay readable beside the reliable ones (up to 106).
(b) Squared error only: against the number of demonstrations n, for three c = 100 descriptions (ess_n_sq.csv):
reliable, unreliable (p = 0.9), and a reliable description of k = 3 of the 5 directions. 
The squared-error figure follows the reference papers' figures: two panels in a row on one ESS axis with a legend
in each (Raventos et al., 2023, Fig. 5), and in (b) plain lines against a linear count of demonstrations (Garg et
al., 2022, Fig. 2), since markers at every n would pile up at small n.

Style: paper_style.py (the Editorial Neutral binding). ess_curve.py and ess_n_sq.py compute the data; this script only draws it.

    python3 docs/paper/figs/ess_figure.py        # log loss: ess_curve.csv -> ess.pdf, panel (a) only
    python3 docs/paper/figs/ess_figure.py sq     # squared error: ess_curve_sq.csv, ess_n_sq.csv -> ess_sq.pdf
"""

import csv
import pathlib
import sys

import matplotlib.pyplot as plt

import paper_style as ps

here = pathlib.Path(__file__).parent
sq = sys.argv[1:] == ["sq"]
stem = "ess_sq" if sq else "ess"
RS = (0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001)
TAUS = [(r * 10) ** 0.5 for r in RS]  # tau^2 = r a0, a0 = 10; the precision is c = 1/tau^2
rows = [{k: float(v) for k, v in x.items()} for x in csv.DictReader((here / ("ess_curve_sq.csv" if sq else "ess_curve.csv")).open())]
curve = lambda p: [next(x["worth"] for x in rows if x["p"] == p and x["n"] == 0 and x["r"] == r) for r in RS]
cap = next(x["worth"] for x in rows if x["p"] == 0.9 and x["r"] == 0)

ps.use_style()
YT = [2, 5, 10, 20, 50, 100]
if sq:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(ps.WIDE, 2.7), layout="constrained", sharey=True, gridspec_kw=dict(wspace=0.06))
else:
    fig, ax = ps.figure(height=2.15)

# (a) the ESS with no demonstrations, against the description's standard deviation
for p, tone, name in ((1.0, ps.GREEN, "$p = 1$"), (0.9, ps.PINK, "$p = 0.9$")):
    ax.plot(TAUS, curve(p), color=tone.edge, lw=1.8, marker="o", ms=4.5, mfc=tone.fill, mec=tone.edge, mew=0.9, label=name)
ax.axhline(cap, color=ps.PINK.edge, lw=1.1, ls=(0, (1, 2)), label="limit of $p = 0.9$ as $\\tau \\to 0$")
ax.set_xscale("log"); ax.invert_xaxis()  # more specific (smaller tau) to the right
ax.set_xticks([2, 1, 0.5, 0.2, 0.1]); ax.set_xticklabels(["2", "1", "0.5", "0.2", "0.1"]); ax.minorticks_off()
ax.set_yscale("log"); ax.set_ylim(1.5, 160); ax.set_yticks(YT); ax.set_yticklabels([str(t) for t in YT]); ax.minorticks_off()
ax.set_xlabel("standard deviation $\\tau$  (more specific $\\rightarrow$)")
ax.set_ylabel("ESS (demonstrations)")
ps.style_axes(ax, grid_axis="y")
ax.legend(loc="upper left", handlelength=2.4)

if sq:  # (b) the same kinds of description at tau = 0.1, as demonstrations accumulate
    by_n = {}
    for x in csv.DictReader((here / "ess_n_sq.csv").open()):
        by_n.setdefault(x["kind"], []).append((int(x["n"]), float(x["ess"])))
    for kind, tone, lw, name in (("reliable", ps.GREEN, 1.8, "$p = 1$"), ("unreliable", ps.PINK, 1.8, "$p = 0.9$"),
                                 ("partial", ps.GREEN, 1.0, "$p = 1$, 3 of the 5 coordinates described")):
        ns, es = zip(*sorted(by_n[kind]))
        bx.plot(ns, es, color=tone.edge, lw=lw, label=name)
    bx.axvline(5, color=ps.SUBTLE, lw=0.8, ls=(0, (1, 2)))
    bx.annotate("$n = d$", (5, 1.5), xytext=(4, 5), textcoords="offset points", ha="left", va="bottom", color=ps.SUBTLE, fontsize=8)
    bx.set_xlim(-2, 102); bx.set_xticks([0, 25, 50, 75, 100])
    bx.set_xlabel("demonstrations in the prompt, $n$")
    ps.style_axes(bx, grid_axis="y")
    bx.legend(loc="lower right", handlelength=2.4)
    ps.panel_labels([ax, bx], titles=["ESS$_0$: no demonstrations", "ESS$_n$ at $\\tau = 0.1$"])
ps.save(fig, str(here / stem))
