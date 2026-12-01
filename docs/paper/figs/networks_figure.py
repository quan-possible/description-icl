"""networks.pdf, Figure 3 of the paper: meta-trained Transformers against the Bayes-optimal predictor, for the
specific description (c = 10), d = 5, a0 = 10, ESS with no demonstrations (the loose description is in Table 2).

(a) Trained and tested at the same reliability p: paired bars in the design system's bar style (light fill, stroke,
the value above) for the Bayes-optimal ESS on the network's prompts and the network's (its mean over training seeds;
error bars, the standard deviation across seeds); the ESS is in squared error.
(b) Trained at one reliability, tested at another: each cell is the network's ESS as a share of the
Bayes-optimal ESS for the test prompts, from the seed mean, shaded by how far it falls short. The outlined cells
are train = test. The test p = 0.99 column is left out: two of its three rows have two seeds, and its shares
(105%, 103%, 90%) sit within the Monte Carlo error of the Bayes-optimal value.

Style: paper_style.py (the Editorial Neutral binding). Reads results/rq3-meta-trained/summary.csv at the
repository root; writes networks.pdf beside this script.

    python3 docs/paper/figs/networks_figure.py
"""

import csv
import pathlib

import numpy as np
from matplotlib.colors import LinearSegmentedColormap

import paper_style as ps

here = pathlib.Path(__file__).parent
rows = list(csv.DictReader((here.parents[2] / "results" / "rq3-meta-trained" / "summary.csv").open()))
P = ["1.0", "0.99", "0.9"]


def row(p_train, p_test):
    """The setting over its seeds: mean network ESS, and its spread (standard deviation across seeds, or the
    standard error over prompts when there is one seed)."""
    zs = [z for z in rows if z["r"] == "0.01" and z["p_train"] == p_train and z["p_test"] == p_test]
    ess = np.array([float(z["net_ess"]) for z in zs])
    spread = float(zs[0]["net_ess_se"]) if len(zs) == 1 else float(ess.std(ddof=1))
    return dict(zs[0], net_ess=float(ess.mean()), net_ess_se=spread, seeds=len(zs))


ps.use_style()
fig, (a, b) = ps.figure(2, width=ps.WIDE, height=2.6, gridspec_kw=dict(width_ratios=[1.2, 1], wspace=0.1))

# (a) trained and tested at the same reliability: paired bars in the design system's bar style, the value above each
w = 0.36
for i, p in enumerate(P):
    z = row(p, p)
    bay, net, se = float(z["bayes_ess_prompts"]), float(z["net_ess"]), float(z["net_ess_se"])  # paired: same prompts
    t = ps.BLUE  # one color per series in the legend; the axis already says which p a bar is
    a.bar(i - w / 2, bay, w, color=ps.GRAY.fill, edgecolor=ps.GRAY.edge, lw=0.9, label="Bayes-optimal predictor" if i == 0 else None)
    a.bar(i + w / 2, net, w, color=t.fill, edgecolor=t.edge, lw=0.9, label="meta-trained Transformer" if i == 0 else None)
    a.errorbar(i + w / 2, net, yerr=se, color=t.edge, lw=1.1)
    a.annotate(f"{bay:.1f}", (i - w / 2, bay), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", color=ps.MUTED, fontsize=8)
    a.annotate(f"{net:.1f}", (i + w / 2, net + se), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", color=ps.MUTED, fontsize=8)
a.set_xticks(range(3)); a.set_xticklabels([f"$p$ = {float(p):g}" for p in P])
a.set_xlabel("reliability in training and in test")
a.set_ylabel("ESS (demonstrations)")
a.set_ylim(0, 19); a.set_yticks([0, 5, 10, 15])
a.legend(loc="upper right", ncol=1, handlelength=1.6)
ps.style_axes(a, grid_axis="y")

# (b) share of the Bayes-optimal ESS, trained (rows) against tested (columns), shaded by the shortfall
TEST = ["1.0", "0.9"]
share = np.full((3, 2), np.nan)
for i, pt in enumerate(P):
    for j, ps_ in enumerate(TEST):
        z = row(pt, ps_)
        share[i, j] = max(float(z["net_ess"]), 0) / float(z["calibrated_ess"])
cmap = LinearSegmentedColormap.from_list("short", ["#ffffff", ps.GRAY.edge])
b.imshow(1 - share, cmap=cmap, vmin=0, vmax=0.42, aspect="auto")
for i in range(3):
    for j in range(2):
        txt = "≤0%" if float(row(P[i], TEST[j])["net_ess"]) <= 0 else f"{share[i, j]:.0%}"
        same = P[i] == TEST[j]  # the outlined cells say what the outline means
        b.text(j, i - (0.12 if same else 0), txt, ha="center", va="center", color=ps.TEXT, fontsize=9)
        if same:
            b.text(j, i + 0.2, "training $p$ = test $p$", ha="center", va="center", color=ps.MUTED, fontsize=7.2)
for k in (0.5, 1.5):  # white gutters between the cells
    b.axhline(k, color="white", lw=2.5)
b.axvline(0.5, color="white", lw=2.5)
for k in range(2):  # outline the cells where training matches the test
    i = P.index(TEST[k])
    b.add_patch(__import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle((k - 0.46, i - 0.45), 0.92, 0.9, fill=False, edgecolor=ps.TEXT, lw=0.9))
for side in ("top", "right", "bottom", "left"):
    b.spines[side].set_visible(True); b.spines[side].set_color(ps.SPINE); b.spines[side].set_linewidth(0.8)
b.set_xticks(range(2)); b.set_xticklabels([f"$p$ = {float(p):g}" for p in TEST])
b.set_yticks(range(3)); b.set_yticklabels([f"$p$ = {float(p):g}" for p in P])
b.set_xlabel("reliability in test"); b.set_ylabel("reliability in training")
b.tick_params(length=0, pad=6)
ps.panel_labels((a, b), titles=["trained and tested at the same $p$  ($c = 1/\\tau^2 = 10$, $n = 0$)", "share of the Bayes-optimal ESS"])
ps.save(fig, str(here / "networks"))
