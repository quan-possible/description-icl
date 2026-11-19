"""trust_scatter.py: the scatterplot behind trust_slope.py's slopes (thesis Section 7.3; Prof. Kong's thesis comment 8).
Each point is one reply at the stated 50% chance, pooled over n = 1, 2, 4, on tasks with |m - ybar| >= 30,
for GPT-6 Sol, Haiku 5.5 and Opus 4.6 with reasoning.
x: the reference's posterior relevance probability pi_n. y: the reply's normalized description weight,
(pred - ybar)/(m - ybar) divided by c/(c + n). A model that updates as the reference does lies on the 45-degree line;
fixed-weight averaging lies on the horizontal line at the stated 0.5.
Writes trust_scatter.pdf and trust_scatter.svg next to this script.

    uv run python results/llm-test/stated-fallback/trust_scatter.py
"""
import contextlib
import io
import pathlib
import sys

import numpy as np

H = pathlib.Path(__file__).parent
sys.path.insert(0, str(H.parent)); sys.path.insert(0, str(H))
import llm_test as T
import paper_style as ps

with contextlib.redirect_stdout(io.StringIO()):  # compare.py prints its table on import
    import compare as C

t, K, p = C.t, C.K, 0.5
YLIM = (-0.25, 1.3)


def points(d, idx):
    Q, P = [], []
    for n in (1, 2, 4):
        cond = (T.MAIN, 10, True, p)
        m, yb = T.stated(t, cond)[:K].astype(float), t["y"][:K, :n].mean(1)
        bayes = T.ideal_mean(t, cond, n, p)[:K]
        pred = np.array([C.number(d, idx(n, i)) for i in range(K)])
        ok = (np.abs(m - yb) >= 30) & ~np.isnan(pred)
        k = 36 / (36 + n)
        Q += list((pred[ok] - yb[ok]) / (m[ok] - yb[ok]) / k); P += list((bayes[ok] - yb[ok]) / (m[ok] - yb[ok]) / k)
    return np.array(P), np.array(Q)


# (unstated replies, stated replies, panel title); Opus 4.6's two runs are not in compare.py's tables
RUNS = [(C.ORIG["GPT-6 Sol, low"], C.NEW["GPT-6 Sol, low"], "(a) GPT-6 Sol, low effort"),
        (C.ORIG["Haiku 5.5, medium"], C.NEW["Haiku 5.5, medium"], "(b) Haiku 5.5, medium effort"),
        (H.parent / "haiku/replies-opus46-high", H / "replies-opus46-high", "(c) Opus 4.6, high effort")]
ps.use_style()
fig, axes = ps.figure(ncols=3, width=6.5, height=2.9, sharey=True, gridspec_kw=dict(wspace=0.06))
for ax, (orig, new, title) in zip(axes, RUNS):
    ax.plot([0, 1], [0, 1], zorder=1, **ps.BAYES)
    ax.axhline(p, color=ps.SUBTLE, lw=1, ls=(0, (1, 2)), zorder=1)
    for lab, d, idx, style in (
        ("unstated", orig, lambda n, i: C.orig_index[(p, n)] * K + i, dict(mfc="white", mec=ps.GRAY.edge, alpha=0.9)),
        ("stated", new, lambda n, i: C.CELLS.index((p, n)) * K + i, dict(mfc=ps.BLUE.edge, mec=ps.BLUE.edge, alpha=0.55)),
    ):
        P, Q = points(d, idx)
        out = (Q < YLIM[0]) | (Q > YLIM[1])
        ax.plot(P[~out], Q[~out], "o", ms=3.4, mew=0.8, ls="none", zorder=3 if lab == "stated" else 2, **style)
        print(f"{title:30s} {lab:8s}: {len(P)} replies, slope {np.polyfit(P, Q, 1)[0]:.2f}, {out.sum()} outside the plotted range "
              f"({Q.min():.2f} to {Q.max():.2f})")
    ax.set_xlim(0, 1); ax.set_ylim(*YLIM)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_title(title, fontsize=8.6, color=ps.TEXT, loc="left")
    ps.style_axes(ax, grid_axis="both")
axes[0].set_ylabel("normalized description weight")
fig.supxlabel("reference's posterior relevance probability $\\pi_n$", fontsize=8.6, color=ps.TEXT)
axes[0].plot([], [], "o", ms=4, mew=0.8, ls="none", mfc=ps.BLUE.edge, mec=ps.BLUE.edge, alpha=0.7, label="baseline prior stated")
axes[0].plot([], [], "o", ms=4, mew=0.8, ls="none", mfc="white", mec=ps.GRAY.edge, label="baseline prior not stated")
axes[0].plot([], [], label="updates as the reference does", **ps.BAYES)
axes[0].plot([], [], color=ps.SUBTLE, lw=1, ls=(0, (1, 2)), label="keeps the stated 50%")
fig.legend(loc="outside upper center", ncol=2, fontsize=7.8, handlelength=2.2, handletextpad=0.5, columnspacing=2.0)
ps.save(fig, str(H / "trust_scatter"))
