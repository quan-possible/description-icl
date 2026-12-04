"""reply_level_out.py: the paper's tables and the thesis's scatterplot from reply_level.py, for the runs the paper
reports (each model at its reported effort, GPT-6 Sol and GPT-6.1 Terra without tools).

Writes docs/paper/tables/llm_fallback_table.tex (fitted weights in the mixed-reliability design),
llm_replylevel_table.tex (individual replies at p = 0.5), llm_matched_table.tex (the mixed design's median ESS; rows
already in ../stated-matched/matched.csv keep that file's values), and
../stated-fallback/trust_scatter_reported.{pdf,svg}. The warning that leaves the alternative open has no table in the
paper since 3 Dec; its shares and slopes are printed, and the paper quotes them in one paragraph.

    cd results/llm-test/extension && python3 reply_level.py > reply_level.txt && python3 reply_level_out.py
"""
import csv, pathlib, sys
import numpy as np
import reply_level as L
X, T, t, K, NS, P = L.X, L.T, L.t, L.K, L.NS, L.P
TAB = P.parent.parent / "docs/paper/tables"
sys.path.append(str(P.parent.parent / "docs/paper/figs"))
WITH = [("GPT-6 Sol, high", "GPT-6 Sol (high)"), ("GPT-6.1 Terra, high", "GPT-6.1 Terra (high)"), ("Opus 4.6, high", "Opus~4.6 (high)"), ("Gemma 4 31B, reasoning", "Gemma~4 31B"),
        None, ("Qwen3.8 27B, reasoning", "Qwen3.8 27B (medium)"), ("Qwen3.5 9B, reasoning", "Qwen3.5 9B"), ("gpt-oss-20b, medium", "gpt-oss-20b (medium)"), ("Haiku 5.5, high", "Haiku~5.5 (high)")]
WITHOUT = [("GPT-6 Sol, none", "GPT-6 Sol"), ("GPT-6.1 Terra, none", "GPT-6.1 Terra"), ("Opus 4.6, none", "Opus~4.6"), ("Gemma 4 31B, none", "Gemma~4 31B"),
           None, ("Qwen3.8 27B, none", "Qwen3.8 27B"), ("Qwen3.5 9B, none", "Qwen3.5 9B"), ("gpt-oss-20b, none", "gpt-oss-20b")]
rows = {r["run"]: r for r in csv.DictReader(open(L.H / "reply_level.csv"))}
f2 = lambda v: f"${float(v):.2f}$".replace("-", "{-}")
pc = lambda v: f"${round(100 * float(v))}$"


def block(names, cells):
    return "\n".join("\\addlinespace" if x is None else f"{x[1]} & " + " & ".join(cells(rows[x[0]])) + " \\\\" for x in names)


# fitted weights: the reference's and fixed-weight averaging's on the same tasks
ref_w, fix_w = [], []
for p in (0.5, 0.9):
    cond = (T.MAIN, 10, True, p); m = T.stated(t, cond).astype(float)
    for n in NS:
        yb = t["y"][:, :n].mean(1)
        ref_w.append(L.fitted(T.ideal_mean(t, cond, n, p), m, yb)); fix_w.append(p * 36 / (36 + n))
head = ("\\begin{tabular}{lcccccc}\n\\toprule\n& \\multicolumn{3}{c}{$p=0.5$} & \\multicolumn{3}{c}{$p=0.9$} \\\\\n\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}\n"
        "& $n=1$ & $2$ & $4$ & $1$ & $2$ & $4$ \\\\\n\\midrule\n"
        f"Reference & {' & '.join(f2(v) for v in ref_w)} \\\\\nFixed weights & {' & '.join(f2(v) for v in fix_w)} \\\\\n\\midrule\n")
for name, lab in (("llm_fallback_table.tex", "stated"),):  # the paper has no table for the warning without an alternative
    cells = lambda r: [f2(r[f"w_{lab}_{p}_{n}"]) for p in (0.5, 0.9) for n in NS]
    open(TAB / name, "w").write(head + block(WITH, cells) + "\n\\bottomrule\n\\end{tabular}\n")

# individual replies at a stated 50%
for r in rows.values():  # the warning without an alternative: quoted in the paper's text, not tabulated
    print(f"{r['run']:28s} alternative left open: within 2 of fixed weights {pc(r['within2_fixed_open_0.5'])}, slope {f2(r['slope_open_0.5'])}")
cells = lambda r: [pc(r["within2_ref_stated_0.5"]), pc(r["closer_stated_0.5"]),
                   f2(r['slope_stated_0.5']) + " " + f"$[{float(r['slope_lo_stated_0.5']):.2f}, {float(r['slope_hi_stated_0.5']):.2f}]$".replace("-", "{-}")]
open(TAB / "llm_replylevel_table.tex", "w").write(
    "\\begin{tabular}{@{}lccc@{}}\n\\toprule\n"
    "& \\shortstack{within $2$ of\\\\reference (\\%)} & \\shortstack{closer to\\\\reference (\\%)} & slope \\\\\n\\midrule\n"
    "\\multicolumn{4}{@{}l}{\\emph{With reasoning}} \\\\\n" + block(WITH, cells) + "\n\\midrule\n\\multicolumn{4}{@{}l}{\\emph{Without reasoning}} \\\\\n" + block(WITHOUT, cells) + "\n\\bottomrule\n\\end{tabular}\n")

# the mixed design's median ESS and shares; matched.csv's rows (the paper's since 23 Nov) keep its values
old = {(r["run"], r["stated"]): r for r in csv.DictReader(open(P / "stated-matched/matched.csv"))}


def mixed_cells(r):
    out = []
    for p, st in ((0.9, "10"), (0.5, "50")):
        o = old.get((r["run"], st))
        e, lo, hi, rel, irr = ([float(o[k]) for k in ("ess", "lo", "hi", "rel_ref", "irr_ref")] if o else
                               [float(r[f"mix_{k}_{p}"]) for k in ("ess", "lo", "hi", "rel", "irr")])
        e = round(e, 1) + 0.0  # no "-0.0"
        cens = abs(e + 1.0) < 1e-9  # the median is the count n = 2, where 1 - n is the censoring bound
        out += ["$\\le-1.0$" if cens else f"${e:.1f}\\ [{lo:.1f},{hi:.1f}]$", f"${round(100 * rel)}\\%$", f"${round(100 * irr)}\\%$"]
    return out


def rule(name):
    return f"${float(old[name, '10']['ess']):.1f}\\ [{float(old[name, '10']['lo']):.1f},{float(old[name, '10']['hi']):.1f}]$ & & & " + \
           ("$\\le-1.0$" if name == "ignores warning" else f"${float(old[name, '50']['ess']):.1f}\\ [{float(old[name, '50']['lo']):.1f},{float(old[name, '50']['hi']):.1f}]$") + " & &"


open(TAB / "llm_matched_table.tex", "w").write(
    "\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n& \\multicolumn{3}{c}{$p=0.9$} & \\multicolumn{3}{c}{$p=0.5$} \\\\\n\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}\n& ESS & rel. & irr. & ESS & rel. & irr. \\\\\n\\midrule\n"
    f"Reference & {rule('reference')} \\\\\nFixed weights & {rule('fixed weights')} \\\\\nIgnores the warning & {rule('ignores warning')} \\\\\n\\midrule\n"
    "\\multicolumn{7}{@{}l}{\\emph{With reasoning}} \\\\\n" + block(WITH, mixed_cells) + "\n\\midrule\n\\multicolumn{7}{@{}l}{\\emph{Without reasoning}} \\\\\n" + block(WITHOUT, mixed_cells) + "\n\\bottomrule\n\\end{tabular}\n")

# the scatterplot: one panel for each model compared with the reference by ESS
import paper_style as ps
p = 0.5; cond = (T.MAIN, 10, True, p); m = T.stated(t, cond).astype(float); YLIM = (-0.25, 1.3)
RUN = {r[0]: r for r in X.RUNS}


def points(got):
    Q, PI = [], []
    for n in NS:
        yb = t["y"][:, :n].mean(1); ref = T.ideal_mean(t, cond, n, p); k = 36 / (36 + n)
        use = np.isfinite(got[n]) & (np.abs(m - yb) >= 30)
        Q += list((got[n][use] - yb[use]) / (m[use] - yb[use]) / k); PI += list((ref[use] - yb[use]) / (m[use] - yb[use]) / k)
    return np.array(PI), np.array(Q)


ps.use_style()
fig, axes = ps.figure(ncols=4, width=6.5, height=2.6, sharey=True, gridspec_kw=dict(wspace=0.08))
for ax, (name, title) in zip(axes, [x for x in WITH[:4]]):
    pred, frel, _ = L.gather(*RUN[name][1:])
    ax.plot([0, 1], [0, 1], zorder=1, **ps.BAYES); ax.axhline(p, color=ps.SUBTLE, lw=1, ls=(0, (1, 2)), zorder=1)
    low = {}
    for lab, got, style in (("open", {n: pred[X.main_cell[cond, n]] for n in NS}, dict(mfc="white", mec=ps.GRAY.edge, alpha=0.9)),
                            ("stated", {n: frel[p, n] for n in NS}, dict(mfc=ps.BLUE.edge, mec=ps.BLUE.edge, alpha=0.55))):
        PI, Q = points(got); out = (Q < YLIM[0]) | (Q > YLIM[1]); low[lab] = Q[PI < 0.5].mean()
        ax.plot(PI[~out], Q[~out], "o", ms=3.0, mew=0.8, ls="none", zorder=3 if lab == "stated" else 2, **style)
        print(f"{title:22s} {lab:6s}: {len(PI)} replies, slope {np.polyfit(PI, Q, 1)[0]:.2f}, intercept {np.polyfit(PI, Q, 1)[1]:.2f}, R^2 {np.corrcoef(PI, Q)[0, 1] ** 2:.2f}, "
              f"{out.sum()} outside the plotted range; {int((PI < 0.5).sum())} replies with pi < 0.5 (mean {PI[PI < 0.5].mean():.2f}): mean normalized weight {low[lab]:.2f}")
    ax.set_xlim(0, 1); ax.set_ylim(*YLIM); ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_title(title.replace("~", " ").replace(" (high)", ""), fontsize=8.6, color=ps.TEXT, loc="left"); ps.style_axes(ax, grid_axis="both")
axes[0].set_ylabel("normalized description weight")
fig.supxlabel("reference's posterior relevance probability $\\pi_n$", fontsize=8.6, color=ps.TEXT)
axes[0].plot([], [], "o", ms=4, mew=0.8, ls="none", mfc=ps.BLUE.edge, mec=ps.BLUE.edge, alpha=0.7, label="alternative stated")
axes[0].plot([], [], "o", ms=4, mew=0.8, ls="none", mfc="white", mec=ps.GRAY.edge, label="alternative left open")
axes[0].plot([], [], label="updates as the reference does", **ps.BAYES)
axes[0].plot([], [], color=ps.SUBTLE, lw=1, ls=(0, (1, 2)), label="keeps the stated 50%")
fig.legend(loc="outside upper center", ncol=4, fontsize=7.4, handlelength=2.0, handletextpad=0.5, columnspacing=1.4)
ps.save(fig, str(P / "stated-fallback/trust_scatter_reported"))
