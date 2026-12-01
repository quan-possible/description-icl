"""baseline_check.py: can a run's ESS be compared with the reference's, and what does it do with a description if not?

A run's ESS is read on its own error without a description (Definition 1), so it equals the reference's only if
the run both learns from demonstrations and uses the description as the reference does. Two tables separate the two:

  tables/llm_baseline_table.tex  root-mean-square error without a description at each demonstration count
  tables/llm_weight_table.tex    fitted weight on the prior mean for a reliable description (analyze.fit: regression
                                 of the predictions on the prior mean, the demonstrations' average and a constant),
                                 against the reference's c / (c + n). It uses no baseline curve.

  errors.csv (this folder)       every run's error at each count, without a description and with the c = 36
                                 description, reliable and unreliable, with 95% bootstrap intervals over tasks:
                                 the data of the appendix's error figure (docs/paper/figs/llm_error_figure.py)
  ess_by_precision.csv           every run's median ESS over n = 1, 2, 4 at each stated precision (c = 1, 4, 36),
                                 with 95% bootstrap intervals: the top row of the paper's Figure 4 (llm_figure.py)

Also printed: the baseline error as a ratio to the reference's, the weight on the demonstrations' average without a
description with the scatter around that fit, and each ESS on the run's own curve and on the reference's.

    cd results/llm-test && python3 extension/baseline_check.py
"""
import csv
import numpy as np
import score as S, analyze as A
from paper_tables import GAP, ROWS

t, G = S.t, S.G
runs = {r[0]: r for r in S.RUNS}
NB = (1, 2, 4, 8, 16, 24, 32, 64)  # counts shown in the baseline table
rms = lambda v: float(np.sqrt(np.nanmean(v)))
ybar = lambda n: t["y"][:, :n].mean(1)


def load(run, raw):
    return (S.reference(raw) if run == "Reference" else S.cells(*runs[run][1:], raw=raw))[0]


def weight(pred, m, n):
    ok = np.isfinite(pred)
    return A.fit(pred[ok], m[ok], ybar(n)[ok])[0]


def demo_fit(pred, n):
    """Weight on the demonstrations' average without a description, and the scatter of the replies around the fit."""
    ok = np.isfinite(pred); X = np.column_stack([ybar(n)[ok], np.ones(ok.sum())])
    coef = np.linalg.lstsq(X, pred[ok], rcond=None)[0]
    return coef[0], float(np.sqrt(np.mean((pred[ok] - X @ coef) ** 2)))


boots = np.random.default_rng(0).integers(0, 200, (500, 200)); errors, medians = [], []


def error(run, desc, n, v):
    """One row of errors.csv: the root-mean-square error of a cell with its 95% bootstrap interval over tasks."""
    b = np.sqrt(np.nanmean(v[boots], 1))
    errors.append(dict(run=run, description=desc, n=n, rmse=f"{rms(v):.4g}", lo=f"{np.percentile(b, 2.5):.4g}", hi=f"{np.percentile(b, 97.5):.4g}"))


ref_sq, ref_pr = load("Reference", False), load("Reference", True); base, wts, share = {}, {}, {}
SHARE = [("rel", 10, n) for n in (1, 2, 4)] + [("mix", 10, n) for n in (1, 2, 4, 8, 16)]  # the share table's columns


def within(pr, kind, tol, n, by=2):
    """Share of a cell's replies within `by` of the reference's prediction (the tolerance of the paper's Table tab:matched);
    for the unreliable description, over the relevant and the irrelevant arm together."""
    keys = [(kind, tol, n)] if kind == "rel" else [(kind, tol, arm, n) for arm in (True, False)]
    d = np.concatenate([np.abs(pr[k] - ref_pr[k]) for k in keys])
    return float(np.mean(d[np.isfinite(d)] <= by))


for run, _ in (r for r in ROWS if isinstance(r, tuple)):
    sq, pr = load(run, False), load(run, True)
    share[run] = [within(pr, *k) for k in SHARE]
    for n in G[1:]:
        error(run, "none", n, sq["none", n])
    for n in S.NS_REL:
        error(run, "reliable, c = 36", n, sq["rel", 10, n])
    for n in S.NS_MIX:  # the error the ESS is read at: 0.9 of the relevant arm's and 0.1 of the irrelevant arm's
        error(run, "unreliable (10%), c = 36", n, S.PREL * sq["mix", 10, True, n] + (1 - S.PREL) * sq["mix", 10, False, n])
    for tol, c in ((60, 1), (30, 4), (10, 36)):  # the paper's median ESS, on the run's own curve, at each stated precision
        med = lambda idx: float(np.median([S.ess(sq, "rel", tol, n, idx)[0] for n in (1, 2, 4)]))
        b = np.array([med(i) for i in boots])
        medians.append(dict(run=run, c=c, ess=f"{med(slice(None)):.4g}", lo=f"{np.percentile(b, 2.5):.4g}", hi=f"{np.percentile(b, 97.5):.4g}"))
    base[run] = [rms(sq["none", n]) for n in NB]
    wts[run] = [weight(pr["rel", tol, n], t[f"valid{tol}"].astype(float), n) for tol in (60, 30, 10) for n in (1, 2, 4)]
    on_ref = {**sq, **{k: v for k, v in ref_sq.items() if k[0] == "none"}}
    show = lambda s, kind, ns: " ".join(("  >64" if np.isinf(v) else f"{v:5.1f}") for v in (S.ess(s, kind, 10, n, slice(None))[0] for n in ns))
    print(f"\n{run}\n  error without a description / reference's: " + " ".join(f"{b / r:.2f}" for b, r in zip(base[run], base["Reference"])))
    print("  weight on the demonstrations' average (scatter), n = 2, 4, 8, 16: " + " ".join("%.2f (%.1f)" % demo_fit(pr["none", n], n) for n in (2, 4, 8, 16)))
    print("  weight on the prior mean, c = 1 | 4 | 36 at n = 1, 2, 4: " + " ".join(f"{v:.2f}" for v in wts[run]))
    print(f"  ESS, reliable c = 36, n = 0, 1, 2, 4: own curve {show(sq, 'rel', (0, 1, 2, 4))} | reference's {show(on_ref, 'rel', (0, 1, 2, 4))}")
    print(f"  ESS, unreliable c = 36, n = 1 to 16:  own curve {show(sq, 'mix', (1, 2, 4, 8, 16))} | reference's {show(on_ref, 'mix', (1, 2, 4, 8, 16))}")


for name, rows in (("errors.csv", errors), ("ess_by_precision.csv", medians)):
    with open(S.H / name, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)


def write(name, head, values, fmt):
    k = len(next(iter(values.values())))
    out = ["\\begin{tabular}{@{}l" + "r" * k + "@{}}", "\\toprule", *head, "\\midrule"]
    group = iter(["\\multicolumn{%d}{@{}l}{\\emph{With reasoning}} \\\\" % (k + 1), "\\multicolumn{%d}{@{}l}{\\emph{Without reasoning}} \\\\" % (k + 1)])
    for row in ROWS:
        out += (["\\midrule", next(group)] if row is None else ["\\addlinespace"] if row == GAP
                else [row[1] + " & " + " & ".join(f"${fmt(v)}$" for v in values[row[0]]) + " \\\\"])
    text = "\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n"
    (S.P.parents[1] / "docs/paper/tables" / name).write_text(text.replace("\\midrule\n\\midrule", "\\midrule"))


write("llm_baseline_table.tex", ["& " + " & ".join(f"$n={n}$" if j == 0 else f"${n}$" for j, n in enumerate(NB)) + " \\\\"], base, lambda v: f"{v:.1f}")
write("llm_weight_table.tex", ["& \\multicolumn{3}{c}{$c=1$} & \\multicolumn{3}{c}{$c=4$} & \\multicolumn{3}{c}{$c=36$} \\\\",
                               "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7} \\cmidrule(lr){8-10}",
                               "& " + " & ".join("$n=1$ & $2$ & $4$" for _ in range(3)) + " \\\\"], wts, lambda v: f"{v:.2f}")
ROWS = ROWS[1:]  # the reference is within 2 of itself: no row for it
write("llm_share_table.tex", ["& \\multicolumn{3}{c}{Reliable} & \\multicolumn{5}{c}{Unreliable, $p=0.9$} \\\\", "\\cmidrule(lr){2-4} \\cmidrule(lr){5-9}",
                              "& $n=1$ & $2$ & $4$ & $n=1$ & $2$ & $4$ & $8$ & $16$ \\\\"], share, lambda v: f"{int(100 * v + 0.5)}")
