"""wording_table.py: the wording test with reasoning, as a table (wording_table.tex, beside this script). The paper
quotes the standard-error column in its text (Appendix C, "Another Wording of the Same Prior") and has no table.

Design audit of 1 Dec 2026: only "An earlier estimate put its mean at m, with a standard error of tau" states the same
prior as the original sentence, so only it is scored against the reference (share of replies within 2). "About m, give
or take tau" and "Mean: m +- tau" do not fix a prior, so for them the table reports behaviour: the share of replies
that repeat the stated mean (within 0.5), at c = 1 and at c = 4, where repeating it is wrong under every reading of
tau (at c = 36 the reference's own answer is close to the stated mean). Replies with no recorded reasoning are left
out, since the test is of the models with reasoning; their count is printed. A run that has not answered all 5,400
prompts is left out of the table. Run from results/llm-test/sol-check."""
import pathlib
import sys

import numpy as np

import wording_split as W
from wording_split import T

PAPER = pathlib.Path(__file__).resolve().parent
RUNS = [("GPT-6 Sol (high)", "replies-gpt-6-sol-high-paraphrase"), ("GPT-6.1 Terra (high)", "replies-gpt-6.1-terra-high-paraphrase"),
        ("Opus 4.6 (high)", "../haiku/replies-opus46-high-paraphrase"), ("Gemma 4 31B", "gemma31-reason-paraphrase.jsonl"),
        ("Haiku 5.5 (high)", "../cloud/haiku-paraphrase")]


def shares(got, k, tol):
    """(within 2 of the reference, repeats the stated mean, reasoned answers, answers without reasoning, missing)
    over wording k's prompts at stated sd tol (None: all three), reasoned replies only."""
    ok = rep = ans = bare = miss = 0
    for j, tl in enumerate(T.REGIMES[T.MAIN]):
        if tol and tl != tol:
            continue
        for i, n in enumerate(T.ABLATION_NS):
            cond = (T.MAIN, tl, True, None); cell = 9 * (k - 1) + 3 * j + i
            m = T.stated(W.TASKS, cond)[:W.K].astype(float); ideal = T.ideal_mean(W.TASKS, cond, n)[:W.K]
            for q in range(W.K):
                if cell * W.K + q not in got:
                    miss += 1; continue
                text, th = got[cell * W.K + q]; v = T.read_number(text)
                if v is None or v != v:
                    miss += 1; continue
                if not th:
                    bare += 1; continue
                ans += 1; ok += abs(v - ideal[q]) <= 2; rep += abs(v - m[q]) < 0.5
    return ok / max(ans, 1), rep / max(ans, 1), ans, bare, miss


pct = lambda x: f"${round(100 * x)}\\%$"
rows = []
for name, run in RUNS:
    got = W.replies(run)
    if len(got) < 5400:
        print(f"{name}: {len(got)} of 5,400 replies, left out of the table"); continue
    se = shares(got, 3, None)
    inf = [shares(got, k, tol) for k in (1, 2) for tol in (60, 30)]
    print(name, "standard error: reasoned", se[2], "no reasoning", se[3], "missing", se[4], "| informal cells (reasoned, no reasoning, missing):",
          [c[2:] for c in inf], "| within 2 of the reference, informal, all precisions:", [f"{shares(got, k, None)[0]:.0%}" for k in (1, 2)])
    rows.append(name + f" & {pct(se[0])} & " + " & ".join(pct(c[1]) for c in inf) + " \\\\")
out = ["\\begin{tabular}{@{}lccccc@{}}", "\\toprule",
       "& standard error & \\multicolumn{2}{c}{about, give or take} & \\multicolumn{2}{c}{$\\pm$} \\\\",
       "\\cmidrule(lr){3-4} \\cmidrule(lr){5-6}",
       "& within $2$ & $c=1$ & $c=4$ & $c=1$ & $c=4$ \\\\", "\\midrule", *rows,
       "\\bottomrule", "\\end{tabular}"]
(PAPER / "wording_table.tex").write_text("% Written by results/llm-test/sol-check/wording_table.py.\n" + "\n".join(out) + "\n")
print("\n".join(out))
