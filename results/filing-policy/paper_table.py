"""paper_table.py: the paper's two message-sorting tables and the numbers its text quotes, from the runs report.py scores.

Writes docs/paper/tables/llm_sort_table.tex (each note's ESS: reference, five models with reasoning, two without) and
llm_sort_loss_table.tex (Brier loss: reference and the two runs without reasoning), and prints, for each run, the
largest gap to the reference's ESS and loss, the unreliable-note shares, missing replies, reasoning tokens, and how
many replies give the reference's probabilities."""
import numpy as np

import filing as F
import report as R

OUT = R.H.parent.parent / "docs/paper/tables"
RUNS = [("GPT-6 Sol", "high", "replies-sol-high-notools"), ("GPT-6.1 Terra", "high", "replies-terra-high-notools"),
        ("Opus 4.6", "high", "replies-opus46-high"), ("Gemma 4 31B", "reasoning", "gemma31-reason.jsonl"),
        ("Haiku 5.5", "high", "replies-haiku-high"),
        ("GPT-6 Sol", "none", "replies-sol-none-notools"), ("GPT-6.1 Terra", "none", "replies-terra-none-notools")]
LABEL = {"broad": "Broad", "specific": "Specific", "unreliable": "Unreliable"}


def cell(e, n):
    return f"{e:.1f}".replace("-", "$-$") if np.isfinite(e) else (f"$>{F.NMAX - n}$" if e > 0 else r"$\leq0$")


def exact(d):
    """How many of a run's replies give all four of the reference's probabilities to within 0.01."""
    n = 0
    for k, r in enumerate(R.rows):
        txt, _ = R.reply(d, k)
        p = F.read(txt) if txt else np.full(F.QUERIES, np.nan)
        n += bool(np.all(np.abs(p - F.oracle(R.tasks[r["task"]], r["kind"], r["n"])) <= 0.01))
    return n


def main():
    po, _ = R.per_task_oracle()
    oloss = {c: np.nanmean(v) for c, v in po.items()}
    oess = {c: v[0] for c, v in R.ess_both(oloss).items()}
    got = []
    for name, mode, d in RUNS:
        per_task, missing, think, rule = R.run(d)
        loss = {c: np.nanmean(v) for c, v in per_task.items()}
        ess = {c: v[0] for c, v in R.ess_both(loss).items()}
        ci = np.percentile([b[("specific", 2)][0] for b in R.boot(per_task, R.ess_both)], [2.5, 97.5])
        got.append((name, mode, loss, ess))
        gaps = {c: abs(ess[c] - oess[c]) for c in R.NOTES if np.isfinite(ess[c])}
        worst = max(gaps, key=gaps.get)
        t = think[np.isfinite(think)]
        print(f"{name} ({mode}): largest ESS gap {gaps[worst]:.2f} at {worst}; with messages {max(v for c, v in gaps.items() if c[1]):.2f}; "
              f"not finite {[c for c in R.NOTES if not np.isfinite(ess[c])]}; specific n=2 interval [{ci[0]:.1f}, {ci[1]:.1f}]; "
              + "; ".join(f"n={n}: {sum(v)} of {len(v)} ({np.mean(v):.0%})" for n, v in sorted(rule.items()))
              + f"; missing {missing}; reasoned {np.mean(t > 0):.0%}, median {np.median(t):.0f} tokens; "
              f"largest loss gap {max(abs(loss[c] - oloss[c]) for c in F.CELLS):.3f}; "
              f"replies with the reference's probabilities to 0.01: {exact(d)} of {len(R.rows)}")
    ci = np.percentile([b[("specific", 2)][0] for b in R.boot(po, R.ess_both)], [2.5, 97.5])
    print(f"reference: specific n=2 interval [{ci[0]:.1f}, {ci[1]:.1f}]")

    head = " & ".join(rf"\shortstack{{{n}\\{'no reasoning' if m == 'none' else 'reasoning'}}}" for n, m, _, _ in got)
    lines = [r"\begin{tabular}{ll" + "r" * (len(got) + 1) + "}", r"\toprule", rf"Note & $n$ & Reference & {head} \\", r"\midrule"]
    for kind in LABEL:
        for n in (0, 2, 4):
            c = (kind, n)
            lines.append((LABEL[kind] if n == 0 else "") + f" & {n} & {oess[c]:.1f} & " + " & ".join(cell(e[c], n) for *_, e in got) + r" \\")
        lines.append(r"\addlinespace")
    lines[-1] = r"\bottomrule"
    (OUT / "llm_sort_table.tex").write_text("\n".join(lines + [r"\end{tabular}"]) + "\n")

    none = [g for g in got if g[1] == "none"]
    lines = [r"\begin{tabular}{llrrr}", r"\toprule", r"Note & $n$ & Reference & " + " & ".join(n for n, *_ in none) + r" \\", r"\midrule"]
    for kind, ns in [("none", (0, 2, 4, 8, 16, 32))] + [(k, (0, 2, 4)) for k in LABEL]:
        for n in ns:
            c = (kind, n)
            lines.append(({"none": "No note"} | LABEL)[kind] * (n == 0) + f" & {n} & {oloss[c]:.3f} & " + " & ".join(f"{l[c]:.3f}" for _, _, l, _ in none) + r" \\")
        lines.append(r"\addlinespace")
    lines[-1] = r"\bottomrule"
    (OUT / "llm_sort_loss_table.tex").write_text("\n".join(lines + [r"\end{tabular}"]) + "\n")


if __name__ == "__main__":
    main()
