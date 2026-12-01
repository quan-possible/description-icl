"""paraphrase_score.py [replies-dir [main-run-dir [out.csv]]]: a model on the wording ablation (default GPT-6 Sol;
for Haiku 5.5: ../haiku/replies-medium-paraphrase ../haiku/replies-medium paraphrase-scores-haiku.csv) (paraphrase-prompts.json), scored as
../analyze.py's paraphrase table does: the weight on the stated value (regression on the stated value, the shown mean
and a constant, analyze.fit) per wording, stated sd and n, against the Bayes-optimal weight (the same regression on
llm_test.ideal_mean), with a 95% bootstrap interval over tasks. Wording 0, the paper's, is read from the main run's
replies (default replies-gpt-6-sol-low, ../haiku/prompts.json cells 7-15). Replies are Codex (.txt + .jsonl log) or
Claude Code (.json) files. Prints a table and writes paraphrase-scores.csv."""
import csv
import json
import sys

import numpy as np

sys.path.insert(0, "..")
import analyze as A
import llm_test as T

T.S = 2000
t = T.make_tasks(T.MAIN)
d = sys.argv[1] if len(sys.argv) > 1 else "replies-gpt-6-sol-low-paraphrase"
base = sys.argv[2] if len(sys.argv) > 2 else "replies-gpt-6-sol-low"
out_csv = sys.argv[3] if len(sys.argv) > 3 else "paraphrase-scores.csv"
SDS, NS, K = T.REGIMES[T.MAIN], T.ABLATION_NS, 200
boots = np.random.default_rng(0).integers(0, K, (2000, K))


def read(stem):
    try:
        return T.read_number(open(stem + ".txt").read())
    except FileNotFoundError:
        try:
            return T.read_number(json.load(open(stem + ".json"))["result"])
        except FileNotFoundError:
            return None


def tokens(stem):
    """Reasoning tokens of a reply, from the Codex JSON log or the Claude Code JSON reply (nan if none)."""
    try:
        return next(json.loads(l)["usage"]["reasoning_output_tokens"] for l in open(stem + ".jsonl") if '"turn.completed"' in l)
    except (FileNotFoundError, StopIteration):
        try:
            return json.load(open(stem + ".json"))["usage"]["output_tokens_details"]["thinking_tokens"]
        except (FileNotFoundError, KeyError):
            return np.nan


rows = []
for k in range(4):
    for j, tol in enumerate(SDS):
        for i, n in enumerate(NS):
            cond = (T.MAIN, tol, True, None)
            src, cell = (base, 7 + 3 * j + i) if k == 0 else (d, 9 * (k - 1) + 3 * j + i)
            got = [read(f"{src}/{cell * K + q}") for q in range(K)]
            pred = np.array([np.nan if v is None else v for v in got], float)
            answered = np.array([v is not None for v in got])
            keep = ~np.isnan(pred)
            m, ybar = T.stated(t, cond)[:K].astype(float), t["y"][:K, :n].mean(1)
            ideal = T.ideal_mean(t, cond, n)[:K]
            fit = lambda ix: A.fit(pred[ix], m[ix], ybar[ix])[0]
            w = fit(keep) if keep.sum() > 10 else np.nan
            rt = np.array([tokens(f"{src}/{cell * K + q}") for q in range(K)])
            bs = [fit(b[keep[b]]) for b in boots] if keep.sum() > 10 else [np.nan]
            c = round((T.MAIN / tol) ** 2)
            rows.append(dict(wording=k, c=c, sd=tol, n=n, answered=int(answered.sum()), number=int(keep.sum()), weight=w,
                             lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), bayes=A.fit(ideal[keep], m[keep], ybar[keep])[0] if keep.sum() > 10 else np.nan,
                             cn=c / (c + n), rmse_vs_bayes=float(np.sqrt(np.mean((pred[keep] - ideal[keep]) ** 2))) if keep.any() else np.nan,
                             share_stated=float(np.mean(np.abs(pred[keep] - m[keep]) < 0.5)) if keep.any() else np.nan,
                             share_bayes=float(np.mean(np.abs(pred[keep] - ideal[keep]) < 1)) if keep.any() else np.nan,
                             reasoning_tokens=float(np.nanmean(rt)) if np.isfinite(rt).any() else np.nan,
                             share_no_reasoning=float(np.nanmean(rt == 0)) if np.isfinite(rt).any() else np.nan))

with open(out_csv, "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0]))
    wr.writeheader()
    wr.writerows({a: (f"{v:.4g}" if isinstance(v, float) else v) for a, v in r.items()} for r in rows)
names = ["paper's (normal, mean m, sd tau)", "about m, give or take tau", "Mean: m +- tau", "earlier estimate m, s.e. tau"]
for k in range(4):
    print(f"\n{names[k]}")
    for r in rows[9 * k : 9 * k + 9]:
        print(f"  c={r['c']:2d} n={r['n']}: weight {r['weight']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]  Bayes {r['bayes']:.2f}  "
              f"numbers {r['number']}/{r['answered']}  RMSE vs Bayes {r['rmse_vs_bayes']:.1f}  =stated {r['share_stated']:.2f}  =Bayes(+-1) {r['share_bayes']:.2f}  reasoning tokens {r['reasoning_tokens']:.0f} (none in {r['share_no_reasoning']:.2f})")
