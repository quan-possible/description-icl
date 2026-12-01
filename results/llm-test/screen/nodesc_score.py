"""nodesc_score.py: the screen's second condition on all 200 tasks, for a model the 25-task pilot leaves undecided.

Run from results/llm-test: python3 screen/nodesc_score.py. For each model with replies to the five no-description
cells (1, 2, 4, 8, 16 demonstrations; 1,000 prompts), prints its error divided by the Bayesian reference's, with a
95% range from a paired bootstrap over tasks. Sources: nodesc/*.jsonl (open_screen.py with PROMPTS=nodesc.json),
the open-weight runs of ../extension/open/*-plain.jsonl, and the paper's two runs without
reasoning.
"""
import glob, json, pathlib, sys
import numpy as np

H = pathlib.Path(__file__).resolve().parent; P = H.parent; sys.path[:0] = [str(P)]
import llm_test as T

T.S = 2000
t = {k: v[:200] for k, v in T.make_tasks(T.MAIN).items()}
prompts = json.load(open(P / "haiku/prompts.json"))
CELLS = (0, 1, 2, 3, 4)
ks = {c: [k for k, q in enumerate(prompts) if q["cell"] == c] for c in CELLS}
num = lambda s: (lambda v: np.nan if v is None else v)(T.read_number(s))

sources = {}
for p in sorted(glob.glob(str(H / "nodesc/*.jsonl"))):
    rows = [json.loads(line) for line in open(p)]
    sources[f"{rows[0]['repo'].split('/')[-1]} ({rows[0]['precision']})"] = {r["k"]: num(r["text"].split("<|")[0]) for r in rows[1:]}
for name, f in (("Gemma 4 31B (as released)", "gemma-plain"), ("Qwen3.5 9B (as released)", "qwen-plain"), ("gpt-oss-20b (as released; mean of its first-token distribution)", "gptoss-plain")):
    rows = [json.loads(line) for line in open(P / f"extension/open/{f}.jsonl")]
    sources[name] = {int(r["id"][5:]): num(r["text"]) if "text" in r else r["mean"] for r in rows if r["id"].startswith("main:")}
sources["Claude Opus 4.6, no reasoning (paper)"] = {k: num(json.load(open(P / f"cloud/opus-none-main/{k}.json"))["result"]) for c in CELLS for k in ks[c]}
sources["GPT-6 Sol, no reasoning (paper)"] = {k: num((P / f"sol-check/replies-gpt-6-sol-none-notools/{k}.txt").read_text()) for c in CELLS for k in ks[c]}

rng = np.random.default_rng(0)
print("| Model, reasoning off, 200 tasks | " + " | ".join(f"n = {T.REASON_CELLS[c][1]}" for c in CELLS) + " |\n| --- |" + " --- |" * len(CELLS))
for name, got in sources.items():
    cols = []
    for c in CELLS:
        cond, n = T.REASON_CELLS[c]
        task = np.array([prompts[k]["task"] for k in ks[c]])
        p = np.array([got.get(k, np.nan) for k in ks[c]], float); ok = np.isfinite(p)
        e2, r2 = (p - t["w"][task])[ok] ** 2, (T.ideal_mean(t, cond, n)[task] - t["w"][task])[ok] ** 2
        idx = rng.integers(0, ok.sum(), (4000, ok.sum()))
        b = np.sqrt(e2[idx].mean(1) / r2[idx].mean(1))
        cols.append(f"{np.sqrt(e2.mean() / r2.mean()):.2f} [{np.quantile(b, .025):.2f}, {np.quantile(b, .975):.2f}]" + ("" if ok.all() else f" ({ok.sum()} replies)"))
    print(f"| {name} | " + " | ".join(cols) + " |")
