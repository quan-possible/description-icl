"""score.py: the screen's pilot. For every replies-MODEL/ folder here (and the paper's two runs without reasoning that
use the same prompts), on the 25 tasks of pilot_prompts.txt:

  no description, n = 1 to 16:  the run's error over the reference's, and how far its replies are from the
                                reference's prediction (root-mean-square). A run passes the screen when it learns from
                                demonstrations as the reference does.
  description, n = 1, 2, 4:     the same two numbers, and the fitted weight on the prior mean against the reference's
                                c / (c + n) (analyze.fit).

Also: the share of replies with reasoning tokens (should be 0) and without a number.

    cd results/llm-test && python3 screen/score.py
"""
import glob, json, pathlib, re, sys
import numpy as np

H = pathlib.Path(__file__).resolve().parent; P = H.parent; sys.path[:0] = [str(P)]
import llm_test as T, analyze as A

T.S = 2000
t = {k: v[:200] for k, v in T.make_tasks(T.MAIN).items()}
prompts = json.load(open(P / "haiku/prompts.json"))
ks = [int(x) for x in open(H / "pilot_prompts.txt").read().split()]
cells = sorted({prompts[k]["cell"] for k in ks})
EXTRA = {"claude-opus-4-6 (paper)": P / "cloud/opus-none-main", "gpt-6-sol (paper)": P / "sol-check/replies-gpt-6-sol-none-notools"}


def read(d, k):
    """(prediction, reasoning tokens) of prompt k in folder d, or None if it has no reply."""
    j, x = d / f"{k}.json", d / f"{k}.txt"
    if j.exists() and j.stat().st_size:
        q = json.load(open(j))
        if "answer" in q:  # gemini_off.py
            return T.read_number(q["answer"]), q.get("thoughts") or 0
        return T.read_number(q["result"]), q["usage"]["output_tokens_details"]["thinking_tokens"]  # the Claude CLI
    if x.exists() and x.stat().st_size:  # Codex
        m = re.findall(r'"reasoning_output_tokens":(\d+)', (d / f"{k}.jsonl").read_text(errors="ignore"))
        return T.read_number(x.read_text()), int(m[-1]) if m else 0
    return None


def open_rows(path):
    """open_screen.py's file: its first line, and {k: (prediction, 1 if anything precedes the number, such as thinking)}."""
    rows = [json.loads(line) for line in open(path)]
    return rows[0], {r["k"]: (T.read_number(r["text"].split("<|")[0]), 0 if re.match(r"\s*-?\d", r["text"]) else 1) for r in rows[1:]}


summary = []
sources = [(pathlib.Path(p).name[8:], lambda k, d=pathlib.Path(p): read(d, k)) for p in sorted(glob.glob(str(H / "replies-*")))]
sources += [(n, lambda k, d=d: read(d, k)) for n, d in EXTRA.items()]
for p in sorted(glob.glob(str(H / "open/*.jsonl"))):
    first, rows = open_rows(p)
    if rows:
        sources.append((f"{first['repo'].split('/')[-1]} ({first['precision']})", rows.get))
for name, get in sources:
    got = {k: r for k in ks if (r := get(k)) is not None}
    if len(got) < len(ks):
        print(f"\n{name}: {len(got)} of {len(ks)} replies"); continue
    pred = {k: (np.nan if v[0] is None else v[0]) for k, v in got.items()}
    print(f"\n{name}: reasoned in {np.mean([v[1] > 0 for v in got.values()]):.0%} of replies, no number in {np.mean([np.isnan(v) for v in pred.values()]):.0%}")
    base, desc = [], []  # for the summary table: (error ratio, distance) per baseline cell; (weight, distance) per description cell
    for c in cells:
        cond, n = T.REASON_CELLS[c]
        task = np.array([prompts[k]["task"] for k in ks if prompts[k]["cell"] == c])
        p = np.array([pred[k] for k in ks if prompts[k]["cell"] == c]); ok = np.isfinite(p)
        ref = T.ideal_mean(t, cond, n)[task]; w = t["w"][task]
        rms = lambda v: float(np.sqrt(np.mean(v[ok] ** 2)))
        line = f"  {'no description' if cond[1] is None else f'c = {(T.MAIN // cond[1]) ** 2:2d}        '} n = {n:2d}: error {rms(p - w):5.1f} (reference {rms(ref - w):5.1f}, ratio {rms(p - w) / rms(ref - w):.2f}), from the reference's prediction {rms(p - ref):5.1f}"
        if cond[1] is not None:
            m = T.stated(t, cond)[task].astype(float); c_ = (T.MAIN // cond[1]) ** 2
            wt = A.fit(p[ok], m[ok], t['y'][task, :n].mean(1)[ok])[0]
            line += f", weight on the prior mean {wt:.2f} (reference {c_ / (c_ + n):.2f})"
            desc.append((c_, n, wt, rms(p - ref)))
        else:
            base.append((rms(p - w) / rms(ref - w), rms(p - ref)))
        print(line)
    summary.append(f"| {name} | {max(b[0] for b in base):.2f} | {max(b[1] for b in base):.1f} | "
                   + " | ".join(f"{wt:.2f} ({d:.1f})" for c_, n, wt, d in sorted(desc, key=lambda r: (-r[0], r[1]))) + " |")
print("\n| Model, reasoning off | worst error ratio, no description | worst distance from the reference, no description | "
      "c = 36, n = 1: weight (distance) | n = 2 | n = 4 | c = 4, n = 2 |\n| --- | --- | --- | --- | --- | --- | --- |")
print("| Reference | 1.00 | 0.0 | 0.97 (0.0) | 0.95 (0.0) | 0.90 (0.0) | 0.67 (0.0) |")
print("\n".join(summary))
