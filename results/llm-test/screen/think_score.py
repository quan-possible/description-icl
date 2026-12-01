"""think_score.py: a small batch with reasoning on, for an open-weight model the screen is considering.

Run from results/llm-test: python3 screen/think_score.py. For each think/*.jsonl (open_screen.py with the template's
reasoning switch on and PROMPTS=pilot_desc.json: the pilot's four description cells, 25 tasks each), prints per cell
how many replies finished (a reply cut off at the token limit has no answer and is left out), how many finished
replies are within one point of the Bayesian reference's prediction, the error against the reference's, and the
fitted weight on the prior mean, beside the same model's weight without reasoning (open/NAME.jsonl, named by
OFF below).
"""
import glob, json, pathlib, sys
import numpy as np

H = pathlib.Path(__file__).resolve().parent; P = H.parent; sys.path[:0] = [str(P)]
import llm_test as T, analyze as A

OFF = {"qwen38-27-4bit-think": "qwen38-27-4bit", "qwen38-27-4bit-medium": "qwen38-27-4bit"}  # the run without reasoning at the same precision
T.S = 2000
t = {k: v[:200] for k, v in T.make_tasks(T.MAIN).items()}
prompts = json.load(open(P / "haiku/prompts.json"))


def answer(row, think):
    """The number after the reasoning, or nan when the reply never left it."""
    if think and "</think>" not in row["text"]:
        return np.nan
    v = T.read_number(row["text"].split("</think>")[-1].split("<|")[0])
    return np.nan if v is None else v


for path in sorted(glob.glob(str(H / "think/*.jsonl"))):
    name = pathlib.Path(path).stem
    rows = [json.loads(line) for line in open(path)]
    on = {r["k"]: (answer(r, True), r["tokens"]) for r in rows[1:]}
    off = {r["k"]: answer(r, False) for r in map(json.loads, list(open(H / f"open/{OFF[name]}.jsonl"))[1:])}
    print(f"{rows[0]['repo'].split('/')[-1]} ({rows[0]['precision']}), reasoning on: {len(on)} replies, "
          f"{sum(np.isnan(v[0]) for v in on.values())} never finished; median {int(np.median([v[1] for v in on.values()]))} tokens a reply")
    for c in sorted({prompts[k]["cell"] for k in on}):
        cond, n = T.REASON_CELLS[c]; c_ = (T.MAIN // cond[1]) ** 2
        ks = [k for k in on if prompts[k]["cell"] == c]; task = np.array([prompts[k]["task"] for k in ks])
        ref, w, m, ybar = T.ideal_mean(t, cond, n)[task], t["w"][task], T.stated(t, cond)[task].astype(float), t["y"][task, :n].mean(1)
        p = np.array([on[k][0] for k in ks]); ok = np.isfinite(p); q = np.array([off[k] for k in ks])
        rms = lambda v: float(np.sqrt(np.mean(v ** 2)))
        print(f"  c = {c_:2d}, n = {n}: {ok.sum()} of {len(ks)} finished; within 1 of the reference {int((abs(p - ref)[ok] <= 1).sum())}; "
              f"error {rms((p - w)[ok]):.1f} (reference on the same tasks {rms((ref - w)[ok]):.1f}); weight on the prior mean "
              f"{A.fit(p[ok], m[ok], ybar[ok])[0]:.2f} (reference {c_ / (c_ + n):.2f}; without reasoning, all {len(ks)} tasks, {A.fit(q, m, ybar)[0]:.2f})")
