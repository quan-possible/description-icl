"""wording_split.py RUN [RUN ...]: the wording test (paraphrase-prompts.json) scored per wording, for any reply format.

RUN is a folder of Claude Code replies (K.json), of Codex replies (K.txt with the log K.jsonl), or an api_run.py file
(lines with id "para:K"). For each wording: the share of replies with no reasoning tokens (range over cells), and over
all replies, those with reasoning and those without, the share that repeats the stated mean (within 0.5) and the
share within 2 of the reference's prediction; missing replies are counted. Prompts with no reply yet are skipped, so a
small batch can be scored. Run from results/llm-test/sol-check. On ../haiku/replies-medium-paraphrase it gives the
paper's 71%, 91%, 43%, 32% and 99% (reasoned replies)."""
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, "..")
import llm_test as T

T.S = 2000
TASKS = T.make_tasks(T.MAIN)
K = 200


def replies(run):
    """{prompt index: (text, reasoning tokens)} for every reply in RUN."""
    p, out = pathlib.Path(run), {}
    if p.is_file():
        for line in p.open():
            d = json.loads(line)  # a reply cut off at the token limit has no answer (it counts as missing)
            out[int(d["id"].split(":")[1])] = ("" if d.get("finish") == "length" else d["answer"], d.get("tokens") or 0)
        return out
    for f in p.glob("*.json"):
        d = json.load(open(f))
        out[int(f.stem)] = (d["result"], d["usage"]["output_tokens_details"]["thinking_tokens"])
    for f in p.glob("*.txt"):
        log, tok = f.with_suffix(".jsonl"), 0
        if log.exists():
            for line in log.open():
                if '"turn.completed"' in line:
                    tok = json.loads(line)["usage"].get("reasoning_output_tokens", 0)
        out[int(f.stem)] = (f.read_text(), tok)
    return out


def score(run):
    got = replies(run)
    print(f"== {run}: {len(got)} replies")
    for k in (1, 2, 3):
        skip, S, R, miss, seen = [], {0: [], 1: []}, {0: [], 1: []}, 0, 0
        for j, tol in enumerate(T.REGIMES[T.MAIN]):
            for i, n in enumerate(T.ABLATION_NS):
                cond = (T.MAIN, tol, True, None); cell = 9 * (k - 1) + 3 * j + i
                m = T.stated(TASKS, cond)[:K].astype(float); ideal = T.ideal_mean(TASKS, cond, n)[:K]
                sk = c = 0
                for q in range(K):
                    if cell * K + q not in got:
                        continue
                    text, th = got[cell * K + q]; v = T.read_number(text); c += 1
                    if v is None or v != v:  # no number, or a cut-off reply (read as nan)
                        miss += 1; continue
                    g = int(th > 0); S[g].append(abs(v - m[q]) < 0.5); R[g].append(abs(v - ideal[q]) <= 2)
                    sk += th == 0
                if c:
                    skip.append(sk / c); seen += c
        f = lambda a: f"{np.mean(a):.0%} of {len(a)}" if a else "-"
        print(f"wording {k}: {seen} prompts, missing {miss}; no reasoning {min(skip):.0%}-{max(skip):.0%} per cell; "
              f"all: mean repeated {f(S[0] + S[1])}, within 2 {f(R[0] + R[1])} | reasoned: repeated {f(S[1])}, "
              f"within 2 {f(R[1])} | not reasoned: repeated {f(S[0])}, within 2 {f(R[0])}")


if __name__ == "__main__":
    for run in sys.argv[1:]:
        score(run)
