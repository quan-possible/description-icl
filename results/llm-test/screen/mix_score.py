"""mix_score.py: a small batch with reasoning on the cells where models with reasoning split.

Run from results/llm-test: python3 screen/mix_score.py. For each mix/*.jsonl (open_screen.py with the template's
reasoning switch on and PROMPTS=ext_mix.json: the unreliable description, a stated 10% chance of being wrong, at
c = 36 with 8 and 16 demonstrations, relevant and irrelevant, the first 12 tasks of each cell; k indexes
../extension/prompts.json), prints per cell how many replies finished, how many are within one point of the
mixture posterior's prediction and how many are more than 20 from it, the error beside the reference's on the same
tasks, and for each reply not within one point which simpler rule it is nearest to.
"""
import glob, json, pathlib, sys
import numpy as np

H = pathlib.Path(__file__).resolve().parent; P = H.parent; sys.path[:0] = [str(P)]
import llm_test as T

T.S = 2000
t = {k: v[:200] for k, v in T.make_tasks(T.MAIN).items()}
prompts = json.load(open(P / "extension/prompts.json"))
rms = lambda v: float(np.sqrt(np.mean(v ** 2)))

for path in sorted(glob.glob(str(H / "mix/*.jsonl"))):
    rows = [json.loads(line) for line in open(path)]
    print(f"{rows[0]['repo'].split('/')[-1]} ({rows[0]['precision']}, {rows[0]['kwargs']}): {len(rows) - 1} replies, "
          f"median {int(np.median([r['tokens'] for r in rows[1:]]))} tokens, longest {max(r['tokens'] for r in rows[1:])}")
    for c in sorted({prompts[r["k"]]["cell"] for r in rows[1:]}):
        rs = [r for r in rows[1:] if prompts[r["k"]]["cell"] == c]
        q = prompts[rs[0]["k"]]; n, cond = q["n"], (T.MAIN, q["sd"], q["valid"], q["p"])
        task = np.array([prompts[r["k"]]["task"] for r in rs])
        # a reply that never left its reasoning has no answer
        p = np.array([T.read_number(r["text"].split("</think>")[-1].split("<|")[0]) if "</think>" in r["text"] else None for r in rs], float)
        ok = np.isfinite(p); w = t["w"][task]
        rules = {"the mixture posterior": T.ideal_mean(t, cond, n, q["p"])[task],
                 "the update that trusts the description": T.ideal_mean(t, cond[:3] + (None,), n)[task],
                 "the mean of the shown numbers": t["y"][task, :n].mean(1), "the stated mean": T.stated(t, cond)[task].astype(float)}
        ref = rules["the mixture posterior"]; far = ok & (abs(p - ref) > 1)
        print(f"  {'relevant' if q['valid'] else 'irrelevant'} description, n = {n:2d}: {ok.sum()} of {len(rs)} finished; within 1 of the mixture "
              f"posterior {int((abs(p - ref)[ok] <= 1).sum())}; more than 20 off {int((abs(p - ref)[ok] > 20).sum())}; error {rms((p - w)[ok]):.1f} "
              f"(reference on the same tasks {rms((ref - w)[ok]):.1f}); median {int(np.median([r['tokens'] for r in rs]))} tokens")
        for i in np.flatnonzero(far):
            near = min(rules, key=lambda k: abs(p[i] - rules[k][i]))
            print(f"    task {task[i]}: answered {p[i]:.1f}, mixture posterior {ref[i]:.1f}; nearest to {near} ({rules[near][i]:.1f})")
