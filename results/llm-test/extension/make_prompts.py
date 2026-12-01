"""make_prompts.py: the cells the main experiment lacks, for the first 200 tasks (docs/proposal, 19 Nov 2026).

- every reliable description (c = 1, 4, 36) with no demonstrations;
- the unreliable description (a stated 10% chance of being wrong, with the irrelevant case stated, as in
  ../stated-matched) at c = 36 with 0, 8 and 16 demonstrations, and at c = 4 with 0, 1, 2, 4, 8 and 16, each with the
  task's relevant description and with an irrelevant one (`valid` / `invalid` of the task table);
- no description with 24 and 56 demonstrations, which makes the baseline curve's counts 1, 2, 4, then every 8 to 64.

Writes prompts.json in the format of ../haiku/prompts.json: index = cell * 200 + task; CELLS below."""
import json, pathlib, sys
H = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(H.parent))
import llm_test as T

T.S = 2000
T.WRONG = ("There is a {q}% chance that this statement is wrong, in which case the mean was instead drawn uniformly at "
           "random from the whole numbers 100 to 999.")
P = 0.9
NONE = (T.MAIN, None, True, None)
CELLS = ([((T.MAIN, tol, True, None), 0) for tol in T.REGIMES[T.MAIN]]
         + [((T.MAIN, 10, valid, P), n) for valid in (True, False) for n in (0, 8, 16)]
         + [((T.MAIN, 30, valid, P), n) for valid in (True, False) for n in (0, 1, 2, 4, 8, 16)]
         + [(NONE, n) for n in (24, 56)])

if __name__ == "__main__":
    t = T.make_tasks(T.MAIN)
    rows = [dict(cell=k, task=i, sd=c[1], valid=c[2], p=c[3], n=n, prompt=T.prompt(t, c, i, n)) for k, (c, n) in enumerate(CELLS) for i in range(200)]
    json.dump(rows, open(H / "prompts.json", "w"), indent=0)
    # the c = 36 arms at a count the earlier design has must be the earlier design's prompts
    old = {(r["p"], r["n"], r["task"]): r["prompt"] for r in json.load(open(H.parent / "stated-fallback/prompts.json"))}
    assert all(T.prompt(t, (T.MAIN, 10, True, P), i, n) == old[P, n, i] for n in (1, 2, 4) for i in range(200)), "prompt builder differs from stated-fallback"
    main = {(r["cell"], r["task"]): r["prompt"] for r in json.load(open(H.parent / "haiku/prompts.json"))}
    k16 = next(k for k, (c, n) in enumerate(T.REASON_CELLS) if c == NONE and n == 16)
    assert all(T.prompt(t, NONE, i, 16) == main[k16, i] for i in range(200)), "prompt builder differs from the main experiment"
    print(len(rows), "prompts in", len(CELLS), "cells")
    for k in (2, 3, 12, 21):
        print(f"--- cell {k}: {CELLS[k]}"); print(rows[k * 200 + 7]["prompt"])
