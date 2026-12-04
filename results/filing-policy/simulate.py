"""simulate.py [N] [SEED]: the oracle on N simulated tasks (default 6,000, seed 0), for the checks the paper quotes.

Prints each note's ESS for the oracle read on the models' grid and on every n from 0 to 32 (the paper's table caption
and its "at most 0.6" for the grid), and how the oracle's posterior that the unreliable note is relevant compares
with how often it is relevant (the paper's calibration check, run on 3,000 tasks with seed 1)."""
import sys

import numpy as np

import filing as F

N, SEED = (int(a) for a in (sys.argv[1:] + ["6000", "0"][len(sys.argv) - 1:])[:2])
F.TASKS = N
T = F.make_tasks(seed=SEED)
brier = lambda t, k, n: np.mean((F.oracle(t, k, n) - F.truth(t)) ** 2)
none = [np.mean([brier(t, "none", n) for t in T]) for n in range(F.NMAX + 1)]
print(f"{N} tasks, seed {SEED}")
for c in [c for c in F.CELLS if c[0] != "none"]:
    loss = np.mean([brier(t, *c) for t in T])
    g, e = F.ess(F.GRID, [none[n] for n in F.GRID], loss, c[1]), F.ess(range(F.NMAX + 1), none, loss, c[1])
    print(f"  {c[0]:10s} n={c[1]}  ESS on the grid {g:5.2f}  on every n {e:5.2f}  difference {g - e:+.2f}")
pis, rel = [], []
for t in T:
    for n in (2, 4):
        xs = t["x"][:n]; ys = [F.label(t["policy"], x) for x in xs]
        fit = lambda ps: [p for p in ps if all(F.label(p, x) == y for x, y in zip(xs, ys))]
        d = F.described(t, "unreliable")
        l1, l0 = F.P_STATED * len(fit(d)) / len(d), (1 - F.P_STATED) * len(fit(list(F.POLICIES))) / len(F.POLICIES)
        pis.append(l1 / (l1 + l0)); rel.append(t["relevant"])
pis, rel = np.array(pis), np.array(rel)
m = pis > 0.7
print(f"  posterior above 0.7 in {m.sum()} cases: mean posterior {pis[m].mean():.3f}, note relevant in {rel[m].mean():.3f}")
