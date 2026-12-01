"""analyze.py [replies-dir ...]: the specificity control (value drawn for sd 10; stated sd 60 in cells 25-27, 10 in cells
13-15; n = 1, 2, 4) as ../control.py scores it. Response to the stated sd: the paired change in prediction from stated
sd 60 to 10, regressed (with an intercept) across tasks and n on the Bayes-optimal change (1: follows the stated sd as
the Bayes-optimal predictor does; 0: ignores it), with a 95% bootstrap interval over tasks. Weight: regression of the
prediction on the stated value, the shown mean and a constant, per stated sd and n."""
import json, re, sys
import numpy as np

P, S, NS = json.load(open("../haiku/prompts.json")), 60.0, (1, 2, 4)
num = lambda s: float(re.search(r"-?\d+(?:\.\d+)?", s).group())


def cell(d, c):  # task -> (prediction, stated value, shown mean, Bayes-optimal prediction)
    out = {}
    for i in range(200):
        try:
            pred = num(open(f"{d}/{c * 200 + i}.txt").read())
        except (FileNotFoundError, AttributeError):
            continue
        p = P[c * 200 + i]["prompt"]
        m, tau = map(float, re.search(r"mean (\d+) and standard deviation (\d+)", p).groups())
        y = np.array(p.split("\n\n")[1].split(), float)
        out[i] = (pred, m, y.mean(), (m / tau**2 + y.sum() / S**2) / (1 / tau**2 + len(y) / S**2))
    return out


def report(d):
    lo = {n: cell(d, 25 + j) for j, n in enumerate(NS)}  # stated sd 60
    hi = {n: cell(d, 13 + j) for j, n in enumerate(NS)}  # stated sd 10, same value
    tasks = np.array(sorted(set.intersection(*(set(c) for c in [*lo.values(), *hi.values()]))))
    dm = np.array([[hi[n][i][0] - lo[n][i][0] for n in NS] for i in tasks])
    db = np.array([[hi[n][i][3] - lo[n][i][3] for n in NS] for i in tasks])
    slope = lambda ix: np.polyfit(db[ix].ravel(), dm[ix].ravel(), 1)[0]
    rng = np.random.default_rng(0)
    boot = [slope(rng.integers(0, len(tasks), len(tasks))) for _ in range(2000)]
    print(f"{d}: {len(tasks)} tasks answered in all six cells")
    print(f"  response to the stated sd {slope(slice(None)):.2f} [{np.percentile(boot, 2.5):.2f}, {np.percentile(boot, 97.5):.2f}]")
    for name, c in (("stated sd 60", lo), ("stated sd 10", hi)):
        cols = []
        for n in NS:
            a = np.array([c[n][i] for i in tasks])
            X = np.c_[a[:, 1], a[:, 2], np.ones(len(a))]
            w, wb = (np.linalg.lstsq(X, a[:, k], rcond=None)[0][0] for k in (0, 3))
            rmse = np.sqrt(np.mean((a[:, 0] - a[:, 3]) ** 2))
            cols.append(f"n={n}: {w:.2f} (Bayes {wb:.2f}, RMSE {rmse:.1f})")
        print(f"  {name} weight: " + "; ".join(cols))


for d in sys.argv[1:] or ["replies-gpt-6-sol-none-bare", "replies-gpt-6-sol-low-bare"]:
    report(d)
