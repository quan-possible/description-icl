"""ess_n_sq.csv, the data behind panel (b) of ess_sq.pdf (Figure 2): the Bayes-optimal ESS against the number of
demonstrations n, for three c = 100 descriptions at d = 5, a0 = 10: reliable (p = 1), unreliable (p = 0.9), and a
reliable description of k = 3 of the 5 directions. Also ess_matched_sq.csv: the reliable description whose zero-shot
error equals the unreliable one's (Section 4's example, c about 0.52), before any demonstrations and after 100;
and ess_large_n_sq.csv: the unreliable description's ESS at n = 100, 400 and 1,000 (Appendix A).

The first two reuse ess_curve_sq.regrets on the same seeds, so their n = 0, 1, 10, 100 values equal the rows of
ess_curve_sq.csv (checked below). The partial description's rows are read from partial_sq.csv.

    python3 docs/paper/figs/ess_n_sq.py
"""

import csv
import pathlib

import numpy as np
from scipy.optimize import brentq

import ess_curve_sq as E

here = pathlib.Path(__file__).parent
R, K_PARTIAL = 0.001, 3  # c = 1 / (R a0) = 100
NS = (0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 30, 50, 100)


def large_n(ns=(100, 400, 1000), p=0.9, draws=500_000, batches=8):
    """ess_large_n_sq.csv: the unreliable description's ESS far beyond the figure's range (Appendix A, on its way to
    the limit of Proposition 2(iii)). Simulating prompts as above is too noisy there: at n = 1,000, a tenth of a
    demonstration is 4e-7 in error. By Part I of the proposition's proof, the error with the description is
    p R^c(n) + (1 - p) R^c0(n) + V_n, where R^k(n) = E tr (k I + W_n)^-1; V_n is worth about 1e-4 demonstrations
    here and is left out. R^c - R^c0 is averaged over Wishart draws shared by the two, and the baseline curve R^c0
    uses the exact moments E tr W^-1 = d / (m - d - 1) and E tr W^-2 = d (m - 1) / ((m - d)(m - d - 1)(m - d - 3))."""
    d, c0, c = E.D, 1 / E.A0, 1 / (R * E.A0)
    base = lambda m: d / (m - d - 1) - c0 * d * (m - 1) / ((m - d) * (m - d - 1) * (m - d - 3))
    rng = np.random.default_rng(0)
    large = []
    for n in ns:
        per = []
        for _ in range(batches):
            L = np.zeros((draws, d, d))  # Bartlett: W = L L^T
            for i in range(d):
                L[:, i, i] = np.sqrt(rng.chisquare(n - i, draws))
                L[:, i, :i] = rng.standard_normal((draws, i))
            ev = np.linalg.eigvalsh(L @ L.transpose(0, 2, 1))
            target = base(n) + p * ((1 / (ev + c)).sum(1) - (1 / (ev + c0)).sum(1)).mean()
            per.append(brentq(lambda t: base(n + t) - target, 1, 10 * c))
        large.append(dict(n=n, ess=round(float(np.mean(per)), 2), se=round(float(np.std(per, ddof=1) / np.sqrt(batches)), 3)))
    with (here / "ess_large_n_sq.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(large[0]))
        out.writeheader()
        out.writerows(large)
    for x in large:
        print("unreliable description, far beyond the figure:", x)


if __name__ == "__main__":
    runs = [E.regrets(R, seed) for seed in range(E.B)]
    R_demo = np.mean([x[0] for x in runs], 0)
    rows = []
    for p, kind in ((1.0, "reliable"), (0.9, "unreliable")):
        R_desc = np.mean([x[1][p] for x in runs], 0)
        for n in NS:
            per = [E.ess(x[0], x[1][p][n], n) for x in runs]
            rows.append(dict(kind=kind, n=n, ess=round(E.ess(R_demo, R_desc[n], n), 3), se=round(float(np.std(per, ddof=1) / np.sqrt(E.B)), 3)))
    old = {(float(x["p"]), int(float(x["n"]))): float(x["worth"]) for x in csv.DictReader((here / "ess_curve_sq.csv").open()) if float(x["r"]) == R}
    for x in rows:  # the same seeds must reproduce the values the paper already quotes
        p = 1.0 if x["kind"] == "reliable" else 0.9
        assert (p, x["n"]) not in old or abs(old[p, x["n"]] - x["ess"]) < 1e-6, (x, old[p, x["n"]])
    for x in csv.DictReader((here / "partial_sq.csv").open()):
        if int(x["k"]) == K_PARTIAL and float(x["r"]) == R and int(x["n"]) in NS:
            rows.append(dict(kind="partial", n=int(x["n"]), ess=float(x["ess"]), se=float(x["se"])))
    with (here / "ess_n_sq.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    for x in rows:
        print(x)
    # Section 4's example: the reliable description with the same zero-shot error as the unreliable one (p = 0.9),
    # its precision c, and its ESS before any demonstrations and after 100. Written to ess_matched_sq.csv.
    r_match = E.r0(R, 0.9) / (E.A0 * E.D)
    runs_m = [E.regrets(r_match, seed) for seed in range(E.B)]
    R_demo_m, R_desc_m = np.mean([x[0] for x in runs_m], 0), np.mean([x[1][1.0] for x in runs_m], 0)
    matched = [dict(c=round(1 / (r_match * E.A0), 3), n=n, ess=round(E.ess(R_demo_m, R_desc_m[n], n), 3),
                    se=round(float(np.std([E.ess(x[0], x[1][1.0][n], n) for x in runs_m], ddof=1) / np.sqrt(E.B)), 3)) for n in (0, 100)]
    with (here / "ess_matched_sq.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(matched[0]))
        out.writeheader()
        out.writerows(matched)
    for x in matched:
        print("matched reliable description:", x)
    large_n()
