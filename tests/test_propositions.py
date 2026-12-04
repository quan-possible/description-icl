"""A numerical check of the library's log-loss ESS against a closed form.

Under log loss, at high SNR the one-step ESS of a reliable description solves
psi((d-n)/2) - psi(d/2) = log r, and equals (d-1)(1-r) + O(1/(rd)). The paper scores
squared error; its propositions are checked in results/theory-check/.
"""

import math

from scipy.optimize import brentq
from scipy.special import digamma

from description_icl import gaussian as g


def ess_digamma(d, r):
    """The n solving psi((d-n)/2) - psi(d/2) = log r."""
    return brentq(lambda n: digamma((d - n) / 2) - digamma(d / 2) - math.log(r), 0, d - 1e-9)


def test_precision_high_snr():
    """The exact ESS at a0 = 1e4 matches the digamma solution and the
    (d-1)(1-r) rule within its O(1/(rd)) error term."""
    a0 = 1e4
    for d, r in [(16, 0.5), (16, 0.2), (64, 0.5), (64, 0.2)]:
        K = d + 1
        X = g.gaussian_designs(d, K, 4000, seed=0)
        G0, _ = g.G_path(g.info_increments(X, a0)[0])
        Gd, _ = g.G_path(g.info_increments(X[:, :1], r * a0)[0])
        exact = g.ess_logloss(G0, Gd, 1)[1]
        assert abs(exact - ess_digamma(d, r)) < 0.15, (d, r, exact)
        assert abs(exact - (d - 1) * (1 - r)) < 0.15 + 2 / (r * d), (d, r, exact)
