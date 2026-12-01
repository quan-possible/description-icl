import pathlib, sys
H = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(H.parent), str(H)]
import os; os.chdir(H.parent)
import numpy as np
from cases import *
def classify(pred, m, y, n):
    """One label per reply: what the written number is."""
    out = np.full(len(pred), "other", dtype=object)
    ok = ~np.isnan(pred)
    ybar = y[:, :n].mean(1) if n else np.full(len(pred), np.nan)
    lo, hi = np.minimum(m, ybar), np.maximum(m, ybar)
    if n:
        out[ok & (pred > lo + 2) & (pred < hi - 2)] = "between"
        out[ok & (np.abs(pred - ybar) <= 2)] = "data mean"
        if n > 1:
            out[ok & (np.abs(pred[:, None] - y[:, :n]) < 0.5).any(1) & (np.abs(pred - ybar) > 2)] = "one shown number"
    out[ok & (np.abs(pred - m) < 0.5)] = "stated mean"   # exact copies win ties
    out[~ok] = "no number"
    return out
if __name__ == "__main__":
    cats = ["stated mean", "data mean", "one shown number", "between", "other", "no number"]
    for model in sys.argv[1:]:
        d = load(model)
        for tol in (60, 30, 10):
            cond = (60, tol, True, None); m = t[f"valid{tol}"].astype(float)
            print(f"\n{model}, stated sd {tol} (c = {(60//tol)**2}): share of 2,000 replies")
            print("   n  " + "".join(f"{c:>18}" for c in cats) + "   ref weight on stated")
            for n in T.NS[:6]:
                lab = classify(d[ci[cond], :, T.NS.index(n)].astype(float), m, t["y"].astype(float), n)
                c = (60 / tol) ** 2
                print(f"  {n:2d}  " + "".join(f"{(lab == k).mean():18.2f}" for k in cats) + f"   {c / (c + n):.2f}")
