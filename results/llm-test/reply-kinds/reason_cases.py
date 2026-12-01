import pathlib, sys
H = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(H.parent), str(H)]
import os; os.chdir(H.parent)
import numpy as np
import llm_test as T, reasoning as R
T.S = 2000
t = {k: v[:200] for k, v in T.make_tasks(T.MAIN).items()}
cell = {(c, n): k for k, (c, n) in enumerate(T.REASON_CELLS)}
none = T.REASON_CONDS[0]
y, w = t["y"].astype(float), t["w"]
cats = ["Bayes answer", "Bayes or stated", "stated mean", "data mean", "between", "outside", "no number"]
def classify(pred, cond, n):
    m = T.stated(t, cond).astype(float); ref = T.ideal_mean(t, cond, n, cond[3] or 1.0); ybar = y[:, :n].mean(1)
    out = np.full(200, "outside", dtype=object); ok = ~np.isnan(pred)
    lo, hi = np.minimum(m, ybar), np.maximum(m, ybar)
    out[ok & (pred >= lo) & (pred <= hi)] = "between"
    out[ok & (np.abs(pred - ybar) <= 1)] = "data mean"
    st, by = ok & (np.abs(pred - m) < 0.5), ok & (np.abs(pred - ref) <= 1)
    out[st] = "stated mean"; out[by] = "Bayes answer"; out[st & by] = "Bayes or stated"
    out[~ok] = "no number"
    return out
if __name__ == "__main__":
    for name, kind, path in R.RUNS:
        if not path.exists(): continue
        pred, _ = R.load(kind, path)
        print(f"\n{name}: share of 200 replies")
        print("  description       n  " + "".join(f"{c:>17}" for c in cats) + "   rmse / reference")
        for cond in T.REASON_CONDS[1:4]:
            for n in (1, 2, 4):
                p = pred[cell[cond, n]]; lab = classify(p, cond, n); ref = T.ideal_mean(t, cond, n)
                print(f"  sd {cond[1]:2d} (c={(60 // cond[1]) ** 2:2d})   {n}  " + "".join(f"{(lab == k).mean():17.2f}" for k in cats)
                      + f"   {np.sqrt(np.nanmean((p - w) ** 2)):5.1f} / {np.sqrt(np.mean((ref - w) ** 2)):5.1f}")
        print("  no description: within 1 of data mean at n = 1, 2, 4, 8, 16, 64: " + ", ".join(
            f"{np.nanmean(np.abs(pred[cell[none, n]] - y[:, :n].mean(1)) <= 1):.2f}" for n in (1, 2, 4, 8, 16, 64)))
