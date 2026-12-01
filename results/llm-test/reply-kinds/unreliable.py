"""Which rule each reply to the unreliable c = 36 description follows (stated 10%), and Haiku's thinking tokens by rule."""
import json, pathlib, sys
H = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(H.parent / "stated-matched"), str(H.parent)]
import numpy as np
import score as S
T, E, t = S.T, S.E, S.t
y, w = t["y"].astype(float), t["w"]
cats = ["Bayes answer", "as if reliable", "data mean", "fixed weights", "other", "no number"]
def lab(pred, m, p, n):
    ref, ign, fw, ybar = (E.preds(t, m, p, n, r) for r in ("reference", "ignores warning", "fixed weights")), None, None, y[:, :n].mean(1)
    ref, ign, fw = list(ref)
    out = np.full(200, "other", dtype=object); ok = ~np.isnan(pred)
    out[ok & (np.abs(pred - fw) <= 2)] = "fixed weights"; out[ok & (np.abs(pred - ybar) <= 2)] = "data mean"
    out[ok & (np.abs(pred - ign) <= 2)] = "as if reliable"; out[ok & (np.abs(pred - ref) <= 2)] = "Bayes answer"
    out[~ok] = "no number"
    return out, (np.abs(ref - ign) > 5) & (np.abs(ref - ybar) > 5), ref  # sep: tasks where the rules give different answers
if __name__ == "__main__":
    for name, kind, _, relf, irrf in S.MODELS:
        rel, irr = S.arm(kind, relf), S.arm(kind, irrf)
        print(f"\n{name}: share of replies on tasks where the Bayes answer is more than 5 from both simpler answers")
        print("  arm         n   (tasks)" + "".join(f"{c:>16}" for c in cats) + "   rmse / reference (all 200)")
        for armname, pr, m in (("relevant", rel, t["valid10"]), ("irrelevant", irr, t["invalid10"])):
            for n in (1, 2, 4):
                l, sep, ref = lab(pr[0.9, n], m, 0.9, n)
                print(f"  {armname:10s}  {n}   ({sep.sum():3d})  " + "".join(f"{(l[sep] == k).mean():16.2f}" for k in cats)
                      + f"   {np.sqrt(np.nanmean((pr[0.9, n] - w) ** 2)):5.1f} / {np.sqrt(np.mean((ref - w) ** 2)):5.1f}")
    # Haiku: thinking tokens by rule, irrelevant arm
    d = H.parent / "stated-matched/replies-haiku-medium"; irr = S.arm("dir", d)
    tok = {(r["p"], r["n"], r["task"]): json.load(open(d / f"{j}.json"))["usage"]["output_tokens_details"]["thinking_tokens"] for j, r in enumerate(S.rows) if (d / f"{j}.json").exists()}
    print("\nHaiku 5.5, medium, irrelevant arm, stated 10%: share of replies with zero thinking tokens, by rule")
    for n in (1, 2, 4):
        l, sep, _ = lab(irr[0.9, n], t["invalid10"], 0.9, n); z = np.array([tok.get((0.9, n, i), np.nan) == 0 for i in range(200)])
        print(f"  n={n}: " + "; ".join(f"{k} {z[sep & (l == k)].mean():.2f} of {(sep & (l == k)).sum()}" for k in cats[:5] if (sep & (l == k)).any()))
