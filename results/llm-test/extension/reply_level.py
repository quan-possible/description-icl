"""reply_level.py: the reply-by-reply analyses of stated reliability, for every run that score.py scores.

For the c = 36 description at a stated reliability p (0.9 or 0.5), at n = 1, 2, 4 on the first 200 tasks, in two
wordings: "open" (the warning says the mean is otherwise unknown; every description relevant; the main experiment's
cells) and "stated" (the warning states the alternative; the relevant arm of the mixed design, ../stated-fallback).
Per run and wording: the fitted weight on the prior mean; the share of replies within 2 of the reference's and of
fixed-weight averaging's prediction; among tasks where the two predictions differ by at least 5, the share of replies
closer to the reference's; and the slope of each reply's normalized weight on the reference's posterior relevance
probability (tasks with |m - ybar| >= 30; interval over resampled tasks). Also: the mixed design's median ESS at each
p with the share of replies within 2 of the reference per arm (as ../stated-matched/score.py), and which rule each
reply to a reliable description follows at n = 4 (as ../sol-check/rules.py). Methods are those scripts'; the first
runs are scored too, to check this file against the paper's numbers. Writes reply_level.csv.

    cd results/llm-test/extension && python3 reply_level.py
"""
import csv, pathlib, sys
import numpy as np
H = pathlib.Path(__file__).resolve().parent; P = H.parent
import score as X
sys.path.append(str(P / "stated-matched"))
import exact as E
T, A, R, C = X.T, X.A, X.R, X.C

t, w, K, NS = X.t, X.w, 200, (1, 2, 4)
FIRST = [("GPT-6 Sol, low (first run, code tool offered)", "codex", "sol-check/replies-gpt-6-sol-low-bare", "stated-fallback/replies-sol-low-bare", "stated-matched/replies-sol-low-bare", ""),
         ("Haiku 5.5, medium (first run)", "dir", "haiku/replies-medium", "stated-fallback/replies-haiku-medium", "stated-matched/replies-haiku-medium", "")]
none = T.REASON_CONDS[0]
G = [0] + sorted(n for c, n in T.REASON_CELLS if c is none)  # the main experiment's baseline counts, as stated-matched/score.py


def gather(kind, main, fb, mt, ext):
    """Predictions: the main experiment's cells, and the relevant and irrelevant arms {(p, n): 200 values}."""
    nan = np.full(K, np.nan)
    if kind.startswith("open"):
        _, model, mode = kind.split(":"); rs = C.load(P / ext)
        frel, _ = X.read_open(rs, model, mode, "fallback", X.old_rows); firr, _ = X.read_open(rs, model, mode, "matched", X.old_rows)
        m, _ = X.read_open(rs, model, mode, "main", X.main_rows)
        pred = np.array([m.get(k, nan) for k in range(len(T.REASON_CELLS))]) if m else R.load(*C.REASON[model])[0]
    else:
        pred, _ = R.load(kind, P / main)
        frel, _ = X.read(kind, P / fb, X.old_rows); firr, _ = X.read(kind, P / mt, X.old_rows)
    return pred, frel, firr


def fitted(pred, m, yb):
    ok = np.isfinite(pred)
    return np.linalg.lstsq(np.column_stack([m[ok], yb[ok], np.ones(ok.sum())]), pred[ok], rcond=None)[0][0]


def wording(got, p, rng):
    """Statistics of one wording at stated reliability p; got = {n: 200 predictions}."""
    cond = (T.MAIN, 10, True, p)
    m = T.stated(t, cond).astype(float)
    out = {"weights": [], "answered": float(np.mean([np.isfinite(got[n]).mean() for n in NS]))}
    d_ref, d_fix, closer, Q, PI, TK = [], [], [], [], [], []
    for n in NS:
        yb = t["y"][:, :n].mean(1); ref = T.ideal_mean(t, cond, n, p); k = 36 / (36 + n)
        fix = p * T.ideal_mean(t, (T.MAIN, 10, True, None), n) + (1 - p) * T.ideal_mean(t, none, n)
        ok = np.isfinite(got[n])
        out["weights"].append(fitted(got[n], m, yb))
        d_ref += list(np.abs(got[n] - ref)[ok]); d_fix += list(np.abs(got[n] - fix)[ok])
        sep = ok & (np.abs(ref - fix) >= 5)
        closer += list(np.abs(got[n] - ref)[sep] < np.abs(got[n] - fix)[sep])
        use = ok & (np.abs(m - yb) >= 30)
        Q += list((got[n][use] - yb[use]) / (m[use] - yb[use]) / k); PI += list((ref[use] - yb[use]) / (m[use] - yb[use]) / k); TK += list(np.nonzero(use)[0])
    Q, PI, TK = map(np.array, (Q, PI, TK))
    out["within2_ref"], out["within2_fixed"] = float(np.mean(np.array(d_ref) <= 2)), float(np.mean(np.array(d_fix) <= 2))
    out["closer"], out["n_sep"] = (float(np.mean(closer)) if closer else np.nan), len(closer)
    out["slope"] = float(np.polyfit(PI, Q, 1)[0]); tasks = np.unique(TK); rows = {k: np.nonzero(TK == k)[0] for k in tasks}
    bs = [np.polyfit(PI[j], Q[j], 1)[0] for j in (np.concatenate([rows[k] for k in rng.choice(tasks, len(tasks))]) for _ in range(1000))]
    out["slope_lo"], out["slope_hi"], out["n_slope"] = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(Q)
    return out


def worth(curve_sq, sq, idx):
    curve = np.array([np.nanmean(curve_sq[n][idx]) if n else np.nan for n in G])
    return [A.worth(curve, np.array([sq(n, idx) if j == n else np.nan for j in G]), n, G)[0] for n in NS]


def mixed(pred, frel, firr, p, rng):
    """Median ESS of the mixed design at p (own baseline curve from the main run) and shares within 2 of the reference."""
    base = {n: (pred[X.main_cell[none, n]] - w) ** 2 if n else np.full(K, np.nan) for n in G}
    sq = lambda n, idx: p * np.nanmean(((frel[p, n] - w) ** 2)[idx]) + (1 - p) * np.nanmean(((firr[p, n] - w) ** 2)[idx])
    e = worth(base, sq, np.arange(K)); b = [np.median(worth(base, sq, rng.integers(0, K, K))) for _ in range(1000)]
    rel = lambda n, idx: np.nanmean(((frel[p, n] - w) ** 2)[idx])
    share = {}
    for lab, a, col in (("rel", frel, "valid10"), ("irr", firr, "invalid10")):
        d = np.concatenate([np.abs(a[p, n] - E.preds(t_e, t_e[col], p, n, "reference")) for n in NS])
        share[lab] = float(np.mean(d[np.isfinite(d)] <= 2))
    return dict(ess=float(np.median(e)), per=e, lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)),
                rel=share["rel"], irr=share["irr"], ess_rel=float(np.median(worth(base, rel, np.arange(K)))))


def rules(pred, tol_sd):
    """Shares of eligible replies at n = 4 by the rule their implied weight follows (../sol-check/rules.py)."""
    n = 4; cond = (T.MAIN, tol_sd, True, None); c = (T.MAIN / tol_sd) ** 2
    m, yb, got = T.stated(t, cond).astype(float), t["y"][:, :n].mean(1), pred[X.main_cell[cond, n]]
    use = np.isfinite(got) & (np.abs(m - yb) >= 30)
    wt = (got[use] - yb[use]) / (m[use] - yb[use])
    cand = {"reference": c / (c + n), "swapped": n / (c + n), "description only": 1.0, "demonstrations only": 0.0, "one more demonstration": 1 / (n + 1)}
    lab = []
    for v in wt:
        best = min(cand, key=lambda k: (abs(cand[k] - v), list(cand).index(k)))
        lab.append(best if abs(cand[best] - v) <= 0.05 else "none")
    return {k: lab.count(k) / len(lab) for k in list(cand) + ["none"]}, len(lab)


t_e = {k: v[:K] for k, v in E.full.items()}
if __name__ == "__main__":
    out = []
    for name, kind, main, fb, mt, ext in FIRST + X.RUNS:
        if not (P / main).exists() and not kind.startswith("open"):
            print(f"\n{name}: no replies"); continue
        pred, frel, firr = gather(kind, main, fb, mt, ext)
        print(f"\n{name}")
        row = dict(run=name)
        for sd, lab in ((10, "c=36"), (60, "c=1")):
            sh, k = rules(pred, sd)
            print(f"  rules at n=4, {lab}: {k} replies; " + ", ".join(f"{a} {b:.0%}" for a, b in sh.items() if b > 0))
            row[f"rule_ref_{lab}"], row[f"rule_none_{lab}"] = sh["reference"], sh["none"]
        for p in (0.5, 0.9):
            cond = (T.MAIN, 10, True, p)
            for lab, got in (("open", {n: pred[X.main_cell[cond, n]] for n in NS}), ("stated", {n: frel.get((p, n), np.full(K, np.nan)) for n in NS})):
                if min(np.isfinite(got[n]).sum() for n in NS) < 150:
                    print(f"  p={p} {lab:6s}: replies missing"); continue
                s = wording(got, p, np.random.default_rng(0))
                print(f"  p={p} {lab:6s}: weights {s['weights'][0]:.2f} {s['weights'][1]:.2f} {s['weights'][2]:.2f}; within 2 of reference {s['within2_ref']:4.0%}, of fixed weights {s['within2_fixed']:4.0%}; "
                      f"closer to reference {s['closer']:4.0%} of {s['n_sep']}; slope {s['slope']:.2f} [{s['slope_lo']:.2f}, {s['slope_hi']:.2f}] on {s['n_slope']} replies; answered {s['answered']:.3f}")
                for k, v in s.items():
                    if k == "weights":
                        for n, x in zip(NS, v): row[f"w_{lab}_{p}_{n}"] = x
                    else:
                        row[f"{k}_{lab}_{p}"] = v
            if all((p, n) in frel and (p, n) in firr and np.isfinite(firr[p, n]).sum() >= 150 for n in NS):
                mx = mixed(pred, frel, firr, p, np.random.default_rng(1))
                print(f"  p={p} mixed : median ESS {mx['ess']:.1f} [{mx['lo']:.1f}, {mx['hi']:.1f}] per n {np.round(mx['per'], 1)}; within 2 of reference: relevant {mx['rel']:.0%}, irrelevant {mx['irr']:.0%}; relevant arm alone {mx['ess_rel']:.1f}")
                row.update({f"mix_ess_{p}": mx["ess"], f"mix_lo_{p}": mx["lo"], f"mix_hi_{p}": mx["hi"], f"mix_rel_{p}": mx["rel"], f"mix_irr_{p}": mx["irr"], f"rel_ess_{p}": mx["ess_rel"]})
        out.append(row)
    keys = sorted({k for r in out for k in r}, key=lambda k: (k != "run", k))
    with open(H / "reply_level.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader()
        wr.writerows({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()} for r in out)
