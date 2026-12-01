"""paired.py: each run against the reference on the same tasks (design audit of 1 Dec 2026).

score.py's intervals are per run. Models and the reference answer the same 200 tasks, so the interval that says
whether a model matches the reference is the paired one: the bootstrap (over tasks, the same resamples for both)
of the model's ESS minus the reference's, and of the ratio of their root-mean-square errors. Printed and written
to paired.csv for the reliable descriptions (c = 4, 36; n = 0, 1, 2, 4) and the unreliable one (10%; c = 36, 4;
n = 0 to 16), for the eight reported runs with reasoning and the seven without.

Also: Opus 4.6 without reasoning scored on its bare-number replies only. With thinking off it writes out its working
in part of its replies (no thinking tokens); those replies count as missing in the row "Opus 4.6, none (bare replies)".

    cd results/llm-test/extension && python3 paired.py"""
import csv
import numpy as np
import score as S
from score import T, G, PREL, NS_REL, NS_MIX

REPORTED = ["GPT-6 Sol, high", "GPT-6.1 Terra, high", "Opus 4.6, high", "Gemma 4 31B, reasoning", "Qwen3.8 27B, reasoning",
            "Qwen3.5 9B, reasoning", "gpt-oss-20b, medium", "Haiku 5.5, high", "GPT-6 Sol, none", "GPT-6.1 Terra, none",
            "Opus 4.6, none", "Gemma 4 31B, none", "Gemma 4 31B, none (Gemini API)", "Qwen3.8 27B, none", "Qwen3.5 9B, none",
            "gpt-oss-20b, none"]
boots = np.random.default_rng(0).integers(0, 200, (500, 200))
ref, _ = S.reference()


def err(sq, kind, tol, n, idx):
    if kind == "rel":
        return np.nanmean(sq["rel", tol, n][idx])
    return PREL * np.nanmean(sq["mix", tol, True, n][idx]) + (1 - PREL) * np.nanmean(sq["mix", tol, False, n][idx])


def compare(name, sq, out):
    print(f"\n{name}")
    for kind, tol, ns in [("rel", 30, NS_REL), ("rel", 10, NS_REL), ("mix", 10, NS_MIX), ("mix", 30, NS_MIX)]:
        label = f"{'reliable' if kind == 'rel' else 'unreliable (10%)'}, c = {(T.MAIN // tol) ** 2}"
        line = []
        for n in ns:
            e, r = S.ess(sq, kind, tol, n, slice(None))[0], S.ess(ref, kind, tol, n, slice(None))[0]
            d = np.array([S.ess(sq, kind, tol, n, i)[0] - S.ess(ref, kind, tol, n, i)[0] for i in boots])
            d = d[np.isfinite(d)]  # a resample where either curve has no crossing gives no difference
            q = np.array([np.sqrt(err(sq, kind, tol, n, i) / err(ref, kind, tol, n, i)) for i in boots])
            lo, hi = np.percentile(d, [2.5, 97.5]) if len(d) > 250 else (np.nan, np.nan)
            ratio = np.sqrt(err(sq, kind, tol, n, slice(None)) / err(ref, kind, tol, n, slice(None)))
            rlo, rhi = np.percentile(q, [2.5, 97.5])
            line.append(f"n={n}: {e - r:+.1f} [{lo:+.1f}, {hi:+.1f}] x{ratio:.2f} [{rlo:.2f}, {rhi:.2f}]")
            out.append(dict(run=name, description=label, n=n, ess_minus_ref=e - r, lo=lo, hi=hi, finite_resamples=len(d),
                            rmse_ratio=ratio, ratio_lo=rlo, ratio_hi=rhi))
        print(f"  {label:26s} " + "  ".join(line))


if __name__ == "__main__":
    out = []
    runs = {r[0]: r for r in S.RUNS}
    for name in REPORTED:
        _, kind, main, fb, mt, ext = runs[name]
        if not (S.P / main).exists():
            print(f"\n{name}: replies not there"); continue
        sq, _ = S.cells(kind, main, fb, mt, ext)
        if min(np.isfinite(v).sum() for v in sq.values()) < 195:
            print(f"\n{name}: incomplete"); continue
        compare(name, sq, out)
    # Opus 4.6 without reasoning, bare-number replies only
    read = T.read_number
    T.read_number = lambda text: read(text) if len(text.strip()) <= 10 else np.nan
    _, kind, main, fb, mt, ext = runs["Opus 4.6, none"]
    sq, _ = S.cells(kind, main, fb, mt, ext)
    T.read_number = read
    print("\nOpus 4.6, none (bare replies): replies left out per cell, largest:", 200 - min(int(np.isfinite(v).sum()) for v in sq.values()))
    for kind, tol, ns in [("rel", 10, NS_REL), ("mix", 10, NS_MIX)]:
        print(f"  {'reliable' if kind == 'rel' else 'unreliable (10%)'}, c = 36: ESS " + "  ".join(f"n={n}: {S.ess(sq, kind, tol, n, slice(None))[0]:.1f}" for n in ns))
    compare("Opus 4.6, none (bare replies)", sq, out)
    with open(S.H / "paired.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(out[0])); wr.writeheader()
        wr.writerows({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()} for r in out)
