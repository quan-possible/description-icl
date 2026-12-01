"""The rows that were rerun on 19 Nov 2026, beside the paper's rows, computed with the paper's own code and written
nowhere the paper reads: Haiku 5.5 at high effort (cloud) beside medium, and GPT-6 Sol with the tool-free setup
(-notools folders) beside the paper's setup.

Main experiment: reasoning.main() on the runs, with its output files sent to a temporary folder. Unreliable
description (stated 10% and 50%): the scoring of ../stated-matched/score.py, copied here because importing that file
reruns it and rewrites matched.csv."""
import json, os, pathlib, re, sys, tempfile
H = pathlib.Path(__file__).resolve().parent; P = H.parent; sys.path[:0] = [str(P), str(P / "stated-matched")]
import numpy as np
import llm_test as T, analyze as A, reasoning as R, exact as E

RUNS = [("Haiku 5.5, medium", "dir", P / "haiku/replies-medium"), ("Haiku 5.5, high", "dir", P / "cloud/haiku-main"),
        ("GPT-6 Sol, none", "codex", P / "sol-check/replies-gpt-6-sol-none-bare"), ("GPT-6 Sol, none, tool-free", "codex", P / "sol-check/replies-gpt-6-sol-none-notools"),
        ("GPT-6 Sol, low", "codex", P / "sol-check/replies-gpt-6-sol-low-bare"), ("GPT-6 Sol, low, tool-free", "codex", P / "sol-check/replies-gpt-6-sol-low-notools"),
        ("GPT-6 Sol, high, tool-free", "codex", P / "sol-check/replies-gpt-6-sol-high-notools"),  # 20 Nov
        ("Opus 4.6, none", "dir", P / "haiku/replies-opus46-none"), ("Opus 4.6, none, cloud", "dir", P / "cloud/opus-none-main")]
ARMS = {"Haiku 5.5, medium": (P / "stated-fallback/replies-haiku-medium", P / "stated-matched/replies-haiku-medium"),
        "Haiku 5.5, high": (P / "cloud/haiku-fallback", P / "cloud/haiku-matched"),
        "GPT-6 Sol, none": (P / "stated-fallback/replies-sol-none-bare", P / "stated-matched/replies-sol-none"),
        "GPT-6 Sol, none, tool-free": (P / "stated-fallback/replies-sol-none-notools", P / "stated-matched/replies-sol-none-notools"),
        "GPT-6 Sol, low": (P / "stated-fallback/replies-sol-low-bare", P / "stated-matched/replies-sol-low"),
        "GPT-6 Sol, low, tool-free": (P / "stated-fallback/replies-sol-low-notools", P / "stated-matched/replies-sol-low-notools"),
        "GPT-6 Sol, high, tool-free": (P / "stated-fallback/replies-sol-high-notools", P / "stated-matched/replies-sol-high-notools"),
        "Opus 4.6, none": (P / "stated-fallback/replies-opus46-none", P / "stated-matched/replies-opus46-none"),
        "Opus 4.6, none, cloud": (P / "cloud/opus-none-fallback", P / "cloud/opus-none-matched")}


def main_rows():
    tmp = pathlib.Path(tempfile.mkdtemp()); os.symlink(P / "haiku", tmp / "haiku")
    R.RUNS, R.here = RUNS, tmp  # reasoning.csv, reason_contrast.csv and reason_table.tex go to tmp
    return R.main()


def matched():
    t = {k: v[:200] for k, v in E.full.items()}; none = T.REASON_CONDS[0]
    G = [0] + sorted(n for c, n in T.REASON_CELLS if c is none); cellof = {(c, n): k for k, (c, n) in enumerate(T.REASON_CELLS)}
    rows = json.load(open(P / "stated-matched/prompts.json")); rng = np.random.default_rng(0)

    def arm(d, kind):
        out = {(p, n): np.full(200, np.nan) for p in (0.9, 0.5) for n in (1, 2, 4)}; tok = []
        for j, r in enumerate(rows):
            f = d / (f"{j}.txt" if kind == "codex" else f"{j}.json")
            if not (f.exists() and f.stat().st_size):
                continue
            if kind == "codex":
                out[r["p"], r["n"]][r["task"]] = T.read_number(f.read_text()); log = f.with_suffix(".jsonl")
                m = re.findall(r'"reasoning_output_tokens":(\d+)', log.read_text(errors="ignore")) if log.exists() else []
                tok.append(int(m[-1]) if m else 0)
            else:
                q = json.load(open(f)); out[r["p"], r["n"]][r["task"]] = T.read_number(q["result"]); tok.append(q["usage"]["output_tokens_details"]["thinking_tokens"])
        return out, np.array(tok)

    def summary(base, rel, irr, p, idx):
        curve = np.array([np.nanmean(base[n][idx]) if n else np.nan for n in G]); es = []
        for n in (1, 2, 4):
            r = p * np.nanmean(rel[n][idx]) + (1 - p) * np.nanmean(irr[n][idx])
            es.append(A.worth(curve, np.array([r if j == n else np.nan for j in G]), n, G)[0])
        return es

    for name, kind, orig in RUNS:
        reld, irrd = ARMS[name]
        if not (reld.exists() and irrd.exists() and orig.exists()):
            print(f"{name}: unreliable-description replies not there yet"); continue
        pred, _ = R.load(kind, orig); (a_rel, tr), (a_irr, ti) = arm(reld, kind), arm(irrd, kind)
        got = [int(np.isfinite(a[p, n]).sum()) for a in (a_rel, a_irr) for p in (0.9, 0.5) for n in (1, 2, 4)]
        if min(got) < 195 or np.isnan(pred[[cellof[none, n] for n in G[1:]]]).mean() > 0.01:
            print(f"{name}: incomplete (numbers per cell {min(got)} to {max(got)})"); continue
        base = {n: (pred[cellof[none, n]] - t["w"]) ** 2 if n else np.full(200, np.nan) for n in G}
        for p in (0.9, 0.5):
            rel = {n: (a_rel[p, n] - t["w"]) ** 2 for n in (1, 2, 4)}; irr = {n: (a_irr[p, n] - t["w"]) ** 2 for n in (1, 2, 4)}
            e = summary(base, rel, irr, p, np.arange(200)); b = [np.median(summary(base, rel, irr, p, rng.integers(0, 200, 200))) for _ in range(1000)]
            share = {lab: np.mean(np.concatenate([np.abs(a[p, n] - E.preds(t, t[col], p, n, "reference")) for n in (1, 2, 4)]) <= 2)
                     for lab, a, col in (("relevant", a_rel, "valid10"), ("irrelevant", a_irr, "invalid10"))}
            print(f"{name}, stated {round(100 * (1 - p))}%: ESS per n {e[0]:.1f} {e[1]:.1f} {e[2]:.1f}, median {np.median(e):.1f} [{np.percentile(b, 2.5):.1f}, {np.percentile(b, 97.5):.1f}]"
                  f"; within 2 of the reference: relevant {share['relevant']:.0%}, irrelevant {share['irrelevant']:.0%}; reasoned {np.mean(tr > 0):.2f} / {np.mean(ti > 0):.2f}")


if __name__ == "__main__":
    rows = main_rows()
    print("\nPer demonstration count (ESS on the run's own curve; error against the reference's on the same tasks):")
    for r in rows:
        print(f"{r['run']:26s} {r['condition']:34s} " + "  ".join(f"n={n}: ESS {r[f'ess{n}']:5.1f} (ref {r[f'ideal_ess{n}']:5.1f}) err {r[f'error{n}']:5.1f}/{r[f'ideal_error{n}']:5.1f} think {r[f'thinking{n}']:.2f}" for n in (1, 2, 4)))
    print()
    matched()
