"""score.py: ESS at every demonstration count, for the reliable descriptions (n = 0, 1, 2, 4) and for the unreliable
one (a stated 10% chance of being wrong; c = 4 and c = 36; n = 0, 1, 2, 4, 8, 16), on the first 200 tasks.

Each run's baseline curve is its own error without a description at 1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64
demonstrations: the main experiment's counts plus 24 and 56 from this folder. ESS is Definition 1 by analyze.worth,
as everywhere else. The unreliable description's error is 0.9 times the error with the task's relevant description
plus 0.1 times the error with an irrelevant one, as in ../stated-matched/score.py. Cells come from the main run
(n = 1, 2, 4 of the reliable descriptions), from ../stated-fallback and ../stated-matched (c = 36, n = 1, 2, 4) and
from this folder (everything else). Prints tables; writes extension.csv here. `python3 score.py` scores every run
whose replies are complete; `--partial` scores cells as they are."""
import csv, json, pathlib, re, sys
H = pathlib.Path(__file__).resolve().parent; P = H.parent; sys.path[:0] = [str(P), str(H)]
import numpy as np
import llm_test as T, analyze as A, reasoning as R
from make_prompts import CELLS, NONE, P as PREL
import open_check as C

T.S = 2000
t = {k: v[:200] for k, v in T.make_tasks(T.MAIN).items()}
w = t["w"]
G = [0, 1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64]
NS_REL, NS_MIX = (0, 1, 2, 4), (0, 1, 2, 4, 8, 16)
RUNS = [  # name, kind, main run, relevant arm, irrelevant arm (c = 36, n = 1, 2, 4), new cells; paths from ../
    ("GPT-6 Sol, none", "codex", "sol-check/replies-gpt-6-sol-none-notools", "stated-fallback/replies-sol-none-notools", "stated-matched/replies-sol-none-notools", "extension/replies-sol-none-notools"),
    ("GPT-6 Sol, low", "codex", "sol-check/replies-gpt-6-sol-low-notools", "stated-fallback/replies-sol-low-notools", "stated-matched/replies-sol-low-notools", "extension/replies-sol-low-notools"),
    ("GPT-6 Sol, high", "codex", "sol-check/replies-gpt-6-sol-high-notools", "stated-fallback/replies-sol-high-notools", "stated-matched/replies-sol-high-notools", "extension/replies-sol-high-notools"),
    ("GPT-6.1 Terra, none", "codex", "sol-check/replies-gpt-6.1-terra-none-notools", "stated-fallback/replies-terra-none-notools", "stated-matched/replies-terra-none-notools", "extension/replies-terra-none-notools"),
    ("GPT-6.1 Terra, high", "codex", "sol-check/replies-gpt-6.1-terra-high-notools", "stated-fallback/replies-terra-high-notools", "stated-matched/replies-terra-high-notools", "extension/replies-terra-high-notools"),
    ("Opus 4.6, none", "dir", "cloud/opus-none-main", "cloud/opus-none-fallback", "cloud/opus-none-matched", "cloud/opus-none-ext"),
    ("Opus 4.6, high", "dir", "haiku/replies-opus46-high", "stated-fallback/replies-opus46-high", "stated-matched/replies-opus46-high", "cloud/opus-high-ext"),
    ("Haiku 5.5, high", "dir", "cloud/haiku-main", "cloud/haiku-fallback", "cloud/haiku-matched", "cloud/haiku-ext")]
# the open-weight models (open_run.py on Colab): one file of replies a run; without reasoning it also holds the main
# experiment's prompts, with reasoning the main experiment is the paper's run (open_check.REASON)
RUNS += [(f"{name}, {'reasoning' if mode == 'reason' else 'none (Colab)' if m == 'gemma' else 'none'}", f"open:{m}:{mode}", *[f"extension/open/{m}-{mode}.jsonl"] * 4)
         for m, name in (("gptoss", "gpt-oss-20b"), ("qwen", "Qwen3.5 9B"), ("gemma", "Gemma 4 31B")) for mode in ("plain", "reason")]
# Gemma 4 31B without reasoning is its run on the Gemini API with thinking off (api_run.py --think-level minimal,
# 30 Nov to 1 Dec 2026): the server of its run with reasoning. Its Colab run of 20 Nov is "none (Colab)" above.
RUNS += [("Gemma 4 31B, none", "open:gemma:none-api", *["extension/open/gemma-none-api.jsonl"] * 4)]
# gpt-oss-20b's "reasoning" row above is the paper's low effort; medium is the effort setup.md fixes for it
RUNS += [("gpt-oss-20b, medium", "open:gptoss:reason-medium", *["extension/open/gptoss-reason-medium.jsonl"] * 4)]
# Qwen3.8 27B (q38_job.sh): a 4-bit AWQ copy through vLLM in both modes, every prompt set; with reasoning at medium effort
RUNS += [(f"Qwen3.8 27B, {'reasoning' if mode == 'reason' else 'none'}", f"open:qwen38:{mode}", *[f"extension/open/qwen38-{mode}.jsonl"] * 4)
         for mode in ("plain", "reason")]
ext_rows = json.load(open(H / "prompts.json"))
old_rows = json.load(open(P / "stated-matched/prompts.json"))
main_rows = json.load(open(P / "haiku/prompts.json"))
main_cell = {(c, n): k for k, (c, n) in enumerate(T.REASON_CELLS)}


def read(kind, d, rows):
    """pred[cell][task] and reasoning tokens for a reply folder indexed like `rows`."""
    out, tok = {}, {}
    for j, r in enumerate(rows):
        f = d / (f"{j}.txt" if kind == "codex" else f"{j}.json")
        if not (f.exists() and f.stat().st_size):
            continue
        if kind == "codex":
            v = T.read_number(f.read_text()); log = f.with_suffix(".jsonl")
            m = re.findall(r'"reasoning_output_tokens":(\d+)', log.read_text(errors="ignore")) if log.exists() else []
            k = int(m[-1]) if m else np.nan
        else:
            q = json.load(open(f)); v, k = T.read_number(q["result"]), q["usage"]["output_tokens_details"]["thinking_tokens"]
        key = r["cell"] if "sd" in r else (r["p"], r["n"])
        out.setdefault(key, np.full(200, np.nan))[r["task"]] = v; tok.setdefault(key, np.full(200, np.nan))[r["task"]] = k
    return out, tok


def read_open(rs, model, mode, name, rows):
    """read() for one prompt set (name) of an open_run.py file already loaded as rs."""
    out, tok = {}, {}
    for j, r in enumerate(rows):
        if (q := rs.get(f"{name}:{j}")) is None:
            continue
        key = r["cell"] if "sd" in r or name == "main" else (r["p"], r["n"])
        out.setdefault(key, np.full(200, np.nan))[r["task"]] = C.value(model, mode, q); tok.setdefault(key, np.full(200, np.nan))[r["task"]] = q["tokens"]
    return out, tok


def reference(raw=False):
    """The Bayesian reference's squared errors (its predictions if raw), in the layout `cells` returns for a run."""
    f = (lambda v: v) if raw else (lambda v: (v - w) ** 2)
    sq = {("none", n): f(T.ideal_mean(t, NONE, n)) for n in G[1:]}
    for tol in T.REGIMES[T.MAIN]:
        for n in NS_REL:
            sq["rel", tol, n] = f(T.ideal_mean(t, (T.MAIN, tol, True, None), n))
    for tol in (30, 10):
        for n in NS_MIX:
            for valid in (True, False):
                sq["mix", tol, valid, n] = f(T.ideal_mean(t, (T.MAIN, tol, valid, PREL), n, PREL))
    return sq, {}


def cells(kind, main, fb, mt, ext, raw=False):
    """Squared errors per cell for one run (its predictions if raw), gathered from its four reply folders (nan where a
    reply is missing)."""
    f = (lambda v: v) if raw else (lambda v: (v - w) ** 2)
    if kind.startswith("open"):
        _, model, mode = kind.split(":"); rs = C.load(P / ext)
        e, et = read_open(rs, model, mode, "ext", ext_rows); frel, ft = read_open(rs, model, mode, "fallback", old_rows); firr, it = read_open(rs, model, mode, "matched", old_rows)
        m, mt_ = read_open(rs, model, mode, "main", main_rows); nan = np.full(200, np.nan)
        if m:  # this run answered the main experiment's prompts too (every run without reasoning; gpt-oss-20b with)
            pred, tokens = (np.array([d.get(k, nan) for k in range(len(T.REASON_CELLS))]) for d in (m, mt_))
        else:
            pred, tokens = R.load(*C.REASON[model])
    else:
        pred, tokens = R.load(kind, P / main)
        e, et = read(kind, P / ext, ext_rows); frel, ft = read(kind, P / fb, old_rows); firr, it = read(kind, P / mt, old_rows)
    nan = np.full(200, np.nan); sq, tok = {}, {}
    ek = {(c, n): k for k, (c, n) in enumerate(CELLS)}
    for n in G[1:]:
        sq["none", n] = f(pred[main_cell[NONE, n]] if (NONE, n) in main_cell else e.get(ek[NONE, n], nan))
    for tol in T.REGIMES[T.MAIN]:
        c = (T.MAIN, tol, True, None)
        for n in NS_REL:
            sq["rel", tol, n] = f(e.get(ek[c, 0], nan) if n == 0 else pred[main_cell[c, n]])
            tok["rel", tol, n] = et.get(ek[c, 0], nan) if n == 0 else tokens[main_cell[c, n]]
    for tol in (30, 10):
        for valid in (True, False):
            c = (T.MAIN, tol, valid, PREL)
            for n in NS_MIX:
                if (c, n) in ek:
                    v, k = e.get(ek[c, n], nan), et.get(ek[c, n], nan)
                else:  # c = 36 at n = 1, 2, 4: the earlier matched design
                    v, k = (frel if valid else firr).get((PREL, n), nan), (ft if valid else it).get((PREL, n), nan)
                sq["mix", tol, valid, n] = f(v); tok["mix", tol, valid, n] = k
    return sq, tok


def ess(sq, kind, tol, n, idx):
    curve = np.array([np.nan] + [np.nanmean(sq["none", k][idx]) for k in G[1:]])
    if kind == "rel":
        r = np.nanmean(sq["rel", tol, n][idx])
    else:
        r = PREL * np.nanmean(sq["mix", tol, True, n][idx]) + (1 - PREL) * np.nanmean(sq["mix", tol, False, n][idx])
    return A.worth(curve, np.array([r if j == n else np.nan for j in G]), n, G)


def fmt(v, cens):
    return "   nan" if np.isnan(v) else f"{'>' if np.isinf(v) else ('<=' if cens else '')}{(G[-1] if np.isinf(v) else v):.1f}".rjust(6)


def table(name, sq, tok, boots, out):
    print(f"\n{name}")
    for kind, tol, ns in [("rel", tol, NS_REL) for tol in T.REGIMES[T.MAIN]] + [("mix", tol, NS_MIX) for tol in (30, 10)]:
        label = f"{'reliable' if kind == 'rel' else 'unreliable (10%)'}, c = {(T.MAIN // tol) ** 2}"
        line = []
        for n in ns:
            v, cens = ess(sq, kind, tol, n, slice(None))
            b = np.array([ess(sq, kind, tol, n, i)[0] for i in boots]); b = np.where(np.isinf(b), 1e9, b)
            lo, hi = (np.nan, np.nan) if np.isnan(v) else np.percentile(b, [2.5, 97.5])
            keys = [("rel", tol, n)] if kind == "rel" else [("mix", tol, True, n), ("mix", tol, False, n)]
            err = np.sqrt(np.nanmean(sq[keys[0]]))
            think = np.nanmean(np.concatenate([np.atleast_1d(tok[k]) for k in keys]) > 0) if tok and all(k in tok for k in keys) else np.nan
            line.append(f"n={n}: {fmt(v, cens)} [{fmt(lo, False).strip()}, {fmt(min(hi, 1e9), False).strip() if hi < 1e8 else '>64'}]")
            out.append(dict(run=name, description=label, n=n, ess=v, censored=cens, lo=lo, hi=hi if hi < 1e8 else np.inf, rmse_relevant=err, reasoned=think,
                            replies=int(min(np.isfinite(sq[k]).sum() for k in keys))))
        print(f"  {label:26s} " + "  ".join(line))


if __name__ == "__main__":
    partial = "--partial" in sys.argv
    boots = np.random.default_rng(0).integers(0, 200, (500, 200)); out = []
    sq, tok = reference(); table("Reference", sq, tok, boots, out)
    for name, kind, main, fb, mt, ext in RUNS:
        if not (P / main).exists() or (not partial and not all((P / d).exists() for d in (fb, mt, ext))):
            print(f"\n{name}: replies not there yet"); continue
        sq, tok = cells(kind, main, fb, mt, ext)
        have = min(np.isfinite(v).sum() for v in sq.values())
        if have < 195 and not partial:
            print(f"\n{name}: incomplete (fewest replies in a cell: {have} of 200)"); continue
        table(name, sq, tok, boots, out)
    with open(H / "extension.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(out[0])); wr.writeheader()
        wr.writerows({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()} for r in out)
