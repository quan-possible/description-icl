"""Artifact checks on the saved replies of the main experiment (200 tasks, 11 runs): what each raw reply looks like and
whether the number read from it is the model's answer, whether a reply reasoned, was cut off, failed or used a tool,
and how much of each cell's squared error a few replies carry."""
import json, pathlib, re, sys
H = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(H.parent), str(H)]
import numpy as np
import llm_test as T, reasoning as R

P = H.parent
T.S = 2000
t = {k: v[:200] for k, v in T.make_tasks(T.MAIN).items()}
prompts = json.load(open(P / "haiku/prompts.json"))
none = T.REASON_CONDS[0]
BARE = re.compile(r"^\s*\**[1-9]\d\d(\.\d+)?\**\s*$")


def group(c):
    if c[1] is None: return "no description"
    if len(c) > 4: return "specificity control"
    if c[3]: return "stated reliability (open)"
    return "description" if c[2] else "irrelevant description"


def records(kind, path):
    """One dict per prompt: text, reasoning tokens (None if not recorded), cut off, failed, tool use."""
    if kind == "npz":
        d = dict(np.load(path, allow_pickle=True))  # read each array once
        for j, q in enumerate(prompts):
            if q["cell"] < d["pred"].shape[0]:
                yield j, dict(text=str(d["replies"][q["cell"] * 200 + q["task"]]), tok=float(d["tokens"][q["cell"], q["task"]]), cut=not bool(d["finished"][q["cell"], q["task"]]), whole=True)
        return
    if kind == "olmo":
        for j, (ans, tok) in json.load(open(path)).items():
            yield int(j), dict(text=ans or "", tok=tok)
        return
    for j, q in enumerate(prompts):
        f, g = path / f"{j}.json", path / f"{j}.txt"
        if kind == "dir" and f.exists():
            r = json.load(open(f))
            yield j, dict(text=r["result"], tok=r["usage"]["output_tokens_details"]["thinking_tokens"], fail=bool(r.get("is_error")) or r.get("num_turns", 1) != 1 or bool(r.get("permission_denials")), cut=r.get("stop_reason") != "end_turn")
        elif kind == "openrouter" and f.exists():
            r = json.load(open(f)); rs = path.parent / f"{path.name}-resampled/{j}.json"; first_cut = r["finish_reason"] == "length"
            if first_cut and rs.exists():
                r = json.load(open(rs))
            yield j, dict(text=r["answer"] or "", tok=r["reasoning_tokens"] or 0, cut=r["finish_reason"] == "length", resampled=first_cut)
        elif kind == "codex" and g.exists():
            log = g.with_suffix(".jsonl").read_text(errors="ignore") if g.with_suffix(".jsonl").exists() else ""
            m = re.findall(r'"reasoning_output_tokens":(\d+)', log)
            yield j, dict(text=g.read_text(), tok=int(m[-1]) if m else None, tool='"command_execution"' in log or '"mcp_tool_call"' in log or '"web_search"' in log)


if __name__ == "__main__":
    show = "--show" in sys.argv
    for name, kind, path in R.RUNS:
        if not path.exists(): continue
        recs = dict(records(kind, path)); n = len(recs)
        text = {j: (r["text"].split("<|channel|>final<|message|>")[-1] if r.get("whole") else r["text"]) for j, r in recs.items()}
        bare = [j for j in recs if BARE.match(text[j])]
        nonum = [j for j in recs if np.isnan(T.read_number(text[j]))]
        odd = [j for j in recs if j not in set(bare) and j not in set(nonum)]
        print(f"\n{name}: {n} replies | a bare three-digit number {len(bare) / n:.1%} | other text with a number {len(odd)} | no number read {len(nonum)}"
              f" | cut off {sum(bool(r.get('cut')) for r in recs.values())} | resampled after a cut-off {sum(bool(r.get('resampled')) for r in recs.values())}"
              f" | failed call {sum(bool(r.get('fail')) for r in recs.values())} | tool use {sum(bool(r.get('tool')) for r in recs.values())}")
        g = {}
        for j, r in recs.items():
            c, k = T.REASON_CELLS[prompts[j]["cell"]]
            if r.get("tok") is not None:
                g.setdefault((group(c), k if group(c) == "no description" else "1,2,4"), []).append(r["tok"])
        keys = [k for k in g if k[0] != "no description" or k[1] in (1, 4, 16, 64)]
        print("  share that reasoned (mean tokens): " + "; ".join(f"{a} n={b}: {np.mean(np.array(g[a, b]) > 0):.2f} ({np.mean(g[a, b]):.0f})" for a, b in keys))
        if show:
            for j in (odd + nonum)[:8]:
                print(f"    odd reply {j}: {text[j][-160:]!r} -> read as {T.read_number(text[j])}")
        # how much of each description cell's squared error its worst four replies carry
        pred, _ = R.load(kind, path); cell = {(c, k): i for i, (c, k) in enumerate(T.REASON_CELLS)}; out = []
        for c in T.REASON_CONDS[1:4]:
            for k in (1, 2, 4):
                ref = T.ideal_mean(t, c, k); p = pred[cell[c, k]]; e = (p - t["w"]) ** 2; far = np.abs(p - ref) > 40
                keep = ~far & ~np.isnan(p)
                out.append(f"sd {c[1]} n={k}: {int(far.sum())} far, rmse {np.sqrt(np.nanmean(e)):.1f} -> {np.sqrt(e[keep].mean()):.1f} (ref {np.sqrt(np.mean((ref - t['w']) ** 2)):.1f})")
        print("  replies more than 40 from the Bayes answer, and rmse with and without them:\n    " + "\n    ".join(out))
