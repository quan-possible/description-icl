"""pilot_report.py: the property check and the pilot scored against the exact oracle.
For each run: mean Brier loss per cell (description kind, n), the ESS of each note against the run's own no-note curve,
and, for runs whose reasoning is optional, the share of replies that reasoned."""
import json, pathlib, sys
import numpy as np
import filing as F

H = pathlib.Path(__file__).parent
tasks = F.make_tasks()
rows = json.load(open(H / "prompts.json"))

def reply(d, k):
    f = H / d / f"{k}"
    if f.with_suffix(".txt").exists():
        tok = next((json.loads(l)["usage"]["reasoning_output_tokens"] for l in open(f.with_suffix(".jsonl")) if '"turn.completed"' in l), np.nan) if f.with_suffix(".jsonl").exists() else np.nan
        return open(f.with_suffix(".txt")).read(), tok
    if f.with_suffix(".json").exists():
        j = json.load(open(f.with_suffix(".json")))
        return j["result"], j["usage"]["output_tokens_details"]["thinking_tokens"]
    return None, np.nan

def props():
    ps = json.load(open(H / "props.json")); right = np.zeros(6); n = 0; bad = 0
    for k, r in enumerate(ps):
        txt, _ = reply("props-sol-none", k)
        digs = [int(c) for c in txt.split() if c in ("0", "1")][:6] if txt else []
        if len(digs) != 6: bad += 1; continue
        right += np.array(digs) == np.array(r["x"]); n += 1
    print(f"Property check (GPT-6 Sol, no reasoning, {n} messages, {bad} unreadable): accuracy per property",
          " ".join(f"{F.PROPS[i].split()[1] if i else 'outside'}:{a:.2f}" for i, a in enumerate(right / max(n, 1))))

def run(d):
    loss, think = {}, {}
    for r in rows:
        txt, tok = reply(d, r["cell"] * F.TASKS + r["task"])
        if txt is None: continue
        p = F.read(txt); t = F.truth(tasks[r["task"]])
        if np.isnan(p).all(): continue
        loss.setdefault((r["kind"], r["n"]), []).append(np.nanmean((p - t) ** 2))
        think.setdefault((r["kind"], r["n"]), []).append(tok)
    return {c: float(np.mean(v)) for c, v in loss.items()}, think

oracle = {cell: np.mean([np.mean((F.oracle(t, *cell) - F.truth(t)) ** 2) for t in tasks]) for cell in F.CELLS}
props()
runs = sys.argv[1:]
res = {d: run(d) for d in runs}
ns = [n for k, n in F.CELLS if k == "none"]
hdr = "cell".ljust(15) + "oracle".rjust(15) + "".join(d.replace("replies-", "").rjust(22) for d in runs)
print("\nBrier loss (ESS against the learner's own no-note curve):"); print(hdr)
for k, n in F.CELLS:
    def cellstr(lossd):
        if (k, n) not in lossd: return "--".rjust(15)
        e = "" if k == "none" else F.ess(ns, [lossd.get(("none", m), np.nan) for m in ns], lossd[(k, n)], n)
        return (f"{lossd[(k, n)]:.3f}" + ("" if k == "none" else f" ({e:5.1f})")).rjust(15)
    print(f"{k} n={n}".ljust(15) + cellstr(oracle) + "".join(cellstr(res[d][0]).rjust(22) for d in runs))
print("\nShare of replies with reasoning tokens > 0:")
for d in runs:
    th = [x for v in res[d][1].values() for x in v if not np.isnan(x)]
    if th: print(f"  {d}: {np.mean(np.array(th) > 0):.2f} (median {np.median(th):.0f} tokens)")
