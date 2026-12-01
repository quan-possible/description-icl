"""rules.py [replies-dir ...]: which rule each answer in the specificity control follows. Each reply in cells 13-15
(stated sd 10) and 25-27 (stated sd 60) is read at n = 4 (cells 15 and 27), where the rules give distinct weights, is read as an implied weight on the stated value,
w = (answer - shown mean) / (stated value - shown mean), on replies where the two differ by at least GAP. w is labelled
by the nearest rule within TOL: Bayes (precision-weighted, 1/tau^2 against n/sigma^2), swapped (precisions exchanged),
stated value only (w = 1), shown mean only (w = 0), and stated value as one more number (w = 1/(n+1)); rules that give
the same weight in a cell (e.g. Bayes and one-more-number at stated sd 60) share a label. Otherwise "other"."""
import json, re, sys
import numpy as np

sys.path.insert(0, "..")
import llm_test as T

P, S, TOL, GAP = json.load(open("../haiku/prompts.json")), 60.0, 0.05, 30
num = T.read_number  # the paper's readout: the final answer


def reply(d, k):  # replies are K.txt (number) or, for Haiku, K.json (the CLI's result record)
    try:
        return open(f"{d}/{k}.txt").read()
    except FileNotFoundError:
        return json.load(open(f"{d}/{k}.json")).get("result")


def rules(tau, n):
    a, b = 1 / tau**2, n / S**2
    r = {"Bayes": a / (a + b), "swapped": b / (a + b), "value only": 1.0, "mean only": 0.0, "value as one number": 1 / (n + 1)}
    out = {}
    for k, v in r.items():  # merge rules with the same weight here
        same = next((k2 for k2, v2 in out.items() if abs(v2 - v) < 1e-9), None)
        out[f"{same} = {k}" if same else k] = out.pop(same) if same else v
    return out


def classify(d, cells):
    counts, ws = {}, []
    for c in cells:
        for i in range(200):
            try:
                pred = num(reply(d, c * 200 + i))
            except (FileNotFoundError, TypeError):
                continue
            if np.isnan(pred):  # no number in the reply
                continue
            p = P[c * 200 + i]["prompt"]
            m, tau = map(float, re.search(r"mean (\d+) and standard deviation (\d+)", p).groups())
            y = np.array(p.split("\n\n")[1].split(), float)
            if abs(m - y.mean()) < GAP:
                continue
            w = (pred - y.mean()) / (m - y.mean())
            r = rules(tau, len(y))
            best = min(r, key=lambda k: abs(r[k] - w))
            lab = best if abs(r[best] - w) <= TOL else "other"
            counts[lab] = counts.get(lab, 0) + 1
    return counts


for d in sys.argv[1:]:
    for name, cells in (("sd 10", (15,)), ("sd 60", (27,))):
        cs = classify(d, cells)
        tot = sum(cs.values())
        print(f"{d.split('/')[-1]:34s} stated {name}: {tot:3d} replies  " + ", ".join(f"{k} {v / tot:.0%}" for k, v in sorted(cs.items(), key=lambda kv: -kv[1])))
