"""Haiku 5.5 medium, paraphrases 1-2: share of replies without thinking per cell, and among replies with and without
thinking, the share giving the stated value (|pred - m| < 0.5) and within 1 of the Bayes-optimal prediction."""
import json, sys
import numpy as np
sys.path.insert(0, "..")
import llm_test as T
T.S = 2000
t = T.make_tasks(T.MAIN); K = 200; d = "../haiku/replies-medium-paraphrase"
for k in (1, 2, 3):
    skip, st_s, by_s, st_r, by_r = [], [], [], [], []
    for j, tol in enumerate(T.REGIMES[T.MAIN]):
        for i, n in enumerate(T.ABLATION_NS):
            cond = (T.MAIN, tol, True, None); cell = 9 * (k - 1) + 3 * j + i
            m = T.stated(t, cond)[:K].astype(float); ideal = T.ideal_mean(t, cond, n)[:K]
            sk = 0
            for q in range(K):
                r = json.load(open(f"{d}/{cell*K+q}.json")); v = T.read_number(r["result"])
                th = r["usage"]["output_tokens_details"]["thinking_tokens"]
                if v is None: continue
                (st_s if th == 0 else st_r).append(abs(v - m[q]) < 0.5)
                (by_s if th == 0 else by_r).append(abs(v - ideal[q]) < 1)
                sk += th == 0
            skip.append(sk / K)
    print(f"wording {k}: no thinking {min(skip):.0%}-{max(skip):.0%} per cell; without thinking: stated {np.mean(st_s):.0%}, Bayes {np.mean(by_s):.0%} (N={len(st_s)}); with thinking: stated {np.mean(st_r):.0%}, Bayes {np.mean(by_r):.0%} (N={len(st_r)})")
