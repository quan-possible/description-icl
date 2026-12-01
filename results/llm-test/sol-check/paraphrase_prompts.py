"""paraphrase_prompts.py: the wording ablation (paper Appendix C, Table paraphrase) for the first 200 tasks, through
llm_test.py's own prompt(), as paraphrase-prompts.json in the format of ../haiku/prompts.json (index = cell * 200 + task).
Cell = 9 (k - 1) + 3 j + i: paraphrase k = 1, 2, 3, stated sd REGIMES[60][j] = 60, 30, 10 (c = 1, 4, 36), n = (1, 2, 4)[i].
The no-description prompt does not depend on the wording; it is ../haiku/prompts.json cells 0-2 (n = 1, 2, 4)."""
import json
import sys

sys.path.insert(0, "..")
import llm_test as T

T.S = 2000  # the main run's tasks, as reason_prompts() uses; the first 200 are the Haiku / Sol tasks
t = T.make_tasks(T.MAIN)
out = []
for k in (1, 2, 3):
    T.PARAPHRASE = k
    for tol in T.REGIMES[T.MAIN]:
        for n in T.ABLATION_NS:
            cell = len(out) // 200
            out += [dict(cell=cell, task=i, prompt=T.prompt(t, (T.MAIN, tol, True, None), i, n)) for i in range(200)]
json.dump(out, open("paraphrase-prompts.json", "w"))
print(len(out), "prompts")
