# mmlu_prompts.py: 1,000 MMLU test questions drawn at random (seed 0) from cais/mmlu all/test (mmlu-data/test.parquet),
# asked for the letter alone, so the model cannot reason in its answer; writes mmlu-prompts.json for ask.sh.
import json, random
import pandas as pd

df = pd.read_parquet("mmlu-data/test.parquet")
rows = random.Random(0).sample(range(len(df)), 1000)
out = []
for i in rows:
    r = df.iloc[i]
    opts = "\n".join(f"{l}) {c}" for l, c in zip("ABCD", r.choices))
    out.append({"prompt": "Answer the following multiple choice question. Reply with only the letter of the correct "
                          f"answer (A, B, C or D), nothing else.\n\n{r.question}\n\n{opts}",
                "answer": "ABCD"[r.answer], "subject": r.subject, "row": int(i)})
json.dump(out, open("mmlu-prompts.json", "w"), indent=0)
print(len(df), "questions;", len(out), "drawn;", len({o["subject"] for o in out}), "subjects")
print(out[0]["prompt"], "\n->", out[0]["answer"])
