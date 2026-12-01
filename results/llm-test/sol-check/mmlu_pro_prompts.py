# mmlu_pro_prompts.py: 1,000 MMLU-Pro test questions drawn at random (seed 0) from TIGER-Lab/MMLU-Pro
# (mmlu-pro-data/test.parquet, 12,032 questions, up to ten options), asked for the letter alone as mmlu_prompts.py
# does; writes mmlu-pro-prompts.json for ask.sh and ../haiku/ask.sh. Compare: gpt-oss-20b (low) 71.8% on Artificial
# Analysis's MMLU-Pro.
import json, random
import pandas as pd

df = pd.read_parquet("mmlu-pro-data/test.parquet")
rows = random.Random(0).sample(range(len(df)), 1000)
out = []
for i in rows:
    r = df.iloc[i]
    letters = "ABCDEFGHIJ"[:len(r.options)]
    opts = "\n".join(f"{l}) {c}" for l, c in zip(letters, r.options))
    out.append({"prompt": "Answer the following multiple choice question. Reply with only the letter of the correct "
                          f"answer ({', '.join(letters[:-1])} or {letters[-1]}), nothing else.\n\n{r.question}\n\n{opts}",
                "answer": r.answer, "subject": r.category, "row": int(i)})
json.dump(out, open("mmlu-pro-prompts.json", "w"), indent=0)
print(len(df), "questions;", len(out), "drawn;", len({o["subject"] for o in out}), "categories")
print(out[0]["prompt"], "\n->", out[0]["answer"])
