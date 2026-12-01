"""gpt-oss-20b on the 1,000 MMLU-Pro questions of mmlu-pro-prompts.json, reasoning at low effort as in the paper's
reasoning run (llm_test.py reason: vLLM, greedy, up to 4,096 new tokens); the answer is the first letter in its final
channel. Runs on a Colab GPU from /content/work; writes mmlu-pro-gptoss20-low.json (letter, finished, tokens, reply).

    python mmlu_pro_gptoss.py
"""
import json
import re

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

REPO, BUDGET, FINAL = "openai/gpt-oss-20b", 4096, "<|channel|>final<|message|>"
qs = json.load(open("mmlu-pro-prompts.json"))
tok = AutoTokenizer.from_pretrained(REPO)
llm = LLM(REPO, max_model_len=BUDGET + 1024, seed=0)
texts = [tok.apply_chat_template([{"role": "user", "content": q["prompt"]}], tokenize=False, add_generation_prompt=True,
                                 reasoning_effort="low") for q in qs]
outs = llm.generate(texts, SamplingParams(temperature=0, max_tokens=BUDGET, skip_special_tokens=False), use_tqdm=False)
res, ok = [], 0
for q, o in zip(qs, outs):
    text = o.outputs[0].text
    done = FINAL in text
    m = re.search(r"\b([A-J])\b", text.split(FINAL)[-1]) if done else None
    letter = m.group(1) if m else ""
    ok += letter == q["answer"]
    res.append({"letter": letter, "finished": done, "tokens": len(o.outputs[0].token_ids), "reply": text})
json.dump(res, open("mmlu-pro-gptoss20-low.json", "w"))
print("example reply:", res[0]["reply"][:600].replace("\n", " "))
print(f"gpt-oss-20b low: {ok}/{len(qs)} correct; finished {sum(r['finished'] for r in res)}; "
      f"mean tokens {sum(r['tokens'] for r in res) / len(res):.0f}", flush=True)
