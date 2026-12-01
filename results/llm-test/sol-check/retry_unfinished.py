"""Resample the replies a greedy run of olmo_control.py left unfinished (looping to the 32,768-token limit), once each,
with the sampling the model's card recommends for thinking (Qwen3.5: temperature 1.0, top_p 0.95, top_k 20, presence
penalty 1.5). Writes a copy of the answers file with those replies filled in and marked in retried.json.

    python retry_unfinished.py repo answers.json out.json
"""
import json
import sys

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


def main():
    repo, src, out = sys.argv[1:4]
    budget, qs, res = 32768, json.load(open("control-prompts.json")), json.load(open(src))
    ks = [k for k, (a, _) in res.items() if not a]
    tok = AutoTokenizer.from_pretrained(repo)
    llm = LLM(repo, max_model_len=budget + 1024, seed=0)
    texts = [tok.apply_chat_template([{"role": "user", "content": qs[k]}], tokenize=False, add_generation_prompt=True,
                                     enable_thinking=True) for k in ks]
    sp = SamplingParams(temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5, max_tokens=budget, seed=0)
    json.dump(ks, open("retried.json", "w"))
    for s in range(0, len(ks), 100):  # saved after each chunk
        for k, o in zip(ks[s:s + 100], llm.generate(texts[s:s + 100], sp, use_tqdm=False)):
            t = o.outputs[0].text
            res[k] = [t.split("</think>")[-1].strip() if "</think>" in t else "", len(o.outputs[0].token_ids)]
        json.dump(res, open(out, "w"))
        print(f"retried {min(s + 100, len(ks))}/{len(ks)}; finished {sum(bool(res[k][0]) for k in ks)}", flush=True)


if __name__ == "__main__":
    main()
