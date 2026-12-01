"""open_run.py MODE REPO OUT.jsonl NAME=PROMPTS.json [...] [--tasks N] [--batch B] [--budget T] [--effort E] [--sample] [--part J N] [--kv-fp8] [--max-seqs M]

Answer prompt lists with an open-weight model on a Colab GPU, in the setup the paper's row for that model used:

  written  no reasoning; the number the model writes, greedy, 8 new tokens (llm_test.score --written: Qwen3.5 9B,
           Gemma 4 31B)
  dist     no reasoning; the mean of the first-token distribution over the 900 three-digit number tokens
           (llm_test.score: gpt-oss-20b)
  reason   the model reasons first, served by vLLM, greedy, one user message, no system prompt. gpt-oss-20b: effort low,
           4,096 new tokens (llm_test.reason), or --effort medium --budget 32768 (the setup of setup.md). Qwen3.5 9B: thinking on, 32,768 new tokens (openrouter/run.py). Gemma 4
           31B: thinking on, 24,576 new tokens (openrouter/gemini.py). --sample reruns the replies the greedy pass cut
           off at the limit, once each, with the sampling the model's authors recommend, as those two scripts'
           --sample did. Qwen3.8 27B: thinking on at --effort medium (its template's levels are xhigh, medium, low;
           at medium the template adds no text of its own), 32,768 new tokens.
  served   no reasoning; the number the model writes, greedy, 8 new tokens, as `written`, but through vLLM: for a
           model that does not fit the GPU as released (Qwen3.8 27B).

--weights REPO2 loads the weights from REPO2 (a compressed copy) while the prompt is rendered with REPO's own chat
template and sent as text; --gpu-mem F is vLLM's share of the GPU's memory.

Each PROMPTS.json is a list of {"task", "prompt", ...}; --tasks N keeps tasks below N, --part J N the tasks t with
t % N == J (one of N VMs). One line per reply in OUT.jsonl:
{"id": "NAME:index", "text" or "mean"/"mass", "tokens", "finish"}; a later line for the same id replaces an earlier
one, and a rerun skips ids already answered. Raw text is saved (reasoning included); llm_test.read_number reads the
number locally.
"""
import json
import os
import sys
import time



def main():
    args = sys.argv[1:]
    flag = lambda f, d=None: args[args.index(f) + 1] if f in args else d
    mode, repo, out = args[:3]
    gptoss = "gpt-oss" in repo
    prompts = {}
    part, parts = (int(args[args.index("--part") + 1]), int(args[args.index("--part") + 2])) if "--part" in args else (0, 1)
    for spec in [a for a in args[3:] if "=" in a]:
        name, path = spec.split("=")
        prompts.update({f"{name}:{k}": q for k, q in enumerate(json.load(open(path))) if q["task"] < int(flag("--tasks", 10**9)) and q["task"] % parts == part})
    done = {}
    if os.path.exists(out):
        for line in open(out):
            r = json.loads(line)
            done[r["id"]] = r
    if "--sample" in args:
        keys = [k for k in prompts if k in done and done[k].get("finish") == "length" and not done[k].get("resampled")]
    else:
        keys = [k for k in prompts if k not in done]
    keys.sort(key=lambda k: (prompts[k]["task"], k))  # task by task, so a partial file covers every cell evenly
    print(f"{mode} {repo}: {len(keys)} prompts to run, {len(done)} already in {out}", flush=True)
    if not keys:
        return
    log = open(out, "a")


    def save(**r):
        log.write(json.dumps(r) + "\n")
        log.flush()


    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(repo)

    if mode in ("reason", "served"):
        from vllm import LLM, SamplingParams

        q38, served = "Qwen3.8" in repo, mode == "served"
        budget = 8 if served else int(flag("--budget", 4096 if gptoss else 32768 if "Qwen" in repo else 24576))
        card = (dict(temperature=1.0, top_p=1.0) if gptoss  # github.com/openai/gpt-oss README: "We recommend sampling with temperature=1.0 and top_p=1.0"
                else dict(temperature=1.0, top_p=0.95, top_k=20) if q38  # Qwen3.8-27B model card, thinking mode (presence_penalty 0)
                else dict(temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5) if "Qwen" in repo else dict(temperature=1.0, top_p=0.95, top_k=64))
        params = SamplingParams(max_tokens=budget, skip_special_tokens=served, seed=0, **(card if "--sample" in args else dict(temperature=0)))
        extra = {"kv_cache_dtype": "fp8"} if "--kv-fp8" in args else {}
        if "--gpu-mem" in args:
            extra["gpu_memory_utilization"] = float(flag("--gpu-mem"))
        llm = LLM(flag("--weights", repo), max_model_len=max(budget, 1024) + 1024, seed=0, max_num_seqs=int(flag("--max-seqs", 256)), **extra)
        engine = llm.llm_engine
        think = (dict(enable_thinking=False) if served else dict(reasoning_effort=flag("--effort", "low")) if gptoss
                 else dict(enable_thinking=True, reasoning_effort=flag("--effort", "medium")) if q38 else dict(enable_thinking=True))
        for k in keys:
            text = tok.apply_chat_template([{"role": "user", "content": prompts[k]["prompt"]}], tokenize=False, add_generation_prompt=True, **think)
            engine.add_request(k, text, params)
        print("first prompt as sent:", repr(text), flush=True)
        t0, new, tokens, prog, beat = time.time(), 0, 0, {}, time.time()
        while engine.has_unfinished_requests():
            for o in engine.step():
                c = o.outputs[0]
                prog[o.request_id] = len(c.token_ids)
                if time.time() - beat > 300:
                    beat = time.time()
                    print(f"{time.strftime('%H:%M:%S')} {new}/{len(keys)} done; {sum(prog.values()) / (beat - t0):.0f} tokens/s; mean tokens of finished {tokens / max(new, 1):.0f}", flush=True)
                if o.finished:
                    new, tokens = new + 1, tokens + len(c.token_ids)
                    save(id=o.request_id, text=c.text, tokens=len(c.token_ids), finish=c.finish_reason, **({"resampled": True} if "--sample" in args else {}))
                    if new == 1:
                        print("first reply, raw end:", repr(c.text[-400:]), flush=True)
        print(f"done: {new} replies, {tokens} tokens, {time.time() - t0:.0f} s, {tokens / (time.time() - t0):.0f} tokens/s", flush=True)
    else:
        import torch
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(repo, dtype="auto", device_map="cuda").eval()
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token

        def turn(content):  # no thinking before the answer; exactly llm_test.score's turn()
            text = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            return text + "<|channel|>final<|message|>" if text.endswith("<|start|>assistant") else text

        if mode == "dist":
            ids = [tok.encode(str(v), add_special_tokens=False) for v in range(100, 1000)]
            assert all(len(i) == 1 for i in ids), "every three-digit integer must be one token"
            number_ids = torch.tensor([i[0] for i in ids], device="cuda")
            grid = torch.arange(100, 1000, device="cuda", dtype=torch.float64)
        print("first prompt as sent:", repr(turn(prompts[keys[0]]["prompt"])), flush=True)
        batch, t0 = int(flag("--batch", 100)), time.time()
        with torch.inference_mode():
            for a in range(0, len(keys), batch):
                part = keys[a : a + batch]
                x = tok([turn(prompts[k]["prompt"]) for k in part], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                if mode == "written":
                    gen = model.generate(**x, max_new_tokens=8, do_sample=False)
                    for k, g in zip(part, gen[:, x["input_ids"].shape[1] :]):
                        save(id=k, text=tok.decode(g, skip_special_tokens=True), tokens=0, finish="stop")
                else:
                    q = torch.log_softmax(model(**x).logits[:, -1].double(), -1)[:, number_ids].exp()
                    mass = q.sum(-1)
                    mean = (q / mass[:, None] * grid).sum(-1)
                    for k, m, s in zip(part, mean.tolist(), mass.tolist()):
                        save(id=k, mean=m, mass=s, tokens=0, finish="stop")
                if a % (batch * 10) == 0:
                    print(f"{time.strftime('%H:%M:%S')} {a + len(part)}/{len(keys)} done, {time.time() - t0:.0f} s", flush=True)
        print("done", flush=True)


if __name__ == "__main__":  # vLLM spawns workers when CUDA is already up (Qwen3.5), which re-imports this file
    main()
