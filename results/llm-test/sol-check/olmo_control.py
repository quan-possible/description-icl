"""A thinking model on a prompt set, thinking before it answers (vLLM, greedy, up to 32,768 new tokens, the model card's
setting; at 8,192 only 12 of 20 pilot replies of Olmo 3 7B Think finished). The answer is the text after </think>.
Runs on a Colab GPU from /content/work; writes {prompt index: [answer, or "" if the thinking did not finish, tokens]}.

The prompts go to one vLLM engine together (up to --max-seqs at a time), task by task, so a partial file covers every
cell evenly; the file is saved every --save-every finished replies, and a rerun skips the indices it already holds.
--retry resamples, once each, the replies a greedy run left unfinished (looping to the limit), with the sampling the
model card recommends (Olmo 3 Think: temperature 0.6, top_p 0.95; Qwen3.5: retry_unfinished.py), and records them in
OUT.retried.json.

    python olmo_control.py [repo [out.json]]   # the 1,200 control prompts of control-prompts.json (the earlier runs)
    python olmo_control.py allenai/Olmo-3-7B-Think olmo3-think-full.json --prompts prompts.json --range 0 7400
    python olmo_control.py allenai/Olmo-3-7B-Think olmo3-think-full.json --prompts prompts.json --range 0 7400 --retry
    # the 2026-11-03 run: four G4 VMs, --part J 4 and --kv-fp8 on each, merged into olmo3-think-full.json
"""
import argparse
import json
import os
import time

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo", nargs="?", default="allenai/Olmo-3-7B-Think")
    ap.add_argument("out", nargs="?", default="olmo-control.json")
    ap.add_argument("--prompts", default="control-prompts.json", help="{index: prompt}, or a list of {prompt} (haiku/prompts.json)")
    ap.add_argument("--range", nargs=2, type=int, help="only indices first <= i < last")
    ap.add_argument("--part", nargs=2, type=int, metavar=("J", "N"), help="only tasks t with t %% N == J (one of N VMs)")
    ap.add_argument("--kv-fp8", action="store_true", help="fp8 KV cache: twice the replies at once on one GPU")
    ap.add_argument("--budget", type=int, default=32768)
    ap.add_argument("--max-seqs", type=int, default=256)
    ap.add_argument("--gpu-mem", type=float, default=0.92)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--retry", action="store_true")
    args = ap.parse_args()

    raw = json.load(open(args.prompts))
    qs = {str(i): q["prompt"] for i, q in enumerate(raw)} if isinstance(raw, list) else raw
    if args.range:
        qs = {k: v for k, v in qs.items() if args.range[0] <= int(k) < args.range[1]}
    if args.part:
        qs = {k: v for k, v in qs.items() if int(k) % 200 % args.part[1] == args.part[0]}
    res = json.load(open(args.out)) if os.path.exists(args.out) else {}
    if args.retry:
        keys = [k for k in qs if k in res and not res[k][0]]
        retried = args.out[:-5] + ".retried.json"
        done = set(json.load(open(retried))) if os.path.exists(retried) else set()
        keys = [k for k in keys if k not in done]
        json.dump(sorted(done | set(keys), key=int), open(retried, "w"))
        params = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=args.budget, seed=0)
    else:
        keys = [k for k in qs if k not in res]
        params = SamplingParams(temperature=0, max_tokens=args.budget)
    keys.sort(key=lambda k: (int(k) % 200, int(k)))  # task by task, so each part scores on its own
    print(f"{len(keys)} prompts to run, {len(res)} already in {args.out}", flush=True)
    if not keys:
        return
    tok = AutoTokenizer.from_pretrained(args.repo)
    llm = LLM(args.repo, max_model_len=args.budget + 1024, seed=0, max_num_seqs=args.max_seqs,
              gpu_memory_utilization=args.gpu_mem, **({"kv_cache_dtype": "fp8"} if args.kv_fp8 else {}))
    engine = llm.llm_engine
    for k in keys:
        text = tok.apply_chat_template([{"role": "user", "content": qs[k]}], tokenize=False, add_generation_prompt=True,
                                       enable_thinking=True)  # Qwen3.5 thinks only when asked; others ignore it
        engine.add_request(k, text, params)
    t0, new, tokens, prog, beat = time.time(), 0, 0, {}, time.time()
    while engine.has_unfinished_requests():
        for o in engine.step():
            prog[o.request_id] = len(o.outputs[0].token_ids)
            if time.time() - beat > 300:  # generation throughput, all running replies counted
                beat = time.time()
                print(f"{time.strftime('%H:%M:%S')} generated {sum(prog.values())} tokens in {beat - t0:.0f} s "
                      f"({sum(prog.values()) / (beat - t0):.0f} tokens/s); {len(prog) - new} replies running", flush=True)
            if not o.finished:
                continue
            t = o.outputs[0].text
            res[o.request_id] = [t.split("</think>")[-1].strip() if "</think>" in t else "", len(o.outputs[0].token_ids)]
            new, tokens = new + 1, tokens + len(o.outputs[0].token_ids)
            if new == 1:
                print("first reply, raw end:", repr(t[-300:]), flush=True)
            if new % args.save_every == 0 or not engine.has_unfinished_requests():
                json.dump(res, open(args.out + ".tmp", "w"))
                os.replace(args.out + ".tmp", args.out)
                part = [res[k] for k in keys if k in res]
                print(f"{time.strftime('%H:%M:%S')} {new}/{len(keys)} done; finished {sum(bool(a) for a, _ in part)}/{len(part)}; "
                      f"mean tokens {tokens / new:.0f}; {tokens / (time.time() - t0):.0f} tokens/s of finished replies", flush=True)
    json.dump(res, open(args.out + ".tmp", "w"))
    os.replace(args.out + ".tmp", args.out)
    print("done", flush=True)


if __name__ == "__main__":  # vLLM spawns workers when CUDA is already up (Qwen3.5), which re-imports this file
    main()
