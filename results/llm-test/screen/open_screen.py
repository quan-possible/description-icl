"""open_screen.py OUT.jsonl REPO [key=value ...] [--render-only]: on a Colab GPU, answer the pilot's prompts
(pilot.json, or the file named by PROMPTS: [{"k": index into ../haiku/prompts.json, "prompt": text}]) with an
open-weight model whose reasoning is switched off through its chat template. The key=value arguments are the template's switch, as its model card gives
it, e.g. enable_thinking=False or reasoning_effort=0.0 (a value that is not a Python literal is a string). gpt-oss
has no switch: its reply is started in the final channel, as in ../extension/open_run.py. Muse Glimmer has none
either: its template writes reasoning as a turn "<|start|>assistant to=self<|message|>" and the reply to the user
as "<|start|>assistant<|message|>", so its reply is started with "<|message|>". Magistral Small has no switch
either: its template asks for reasoning in a default system prompt, which NO_SYSTEM=1 removes. Greedy, 24 new tokens, special
tokens kept so that any thinking shows. With the switch turned on instead (enable_thinking=True) the same script
gives the model's replies with reasoning: set NEW_TOKENS to the reasoning budget and BATCH to what the GPU holds.

Writes one JSON line per prompt {k, text, tokens: new tokens before the end-of-reply token} after a first line
{repo, kwargs, rendered: the first prompt as sent, weights_gb, precision}, batch by batch, so a run that is cut
short keeps what it has. A model whose weights as released take more than 85% of the GPU's memory (a 30B
model on a 40 GB GPU) is loaded at 8 bits (bitsandbytes). If that fails, as it does for a mixture-of-experts model
whose expert weights bitsandbytes leaves at 16 bits (GLM-4.7-Flash, Nemotron 3.5 Lightning, 24 Nov), the model is
loaded as released with the layers that do not fit the GPU kept in the machine's memory, and only then at 4 bits.
BITS=4 or BITS=8 forces a precision, to compare the two on one model.
--render-only stops after writing that first line (tokenizer only), to inspect a model's format.
"""
import ast, gc, json, os, re, sys

import torch
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer


def literal(s):
    try:
        return ast.literal_eval(s)
    except (ValueError, SyntaxError):
        return s


out, repo, *rest = sys.argv[1:]
kw = {a.split("=", 1)[0]: literal(a.split("=", 1)[1]) for a in rest if "=" in a}
prompts = json.load(open(os.environ.get("PROMPTS", "pilot.json")))
tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token


def turn(content):
    text = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True, **kw)
    if os.environ.get("NO_SYSTEM"):  # Magistral: its reasoning is asked for by a default system prompt, and by nothing else
        text = re.sub(r"(?s)\[SYSTEM_PROMPT\].*?\[/SYSTEM_PROMPT\]", "", text)
    if not text.endswith("<|start|>assistant"):
        return text
    return text + ("<|channel|>final<|message|>" if "<|channel|>" in tok.get_vocab() else "<|message|>")


head = {"repo": repo, "kwargs": kw, "rendered": turn(prompts[0]["prompt"])}
print("rendered:", repr(head["rendered"][-300:]), flush=True)
if "--render-only" in rest:
    open(out, "w").write(json.dumps(head) + "\n"); sys.exit()
weights_gb = sum(s.size or 0 for s in HfApi().model_info(repo, files_metadata=True).siblings if s.rfilename.endswith(".safetensors")) / 2**30
gpu_total = torch.cuda.get_device_properties(0).total_memory / 2**30
head["weights_gb"] = round(weights_gb, 1)
print(f"weights {weights_gb:.1f} GB, GPU {gpu_total:.1f} GB", flush=True)


def load(cls):
    """The model as released if it fits the GPU. Otherwise, in this order: at 8 bits (bitsandbytes), with automatic
    placement and with everything on the GPU, since which of the two works differs by architecture; as released,
    with the layers that do not fit the GPU kept in the machine's memory (slow, but the released precision); at 4
    bits. The precision used is recorded."""
    from transformers import BitsAndBytesConfig
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    split = ("as released, part in CPU memory", dict(dtype="auto", device_map="auto", max_memory={0: f"{int(gpu_total - 8)}GiB", "cpu": f"{int(ram - 8)}GiB"}))
    bnb = {8: BitsAndBytesConfig(load_in_8bit=True), 4: BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)}
    quant = lambda bits: [(f"{bits}-bit", dict(quantization_config=bnb[bits], device_map=d)) for d in ("auto", {"": 0})]
    if os.environ.get("BITS"):
        attempts = quant(int(os.environ["BITS"]))
    elif weights_gb <= 0.85 * gpu_total:
        attempts = [("as released", dict(dtype="auto", device_map="cuda")), split]
    else:
        attempts = quant(8) + [split] + quant(4)
    for precision, how in attempts:
        try:
            model = cls.from_pretrained(repo, trust_remote_code=True, **how)
            head["precision"] = precision
            return model
        except (torch.OutOfMemoryError, RuntimeError, ValueError) as e:
            if "Unrecognized configuration class" in str(e):
                raise
            print(f"{precision}, device_map {how['device_map']}: {type(e).__name__}: {str(e)[:300]}", flush=True)
        # freed here, not in the except block: there the exception still holds the half-loaded model (GLM, 24 Nov)
        gc.collect(); torch.cuda.empty_cache()
        print(f"GPU memory still held after the failed load: {torch.cuda.memory_allocated() / 2**30:.1f} GB", flush=True)
    raise RuntimeError("no way of loading it fits this machine")


try:
    model = load(AutoModelForCausalLM).eval()
except ValueError as e:
    if "Unrecognized configuration class" not in str(e):
        raise
    model = load(AutoModelForImageTextToText).eval()  # a multimodal architecture
new_tokens, batch_size = int(os.environ.get("NEW_TOKENS", 24)), int(os.environ.get("BATCH", 25))
f = open(out, "w"); f.write(json.dumps(head) + "\n"); f.flush()
done = 0
for i in range(0, len(prompts), batch_size):
    batch = prompts[i : i + batch_size]
    enc = tok([turn(p["prompt"]) for p in batch], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    with torch.no_grad():
        gen = model.generate(**enc, max_new_tokens=new_tokens, do_sample=False)
    for p, g in zip(batch, gen):
        new = g[enc["input_ids"].shape[1] :]
        row = {"k": p["k"], "text": tok.decode(new[new != tok.pad_token_id], skip_special_tokens=False), "tokens": int((new != tok.pad_token_id).sum())}
        f.write(json.dumps(row) + "\n"); done += 1
    f.flush()
    print(i, row["tokens"], repr(row["text"][-60:]), flush=True)
print(repo, "done:", done, "replies,", round(torch.cuda.max_memory_allocated() / 2**30, 1), "GB", flush=True)
