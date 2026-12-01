"""vllm_client.py OUT.jsonl BASE_REPO PROMPTS LIMIT MINUTES [key=value ...]: send PROMPTS to a vLLM server on
localhost:8000 (started by vllm_speed_job.sh), all at once, and time it.

Each prompt is rendered here with BASE_REPO's own chat template and the key=value switches, exactly as
open_screen.py renders it, and sent to the completions endpoint as text, so that a compressed copy's template or
the server's reasoning parser cannot change what the model sees. Greedy, at most LIMIT new tokens, special tokens
kept. Writes the same lines as open_screen.py (first line {repo, kwargs, rendered, precision}, then {k, text,
tokens} with finish and seconds added), each reply as it arrives, so mix_score.py and think_score.py read the
file unchanged. A reply still running after MINUTES is dropped and counted. The last line printed is the count
and the new tokens per second over all replies.
"""
import ast, concurrent.futures as cf, json, os, sys, time, urllib.request

from transformers import AutoTokenizer

out, base, pfile, limit, minutes, *rest = sys.argv[1:]


def literal(s):
    try:
        return ast.literal_eval(s)
    except (ValueError, SyntaxError):
        return s


kw = {a.split("=", 1)[0]: literal(a.split("=", 1)[1]) for a in rest if "=" in a}
tok = AutoTokenizer.from_pretrained(base)
prompts = json.load(open(pfile))
render = lambda c: tok.apply_chat_template([{"role": "user", "content": c}], tokenize=False, add_generation_prompt=True, **kw)


def call(path, body=None, timeout=60):
    req = urllib.request.Request("http://localhost:8000/v1/" + path, data=body and json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


t0 = time.time()
while True:
    try:
        call("models"); break
    except Exception as e:
        if time.time() - t0 > 45 * 60 or os.path.exists("server.exit"):
            print("the server did not start:", e); sys.exit(1)
        time.sleep(20)
print(f"server up after {time.time() - t0:.0f} s; rendered: {render(prompts[0]['prompt'])[-200:]!r}", flush=True)
start = time.time(); deadline = start + float(minutes) * 60
f = open(out, "w")
f.write(json.dumps({"repo": os.environ.get("SERVED", base), "kwargs": kw, "rendered": render(prompts[0]["prompt"]), "precision": os.environ.get("PRECISION", "vLLM")}) + "\n"); f.flush()


def one(p):
    r = call("completions", {"model": "m", "prompt": render(p["prompt"]), "max_tokens": int(limit), "temperature": 0, "skip_special_tokens": False, "add_special_tokens": False}, timeout=max(deadline - time.time(), 1))
    c = r["choices"][0]
    return {"k": p["k"], "text": c["text"], "tokens": r["usage"]["completion_tokens"], "finish": c["finish_reason"], "seconds": round(time.time() - start, 1)}


done = tokens = 0
with cf.ThreadPoolExecutor(len(prompts)) as pool:
    for fut in cf.as_completed([pool.submit(one, p) for p in prompts]):
        try:
            row = fut.result()
        except Exception as e:
            print("dropped:", type(e).__name__, str(e)[:120], flush=True); continue
        f.write(json.dumps(row) + "\n"); f.flush(); done += 1; tokens += row["tokens"]
        print(done, row["seconds"], row["tokens"], row["finish"], repr(row["text"][-50:]), flush=True)
wall = time.time() - start
print(f"{done} of {len(prompts)} replies in {wall / 60:.1f} min, {tokens} new tokens, {tokens / wall:.0f} tokens/s over the whole batch", flush=True)
