"""api_run.py BACKEND MODEL OUT.jsonl NAME=PROMPTS.json [...] [--effort E] [--sample] [--only IDS.json] [--tasks N]
        [--provider NAME] [--max-tokens N] [--workers W] [--cap USD] [--think-level L]

Answer prompt lists with an open-weight model served by a provider, in the request of the paper's runs: one user
message, no system prompt, temperature 0, reasoning on.

  openrouter  as ../openrouter/run.py (the paper's Qwen3.5 9B run): reasoning enabled, or `--effort high` for a model
              with effort levels (gpt-oss-20b); `--provider` pins one provider with no fallback. --sample uses the
              Qwen3.5 model card's sampling, for the one rerun of a reply cut off at the token limit.
  gemini      as ../openrouter/gemini.py (the paper's Gemma 4 31B run): the Gemini API, thinking by default
              (--think-level minimal turns it off for Gemma 4; the API refuses a thinking budget); --sample
              uses the Gemma 4 model card's sampling.

Prompts and ids as open_run.py (NAME:index; --tasks N keeps tasks below N); --only IDS.json runs just those ids. One
line per reply in OUT.jsonl: {"id", "answer", "reasoning" (text, where the provider returns it), "tokens" (reasoning
tokens), "completion_tokens", "finish", "provider", "cost"}; a later line for an id replaces an earlier one, and ids
already answered are skipped (with --sample: ids whose last reply was cut off and not yet resampled). Stops sending
once the summed cost of this call passes --cap (default 2 USD) or the provider answers 402. Keys: macOS Keychain
items "openrouter" and "gemini-research"."""
import concurrent.futures as cf, json, os, subprocess, sys, threading, time, urllib.error, urllib.request

args = sys.argv[1:]
flag = lambda f, d=None: args[args.index(f) + 1] if f in args else d
backend, model, out = args[:3]
SAMPLE, EFFORT, PROVIDER = "--sample" in args, flag("--effort"), flag("--provider")
MAXTOK = int(flag("--max-tokens", 32768 if backend == "openrouter" else 24576))
KEY = subprocess.run(["security", "find-generic-password", "-a", os.environ["USER"], "-s", "openrouter" if backend == "openrouter" else "gemini-research", "-w"],
                     capture_output=True, text=True, check=True).stdout.strip()
lock, spent, stop = threading.Lock(), [0.0], threading.Event()
cap = float(flag("--cap", "2"))
THINK = flag("--think-level")  # gemini: thinkingConfig.thinkingLevel; Gemma 4 accepts "minimal" (no thinking tokens)


def openrouter(prompt):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": MAXTOK,
            "reasoning": {"effort": EFFORT} if EFFORT else {"enabled": True}, "usage": {"include": True}}
    if SAMPLE:
        body.update(temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5)
    if PROVIDER:
        body["provider"] = {"order": [PROVIDER], "allow_fallbacks": False}
    req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", json.dumps(body).encode(), {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(req, timeout=1800))
    ch, u = d["choices"][0], d.get("usage", {})
    return dict(answer=ch["message"].get("content") or "", reasoning=ch["message"].get("reasoning") or "", finish=ch.get("finish_reason"),
                completion_tokens=u.get("completion_tokens"), tokens=(u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0,
                cost=u.get("cost", 0.0) or 0.0, provider=d.get("provider"))


def gemini(prompt):
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0, "maxOutputTokens": MAXTOK}}
    if SAMPLE:
        body["generationConfig"].update(temperature=1.0, topP=0.95, topK=64)
    if THINK is not None:
        body["generationConfig"]["thinkingConfig"] = {"thinkingLevel": THINK}
    req = urllib.request.Request(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent", json.dumps(body).encode(), {"x-goog-api-key": KEY, "Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(req, timeout=1800))
    c, u = d["candidates"][0], d.get("usageMetadata", {})
    text = "".join(p.get("text", "") for p in c.get("content", {}).get("parts", []) if not p.get("thought"))
    return dict(answer=text, reasoning="", finish={"MAX_TOKENS": "length", "STOP": "stop"}.get(c.get("finishReason"), c.get("finishReason")),
                completion_tokens=u.get("candidatesTokenCount"), tokens=u.get("thoughtsTokenCount") or 0, cost=0.0, provider="gemini-api")


def ask(k, prompt, log):
    err = ""
    for attempt in range(7):
        with lock:
            if stop.is_set() or spent[0] > cap:
                return
        try:
            r = (openrouter if backend == "openrouter" else gemini)(prompt)
            with lock:
                spent[0] += r["cost"]
                log.write(json.dumps(dict(id=k, **r, **({"resampled": True} if SAMPLE else {}))) + "\n"); log.flush()
            return
        except urllib.error.HTTPError as e:
            err = f"{e.code} {e.read()[:200]!r}"
            if e.code == 402:
                stop.set(); print(f"OUT OF CREDIT at {k}: {err}", flush=True)
                return
        except Exception as e:  # timeouts and transient errors
            err = str(e)
        time.sleep(min(5 * 2 ** attempt, 300))
    print(f"gave up on {k}: {err}", flush=True)


def main():
    prompts = {}
    for spec in [a for a in args[3:] if "=" in a]:
        name, path = spec.split("=")
        prompts.update({f"{name}:{k}": q for k, q in enumerate(json.load(open(path))) if q["task"] < int(flag("--tasks", 10**9))})
    done = {}
    if os.path.exists(out):
        for line in open(out):
            r = json.loads(line); done[r["id"]] = r
    only = set(json.load(open(flag("--only")))) if "--only" in args else set(prompts)
    if SAMPLE:
        keys = [k for k in prompts if k in only and k in done and done[k].get("finish") == "length" and not done[k].get("resampled")]
    else:
        keys = [k for k in prompts if k in only and k not in done]
    keys.sort(key=lambda k: (prompts[k]["task"], k))
    print(f"{backend} {model}: {len(keys)} prompts to run, {len(done)} already in {out}; cap ${cap}", flush=True)
    t0 = time.time()
    with open(out, "a") as log, cf.ThreadPoolExecutor(int(flag("--workers", "24"))) as ex:
        list(ex.map(lambda k: ask(k, prompts[k]["prompt"], log), keys))
    print(f"done in {time.time() - t0:.0f} s; spent ${spent[0]:.3f} in this call{'; STOPPED at the cap' if spent[0] > cap else ''}", flush=True)


if __name__ == "__main__":
    main()
