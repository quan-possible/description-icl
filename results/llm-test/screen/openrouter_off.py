"""openrouter_off.py MODEL OUTDIR [--workers W] [--provider NAME]: send the prompts listed in pilot_prompts.txt
(indices into ../haiku/prompts.json) to an open-weight MODEL served through OpenRouter, with reasoning switched off
({"reasoning": {"enabled": false}}), temperature 0, one user message. Each reply is saved as OUTDIR/K.json in
gemini_off.py's form: thoughts counts the reply's reasoning tokens (1 if the provider returns reasoning text but no
count), output_tokens all tokens generated, so a reply of more than a few tokens shows reasoning a provider did not
report. Also saved: the provider that answered and the cost. A model that refuses the switch (HTTP 400) is not run.
The key is read from the macOS Keychain item "openrouter"."""
import concurrent.futures as cf, json, pathlib, subprocess, sys, time, urllib.error, urllib.request

H = pathlib.Path(__file__).resolve().parent
P = json.load(open(H.parent / "haiku/prompts.json"))
KEY = subprocess.run(["security", "find-generic-password", "-s", "openrouter", "-w"], capture_output=True, text=True, check=True).stdout.strip()
flag = lambda f, d=None: sys.argv[sys.argv.index(f) + 1] if f in sys.argv else d
model, out = sys.argv[1], pathlib.Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)


def ask(k):
    path = out / f"{k}.json"
    if path.exists():
        return
    body = {"model": model, "messages": [{"role": "user", "content": P[k]["prompt"]}], "temperature": 0, "max_tokens": 256,
            "reasoning": {"enabled": False}, "usage": {"include": True}}
    if flag("--provider"):
        body["provider"] = {"order": [flag("--provider")], "allow_fallbacks": False}
    for attempt in range(9):
        try:
            req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", json.dumps(body).encode(),
                                         {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
            d = json.load(urllib.request.urlopen(req, timeout=300))
            ch, u = d["choices"][0], d.get("usage", {})
            msg = ch["message"]
            thoughts = (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or (1 if msg.get("reasoning") else 0)
            json.dump({"answer": msg.get("content") or "", "finish": ch.get("finish_reason"), "thoughts": thoughts,
                       "output_tokens": u.get("completion_tokens"), "provider": d.get("provider"), "cost": u.get("cost", 0)}, open(path, "w"))
            return
        except urllib.error.HTTPError as e:
            err = f"{e.code} {e.read()[:200]!r}"
            if e.code in (400, 402, 403, 404):
                break
        except Exception as e:  # timeouts, a reply without choices
            err = str(e)[:200]
        time.sleep(min(4 * 2 ** attempt, 90))
    print(f"gave up on {k}: {err}", flush=True)


with cf.ThreadPoolExecutor(int(flag("--workers", "2"))) as ex:
    list(ex.map(ask, [int(x) for x in open(H / "pilot_prompts.txt").read().split()]))
r = [json.load(open(p)) for p in out.glob("*.json")]
print(model, len(r), "replies; providers", sorted({x["provider"] for x in r}), "; most output tokens", max((x["output_tokens"] or 0 for x in r), default=0),
      "; cost $%.4f" % sum(x["cost"] or 0 for x in r), flush=True)
