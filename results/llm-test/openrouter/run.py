"""run.py MODEL OUTDIR [--only i,j,...] [--first N] [--workers W] [--cap USD] [--provider NAME] [--max-tokens N] [--sample]: send the 200-task reasoning set
(../haiku/prompts.json, index = cell * 200 + task) to an OpenRouter MODEL with reasoning on, temperature 0, up to
32,768 new tokens, one user message per prompt (no system prompt, as in the local vLLM runs). Each reply is saved as
OUTDIR/K.json: {"answer", "reasoning_tokens", "completion_tokens", "finish_reason", "cost"}; prompts already
answered are skipped, so a rerun fills gaps. Stops sending once the summed cost passes --cap (default 14 USD).
The key is read from the macOS Keychain item "openrouter"."""
import concurrent.futures as cf, json, os, subprocess, sys, threading, time, urllib.request

PROMPTS = json.load(open(os.path.join(os.path.dirname(__file__), "..", "haiku", "prompts.json")))
KEY = subprocess.run(["security", "find-generic-password", "-a", os.environ["USER"], "-s", "openrouter", "-w"],
                     capture_output=True, text=True, check=True).stdout.strip()
lock, spent = threading.Lock(), [0.0]
MAXTOK = int(sys.argv[sys.argv.index("--max-tokens") + 1]) if "--max-tokens" in sys.argv else 32768
SAMPLE = "--sample" in sys.argv
PROVIDER = sys.argv[sys.argv.index("--provider") + 1] if "--provider" in sys.argv else None


def ask(model, k, out, cap):
    path = f"{out}/{k}.json"
    if os.path.exists(path):
        return
    with lock:
        if spent[0] > cap:
            return
    body = {"model": model, "messages": [{"role": "user", "content": PROMPTS[k]["prompt"]}], "temperature": 0,
            "max_tokens": MAXTOK, "reasoning": {"enabled": True}, "usage": {"include": True}}
    if SAMPLE:  # the model card's sampling, for resampling replies cut off at the token limit
        body.update(temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5)
    if PROVIDER:  # one provider for the whole run, no fallback (providers differ in quantization and decoding)
        body["provider"] = {"order": [PROVIDER], "allow_fallbacks": False}
    for attempt in range(6):
        try:
            req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", json.dumps(body).encode(),
                                         {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
            d = json.load(urllib.request.urlopen(req, timeout=900))
            ch, u = d["choices"][0], d.get("usage", {})
            rec = {"answer": ch["message"].get("content") or "", "finish_reason": ch.get("finish_reason"),
                   "completion_tokens": u.get("completion_tokens"),
                   "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                   "cost": u.get("cost", 0.0), "provider": d.get("provider")}
            with lock:
                spent[0] += rec["cost"] or 0.0
            json.dump(rec, open(path, "w"))
            return
        except Exception as e:  # rate limits and transient errors: back off and retry
            err = str(e)
            if "402" in err:  # out of credit: stop sending everything and leave a marker
                with lock:
                    spent[0] = float("inf")
                open(f"{out}/OUT_OF_CREDIT", "w").write(time.ctime())
                print(f"OUT OF CREDIT at prompt {k}", flush=True)
                return
            time.sleep(5 * 2 ** attempt)
    print(f"gave up on {k}: {err}", flush=True)


def main():
    model, out = sys.argv[1], sys.argv[2]
    arg = lambda f, d: sys.argv[sys.argv.index(f) + 1] if f in sys.argv else d
    keys = range(len(PROMPTS))
    if "--only" in sys.argv:
        keys = [int(x) for x in arg("--only", "").split(",")]
    elif "--first" in sys.argv:
        keys = range(int(arg("--first", "0")))
    os.makedirs(out, exist_ok=True)
    cap = float(arg("--cap", "14"))
    with cf.ThreadPoolExecutor(int(arg("--workers", "32"))) as ex:
        list(ex.map(lambda k: ask(model, k, out, cap), keys))
    done = [json.load(open(f"{out}/{f}")) for f in os.listdir(out) if f.endswith(".json")]
    print(f"{model}: {len(done)} replies, ${sum(r['cost'] or 0 for r in done):.3f} spent in total, "
          f"{sum(r['finish_reason'] == 'length' for r in done)} cut off at the token limit", flush=True)


if __name__ == "__main__":
    main()
