"""gemini.py MODEL OUTDIR [--first N | --only i,j,...] [--workers W] [--sample]: send the 200-task reasoning set (../haiku/prompts.json) to a Gemini
API MODEL (e.g. gemma-4-31b-it, which thinks by default), temperature 0, up to 24,576 output tokens, one user message per
prompt (--sample: the Gemma 4 model card's sampling, temperature 1.0, top_p 0.95, top_k 64, for resampling replies
cut off at the token limit). Each reply is saved as OUTDIR/K.json in run.py's format, so reasoning.py reads it as an "openrouter" run; prompts
already answered are skipped. Stops on HTTP 402 (prepaid credit gone) and writes OUTDIR/OUT_OF_CREDIT.
The key is read from the macOS Keychain item "gemini-research"."""
import concurrent.futures as cf, json, os, subprocess, sys, threading, time, urllib.error, urllib.request

PROMPTS = json.load(open(os.path.join(os.path.dirname(__file__), "..", "haiku", "prompts.json")))
KEY = subprocess.run(["security", "find-generic-password", "-a", os.environ["USER"], "-s", "gemini-research", "-w"],
                     capture_output=True, text=True, check=True).stdout.strip()
stop = threading.Event()
SAMPLE = "--sample" in sys.argv


def ask(model, k, out):
    path = f"{out}/{k}.json"
    if os.path.exists(path) or stop.is_set():
        return
    body = {"contents": [{"role": "user", "parts": [{"text": PROMPTS[k]["prompt"]}]}],
            "generationConfig": {"temperature": 0, "maxOutputTokens": 24576}}
    if SAMPLE:
        body["generationConfig"].update(temperature=1.0, topP=0.95, topK=64)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    err = ""
    for attempt in range(8):
        try:
            req = urllib.request.Request(url, json.dumps(body).encode(), {"x-goog-api-key": KEY, "Content-Type": "application/json"})
            d = json.load(urllib.request.urlopen(req, timeout=900))
            c, u = d["candidates"][0], d.get("usageMetadata", {})
            text = "".join(p.get("text", "") for p in c.get("content", {}).get("parts", []) if not p.get("thought"))
            fr = {"MAX_TOKENS": "length", "STOP": "stop"}.get(c.get("finishReason"), c.get("finishReason"))
            rec = {"answer": text, "finish_reason": fr, "completion_tokens": u.get("candidatesTokenCount"),
                   "reasoning_tokens": u.get("thoughtsTokenCount"), "cost": 0.0, "provider": "gemini-api"}
            json.dump(rec, open(path, "w"))
            return
        except urllib.error.HTTPError as e:
            err = f"{e.code} {e.read()[:200]!r}"
            if e.code == 402:
                stop.set()
                open(f"{out}/OUT_OF_CREDIT", "w").write(time.ctime())
                print(f"OUT OF CREDIT at prompt {k}", flush=True)
                return
        except Exception as e:  # timeouts and transient errors
            err = str(e)
        time.sleep(min(5 * 2 ** attempt, 300))
    print(f"gave up on {k}: {err}", flush=True)


def main():
    model, out = sys.argv[1], sys.argv[2]
    arg = lambda f, d: sys.argv[sys.argv.index(f) + 1] if f in sys.argv else d
    keys = range(int(arg("--first", str(len(PROMPTS)))))
    if "--only" in sys.argv:
        keys = [int(x) for x in arg("--only", "").split(",")]
    os.makedirs(out, exist_ok=True)
    with cf.ThreadPoolExecutor(int(arg("--workers", "32"))) as ex:
        list(ex.map(lambda k: ask(model, k, out), keys))
    done = [json.load(open(f"{out}/{f}")) for f in os.listdir(out) if f.endswith(".json")]
    print(f"{model}: {len(done)} replies, {sum(r['finish_reason'] == 'length' for r in done)} cut off at the token limit",
          flush=True)


if __name__ == "__main__":
    main()
