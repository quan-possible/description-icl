"""gemini_off.py MODEL OUTDIR CONFIG [--workers W]: send the prompts listed in pilot_prompts.txt (indices into
../haiku/prompts.json) to a Gemini API MODEL with the thinking setting CONFIG (JSON, e.g. '{"thinkingBudget":0}'),
temperature 0. Each reply is saved as OUTDIR/K.json with its token counts (thoughts: the reply's thought tokens, None
when the API reports none). The key is read from the macOS Keychain item "gemini-research"."""
import concurrent.futures as cf, json, os, pathlib, subprocess, sys, time, urllib.error, urllib.request

H = pathlib.Path(__file__).resolve().parent
P = json.load(open(H.parent / "haiku/prompts.json"))
KEY = subprocess.run(["security", "find-generic-password", "-a", os.environ["USER"], "-s", "gemini-research", "-w"],
                     capture_output=True, text=True, check=True).stdout.strip()
model, out, cfg = sys.argv[1], pathlib.Path(sys.argv[2]), json.loads(sys.argv[3])
workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 4
out.mkdir(parents=True, exist_ok=True)


def ask(k):
    path = out / f"{k}.json"
    if path.exists():
        return
    body = {"contents": [{"role": "user", "parts": [{"text": P[k]["prompt"]}]}],
            "generationConfig": {"temperature": 0, "maxOutputTokens": 4096, "thinkingConfig": cfg}}
    for attempt in range(7):
        try:
            req = urllib.request.Request(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                                         json.dumps(body).encode(), {"x-goog-api-key": KEY, "Content-Type": "application/json"})
            d = json.load(urllib.request.urlopen(req, timeout=300))
            c, u = d["candidates"][0], d.get("usageMetadata", {})
            text = "".join(p.get("text", "") for p in c.get("content", {}).get("parts", []) if not p.get("thought"))
            json.dump({"answer": text, "finish": c.get("finishReason"), "thoughts": u.get("thoughtsTokenCount"),
                       "output_tokens": u.get("candidatesTokenCount")}, open(path, "w"))
            return
        except urllib.error.HTTPError as e:
            err = f"{e.code} {e.read()[:160]!r}"
            if e.code in (400, 402, 403, 404):
                break
        except Exception as e:
            err = str(e)
        time.sleep(min(4 * 2 ** attempt, 120))
    print(f"gave up on {k}: {err}", flush=True)


with cf.ThreadPoolExecutor(workers) as ex:
    list(ex.map(ask, [int(x) for x in open(H / "pilot_prompts.txt").read().split()]))
print(model, len(list(out.glob("*.json"))), "replies", flush=True)
