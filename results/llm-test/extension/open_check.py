"""open_check.py DIR: check open_run.py's replies in DIR (MODEL-plain.jsonl, MODEL-reason.jsonl for gptoss, qwen, gemma)
against the setup we intend and against the paper's own files on the main experiment's prompts.

For each file: replies, finish reasons, tokens, the share that is a bare number, the share with reasoning text, and,
on the main experiment's prompts, how many replies equal the paper's reply to the same prompt (the paper's files:
full_/written_/control_ npz without reasoning; reason_gptoss20_4096.npz, openrouter/qwen35-think and gemma31-think
with reasoning) and both runs' distance from the Bayes answer."""
import json, pathlib, re, sys
H = pathlib.Path(__file__).resolve().parent; P = H.parent; sys.path[:0] = [str(P), str(H)]
import numpy as np
import llm_test as T, reasoning as R

T.S = 2000
t = T.make_tasks(T.MAIN)
PLAIN = {"gptoss": ("full_gptoss20.npz", "control_gptoss20.npz"), "qwen": ("written_qwen9.npz", "control_written_qwen9.npz"),
         "gemma": ("written_gemma31.npz", "control_written_gemma31.npz")}
REASON = {"gptoss": ("npz", P / "reason_gptoss20_4096.npz"), "qwen": ("openrouter", P / "openrouter/qwen35-think"),
          "gemma": ("openrouter", P / "openrouter/gemma31-think")}
BARE = re.compile(r"\d{3}(\.\d+)?")
MARK = {"gptoss": "<|channel|>final<|message|>", "qwen": "</think>", "qwen38": "</think>", "gemma": None}  # what precedes the answer


def load(path):
    d = {}
    for line in open(path):
        r = json.loads(line)
        if r.get("finish") != "error":  # a provider's refusal is not a reply; the earlier reply to that id stands
            d[r["id"]] = r
    return d


def answer(model, text):
    """The answer part of a reasoning reply ('' if the reasoning never ended)."""
    m = MARK[model]
    if m is None:  # Gemma 4: the thinking sits in a channel block that closes before the answer
        return re.split(r"<channel\|>|</think>|<end_of_thought>", text)[-1] if re.search(r"<channel\|>|</think>|<end_of_thought>", text) else text
    return text.split(m)[-1] if m in text else ""


def clean(s):
    return re.sub(r"<\|?[a-z_]+\|?>", "", s).strip()


def value(model, mode, r):
    if r.get("finish") == "length":  # cut off at the token limit: whatever number its text ends on is not its answer
        return np.nan
    if "mean" in r:
        return r["mean"]
    a = clean(r["answer"]) if "answer" in r else clean(answer(model, r["text"])) if mode.startswith("reason") else r["text"]
    v = T.read_number(a)  # api_run.py records hold the answer apart from the reasoning; open_run.py's hold the raw text
    # an answer that is one bare number outside 100 to 999 (gpt-oss-20b: "1023") was given, and is scored as given
    return float(a) if np.isnan(v) and mode.startswith("reason") and re.fullmatch(r"\d+(\.\d+)?", a.strip()) else v


def paper(model, mode):
    """{(cell, task): the paper's prediction} on the main experiment's prompts."""
    out = {}
    if mode == "reason":
        pred, _ = R.load(*REASON[model])
        return {(k, i): pred[k, i] for k in range(pred.shape[0]) for i in range(pred.shape[1])}
    full, ctrl = (np.load(P / f)["mean"] for f in PLAIN[model])
    for k, (cond, n) in enumerate(T.REASON_CELLS):
        if n not in T.NS:
            continue
        src, ci = (ctrl, T.CONTROL.index(cond)) if len(cond) > 4 else (full, T.CONDITIONS.index(cond))
        for i in range(T.REASON_TASKS):
            out[k, i] = src[ci, i, T.NS.index(n)]
    return out


def main(d):
    for model in ("gptoss", "qwen", "gemma"):
        for mode in ("plain", "reason"):
            f = pathlib.Path(d) / f"{model}-{mode}.jsonl"
            if not f.exists():
                continue
            rs = load(f); vals = {k: value(model, mode, r) for k, r in rs.items()}
            print(f"\n== {model} {mode}: {len(rs)} replies; finish {dict(zip(*np.unique([r['finish'] for r in rs.values()], return_counts=True)))}; "
                  f"no number {sum(np.isnan(v) for v in vals.values())}; resampled {sum(bool(r.get('resampled')) for r in rs.values())}")
            if mode == "reason":
                tk = np.array([r["tokens"] for r in rs.values()])
                bare = np.mean([bool(BARE.fullmatch(clean(answer(model, r["text"])))) for r in rs.values()])
                print(f"   tokens mean {tk.mean():.0f} median {np.median(tk):.0f} max {tk.max()}; answer is a bare number {bare:.3f}; "
                      f"reasoning text before the answer {np.mean([len(r['text']) > len(answer(model, r['text'])) + 20 for r in rs.values()]):.3f}")
            elif "text" in next(iter(rs.values())):
                print(f"   reply is a bare number {np.mean([bool(BARE.fullmatch(r['text'].strip())) for r in rs.values()]):.3f}; examples {[r['text'] for r in list(rs.values())[:4]]}")
            else:
                print(f"   probability on number tokens: mean {np.mean([r['mass'] for r in rs.values()]):.3f}, below 0.5 in {np.mean([r['mass'] < 0.5 for r in rs.values()]):.3f}")
            old = paper(model, mode); prompts = json.load(open(P / "haiku/prompts.json"))
            a, b, by = [], [], []
            for k, v in vals.items():
                name, j = k.split(":")
                if name != "main":
                    continue
                q = prompts[int(j)]; o = old.get((q["cell"], q["task"]), np.nan)
                if np.isfinite(o):
                    cond, n = T.REASON_CELLS[q["cell"]]
                    a.append(v); b.append(o); by.append(T.ideal_mean({kk: vv[q["task"]: q["task"] + 1] for kk, vv in t.items()}, cond, n, cond[3] or 1.0)[0])
            a, b, by = map(np.array, (a, b, by)); ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum():
                diff = np.abs(a - b)[ok]
                print(f"   main-experiment prompts shared with the paper's run: {ok.sum()}; same reply (within 0.5) {np.mean(diff <= 0.5):.3f}, within 2 {np.mean(diff <= 2):.3f}, "
                      f"median gap {np.median(diff):.2f}; RMS distance from the Bayes answer: here {np.sqrt(np.mean((a - by)[ok] ** 2)):.2f}, paper {np.sqrt(np.mean((b - by)[ok] ** 2)):.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
