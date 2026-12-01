# mmlu_score.py [dir [prompts]]: accuracy on mmlu-prompts.json with a 95% Wilson interval, plus reasoning tokens, tool use and
# replies that are not a single letter (scored wrong). Compare: gpt-oss-20b MMLU 80.4 / 84.0 / 85.3 at low / medium /
# high effort (model card, arXiv:2508.10925, Table 3).
import json, math, re, sys

d = sys.argv[1] if len(sys.argv) > 1 else "mmlu-gpt-6-sol-none"
p = json.load(open(sys.argv[2] if len(sys.argv) > 2 else "mmlu-prompts.json"))
ok = n = rt = tools = bad = 0
for k, q in enumerate(p):
    try:  # Codex (ask.sh): K.txt and K.jsonl; Claude Code (../haiku/ask.sh): K.json
        a = open(f"{d}/{k}.txt").read()
        j = open(f"{d}/{k}.jsonl").read()
        rt += sum(int(x) for x in re.findall(r'"reasoning_output_tokens":(\d+)', j)[-1:])
    except FileNotFoundError:
        try:
            r = json.load(open(f"{d}/{k}.json"))
        except FileNotFoundError:
            continue
        a, j = r["result"], ""
        rt += r["usage"]["output_tokens_details"]["thinking_tokens"]
    a = a.strip().rstrip(".").strip("*")
    tools += '"command_execution"' in j
    bad += a not in "ABCDEFGHIJ" or len(a) != 1
    n += 1; ok += a == q["answer"]
s, z = ok / n, 1.96
lo = (s + z*z/(2*n) - z*math.sqrt(s*(1-s)/n + z*z/(4*n*n))) / (1 + z*z/n)
hi = (s + z*z/(2*n) + z*math.sqrt(s*(1-s)/n + z*z/(4*n*n))) / (1 + z*z/n)
print(f"{d}: {ok}/{n} = {100*s:.1f}% [{100*lo:.1f}, {100*hi:.1f}]; reasoning tokens {rt}; "
      f"tool use {tools}; not a letter {bad}")
