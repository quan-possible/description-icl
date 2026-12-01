# olmo_replies.py [answers.json [replies-dir]]: write a thinking model's answers as replies-dir/K.txt for analyze.py,
# taking the last \boxed{} number when the answer has one and its last number otherwise (Qwen3 4B ends unboxed answers
# with "**Answer:** 283"; Olmo's unboxed answers are the number alone).
import json, os, re, sys

src = sys.argv[1] if len(sys.argv) > 1 else "olmo-full.json"
d = sys.argv[2] if len(sys.argv) > 2 else "replies-olmo-3-7b-think"
os.makedirs(d, exist_ok=True)
NUM = r"-?[\d,]*\.?\d+"
for k, (a, _) in json.load(open(src)).items():
    n = re.findall(rf"boxed\{{\s*({NUM})", a) or re.findall(NUM, a)
    if n:
        open(f"{d}/{k}.txt", "w").write(n[-1].replace(",", ""))
