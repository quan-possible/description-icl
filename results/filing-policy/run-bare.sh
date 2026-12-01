#!/bin/zsh
# run-bare.sh: prompts.json on GPT-6 Sol with the tool-free setup (../llm-test/sol-check/ask-bare.sh), without reasoning
# and at high effort, into replies-sol-none-notools and replies-sol-high-notools. The 4 November runs (run.sh) used
# ask.sh, which still offered a code tool: 2,214 of 3,800 replies without reasoning and 1,652 at low effort tried to
# call it (found 20 Nov 2026). A failed call leaves no reply, so each setting repeats until complete. P: calls at once.
cd "$(dirname "$0")"; F=$PWD; S=$F/../llm-test/sol-check/ask-bare.sh
n=$(python3 -c "import json; print(len(json.load(open('prompts.json'))))")
for e in none high; do
  d=$F/replies-sol-$e-notools; mkdir -p $d
  for pass in $(seq 20); do
    left=($(for k in $(seq 0 $((n-1))); do [ -s $d/$k.txt ] || echo $k; done))
    echo "$d pass $pass: ${#left} left $(date)"
    [ ${#left} = 0 ] && break
    [ $pass = 1 ] || sleep 600
    print -l $left | EFFORT=$e PROMPTS=$F/prompts.json OUT=$d xargs -P ${P:-8} -n 1 $S
  done
done
echo "done $(date)"
