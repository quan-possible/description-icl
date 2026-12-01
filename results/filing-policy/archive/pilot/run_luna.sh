#!/bin/zsh
# run_luna.sh: the pilot (prompts.json) on GPT-6 Luna through the Codex CLI on the subscription, without reasoning and at
# medium effort (at low effort it reasoned in none of three test prompts; at medium, in two of three).
cd "$(dirname "$0")"; F=$PWD; S=../llm-test/sol-check/ask.sh
n=$(python3 -c "import json; print(len(json.load(open('prompts.json'))))")
seq 0 $((n-1)) | PROMPTS=$F/prompts.json OUT=$F/replies-luna-none MODEL=gpt-6-luna EFFORT=none xargs -P 10 -n 1 $S &
seq 0 $((n-1)) | PROMPTS=$F/prompts.json OUT=$F/replies-luna-medium MODEL=gpt-6-luna EFFORT=medium xargs -P 10 -n 1 $S &
wait
echo "done $(date)"
