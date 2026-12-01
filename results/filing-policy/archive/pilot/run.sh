#!/bin/zsh
# run.sh: the property check (props.json, GPT-6 Sol without reasoning), then the pilot (prompts.json) on GPT-6 Sol
# without reasoning and at low effort, and Claude Haiku 5.5 at medium effort; the ask.sh harnesses skip answered prompts.
cd "$(dirname "$0")"; F=$PWD; S=../llm-test/sol-check/ask.sh; H=../llm-test/haiku/ask.sh
n=$(python3 -c "import json; print(len(json.load(open('prompts.json'))))"); m=$(python3 -c "import json; print(len(json.load(open('props.json'))))")
seq 0 $((m-1)) | PROMPTS=$F/props.json OUT=$F/props-sol-none EFFORT=none xargs -P 20 -n 1 $S
echo "props done $(date)"
seq 0 $((n-1)) | PROMPTS=$F/prompts.json OUT=$F/replies-sol-none EFFORT=none xargs -P 20 -n 1 $S &
seq 0 $((n-1)) | PROMPTS=$F/prompts.json OUT=$F/replies-sol-low EFFORT=low xargs -P 20 -n 1 $S &
seq 0 $((n-1)) | PROMPTS=$F/prompts.json OUT=$F/replies-haiku-medium EFFORT=medium xargs -P 8 -n 1 $H &
wait
echo "done $(date)"
