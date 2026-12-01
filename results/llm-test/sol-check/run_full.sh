#!/bin/zsh
# run_full.sh EFFORT [parallel]: every prompt of ../haiku/prompts.json (the 200-task reasoning set: the no-description
# curve, every description condition, the control) to GPT-6 Sol at reasoning EFFORT; ask.sh skips prompts already
# answered, so a rerun fills gaps. Log: run-full-EFFORT.log.
cd "$(dirname "$0")"
n=$(python3 -c "import json; print(len(json.load(open('../haiku/prompts.json'))))")
seq 0 $((n - 1)) | EFFORT=$1 xargs -P ${2:-40} -n 1 ./ask.sh
echo "done $1: $(ls replies-gpt-6-sol-$1/*.txt | wc -l) replies $(date)"
