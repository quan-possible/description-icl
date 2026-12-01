#!/bin/zsh
# run_paraphrase.sh [first last] [parallel]: paraphrase-prompts.json (paraphrase_prompts.py) to GPT-6 Sol at reasoning
# low, 20 at a time by default (two other Sol runs use 80 slots); ask.sh skips answered prompts. Log: run-paraphrase.log.
cd "$(dirname "$0")"
seq ${1:-0} ${2:-5399} | PROMPTS=paraphrase-prompts.json OUT=replies-gpt-6-sol-low-paraphrase EFFORT=low xargs -P ${3:-20} -n 1 ./ask.sh
echo "done: $(ls replies-gpt-6-sol-low-paraphrase/*.txt | wc -l) replies $(date)"
