#!/bin/zsh
# run.sh [parallel]: the specificity control on the first 200 tasks at n = 1, 2, 4 (cells 13-15, stated sd 10; 25-27,
# stated sd 60), reasoning none and low; ask.sh skips prompts already answered, so a rerun fills gaps.
cd "$(dirname "$0")"
for e in none low; do
  for c in 13 14 15 25 26 27; do seq $((c * 200)) $((c * 200 + 199)); done | EFFORT=$e xargs -P ${1:-60} -n 1 ./ask.sh
  echo "done $e: $(ls replies-gpt-6-sol-$e/*.txt | wc -l) replies $(date)"
done
