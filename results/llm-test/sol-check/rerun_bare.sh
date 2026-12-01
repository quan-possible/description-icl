#!/bin/zsh
# rerun_bare.sh: the paper's GPT-6 Sol runs again through the bare harness (ask.sh since 4 November 2026: no shell, no
# user AGENTS.md), after the filing-policy run finishes, since both draw on the same Codex rate limit. The earlier runs
# gave Sol a shell (../tool_use.py). Order: the stated-fallback run at low effort (1,200 prompts), then the main runs
# without reasoning and at low effort (7,800 each). New folders end in -bare; the old ones stay as the record. A call
# that hits the rate limit leaves no reply, so each run repeats, 15 minutes apart, until every prompt has one. 20 calls
# at a time per run (Pro account).
cd "$(dirname "$0")"; S=$PWD/ask.sh
until grep -q "^done" ../../filing-policy/run.log; do sleep 300; done
echo "filing run done, starting $(date)"
go() {  # go PROMPTS OUT EFFORT
  n=$(python3 -c "import json; print(len(json.load(open('$1'))))")
  for pass in $(seq 200); do
    left=($(for k in $(seq 0 $((n-1))); do [ -s $2/$k.txt ] || echo $k; done))
    echo "$2 pass $pass: ${#left} left $(date)"
    [ ${#left} = 0 ] && return
    [ $pass = 1 ] || sleep 900
    print -l $left | PROMPTS=$1 OUT=$2 EFFORT=$3 xargs -P 20 -n 1 $S
  done
}
go $PWD/../stated-fallback/prompts.json $PWD/../stated-fallback/replies-sol-low-bare low
go $PWD/../haiku/prompts.json $PWD/replies-gpt-6-sol-none-bare none &
go $PWD/../haiku/prompts.json $PWD/replies-gpt-6-sol-low-bare low &
wait
echo "done $(date)"
