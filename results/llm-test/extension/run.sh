#!/bin/zsh
# run.sh opus|sol|haiku: prompts.json (make_prompts.py) on the subscriptions. opus: Claude Opus 4.6 at high effort
# without reasoning (MAX_THINKING_TOKENS=0) and then with it; sol: GPT-6 Sol at low effort and with reasoning off;
# haiku: Claude Haiku 5.5 at high effort, once ../haiku/run-high.sh (tmux session llm-haiku-high, same account) is
# done. Settings as in the main experiment (../haiku/ask.sh, ../sol-check/ask.sh). A call that fails leaves no
# reply, so each run repeats, 15 minutes apart, until every prompt has one. P sets how many calls run at once.
cd "$(dirname "$0")"; F=$PWD
go() {  # go ASK OUT EXT PARALLEL
  n=$(python3 -c "import json; print(len(json.load(open('$F/prompts.json'))))")
  for pass in $(seq 60); do
    left=($(for k in $(seq 0 $((n-1))); do [ -s $2/$k.$3 ] || echo $k; done))
    echo "$2 pass $pass: ${#left} left $(date)"
    [ ${#left} = 0 ] && return
    [ $pass = 1 ] || sleep 900
    print -l $left | PROMPTS=$F/prompts.json OUT=$2 xargs -P $4 -n 1 $1
  done
}
export CLAUDE_BIN=${CLAUDE_BIN:-claude-aclmr}
case $1 in
  opus) export MODEL=claude-opus-4-6 EFFORT=high
        MAX_THINKING_TOKENS=0 go ../haiku/ask.sh $F/replies-opus46-none json ${P:-6}
        go ../haiku/ask.sh $F/replies-opus46-high json ${P:-4} ;;
  sol)  EFFORT=low go ../sol-check/ask.sh $F/replies-sol-low txt ${P:-12}
        EFFORT=none go ../sol-check/ask.sh $F/replies-sol-none txt ${P:-12} ;;
  haiku) while tmux has-session -t llm-haiku-high 2>/dev/null; do sleep 60; done
        EFFORT=high go ../haiku/ask.sh $F/replies-haiku-high json ${P:-16} ;;
esac
echo "done $1 $(date)"
