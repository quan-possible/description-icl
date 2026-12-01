#!/bin/zsh
# run-high.sh: Claude Haiku 5.5 at high effort on every prompt set it ran at medium: the main experiment
# (prompts.json), both arms of the matched stated-reliability design (../stated-fallback, ../stated-matched) and the
# wording ablation (../sol-check/paraphrase-prompts.json). On the subscription, through the account wrapper
# $CLAUDE_BIN. A call that fails leaves no reply, so each set repeats, 15 minutes apart, until every prompt has one.
cd "$(dirname "$0")"; H=$PWD; L=$H/..
export CLAUDE_BIN=${CLAUDE_BIN:-claude-aclmr} EFFORT=high
go() {  # go PROMPTS OUT PARALLEL
  n=$(python3 -c "import json; print(len(json.load(open('$1'))))")
  for pass in $(seq 60); do
    left=($(for k in $(seq 0 $((n-1))); do [ -s $2/$k.json ] || echo $k; done))
    echo "$2 pass $pass: ${#left} left $(date)"
    [ ${#left} = 0 ] && return
    [ $pass = 1 ] || sleep 900
    print -l $left | PROMPTS=$1 OUT=$2 xargs -P $3 -n 1 $H/ask.sh
  done
}
go $H/prompts.json $H/replies-high ${P:-16}
go $L/stated-fallback/prompts.json $L/stated-fallback/replies-haiku-high ${P:-16}
go $L/stated-matched/prompts.json $L/stated-matched/replies-haiku-high ${P:-16}
go $L/sol-check/paraphrase-prompts.json $H/replies-high-paraphrase ${P:-16}
echo "done $(date)"
