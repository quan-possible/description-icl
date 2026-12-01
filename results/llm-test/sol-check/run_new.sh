#!/bin/zsh
# run_new.sh ASK PROMPTS OUT [TASKS]: every prompt of PROMPTS whose task is below TASKS (default 200) through ASK, one
# of ask-bare.sh (GPT-6 Sol), ../screen/ask-openai.sh (another Codex model) or ../haiku/ask.sh (a Claude model), with
# MODEL, EFFORT, CLAUDE_BIN and MAX_THINKING_TOKENS taken from the environment. Replies in OUT (K.txt for Codex, K.json
# for Claude). A call that fails leaves no reply, so the run repeats, 15 minutes apart, until every prompt has one.
# P sets how many calls run at once (default 8). Used for the wording and message-sorting runs of 30 Nov 2026.
set -u
a=$1 p=$2 d=$3 T=${4:-200}
x=txt; [[ $a == *haiku/ask.sh ]] && x=json
ids=($(python3 -c "import json; print(*[k for k, q in enumerate(json.load(open('$p'))) if q['task'] < $T])"))
mkdir -p $d
for pass in $(seq 60); do
  left=($(for k in $ids; do [ -s $d/$k.$x ] || echo $k; done))
  echo "$d pass $pass: ${#left} of ${#ids} left $(date)"
  [ ${#left} = 0 ] && break
  [ $pass = 1 ] || sleep 900
  print -l $left | PROMPTS=$p OUT=$d xargs -P ${P:-8} -n 1 $a
done
echo "done $d $(date)"
