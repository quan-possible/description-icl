#!/bin/zsh
# run-bare.sh EFFORT [MODEL NAME [TASKS]]: a Codex model with the tool-free setup on every prompt set: the main
# experiment, both arms of the unreliable design, and the new cells of ../extension. Default GPT-6 Sol (ask-bare.sh,
# folders named sol); another model, such as `run-bare.sh high gpt-6.1-terra terra`, goes through
# ../screen/ask-openai.sh, the same bare call with the model entry renamed. Replies go to folders ending in
# -notools. TASKS keeps the tasks below it (a small batch; the full run continues it). A call that fails leaves no
# reply, so each set repeats, 15 minutes apart, until complete. P sets how many calls run at once (default 8).
cd "$(dirname "$0")"; H=$PWD; L=$H/..; e=$1; m=${2:-gpt-6-sol}; s=${3:-sol}; T=${4:-200}
ask=$H/ask-bare.sh; [ $m = gpt-6-sol ] || ask=$L/screen/ask-openai.sh
go() {  # go PROMPTS OUT
  ids=($(python3 -c "import json; print(*[k for k, q in enumerate(json.load(open('$1'))) if q['task'] < $T])"))
  for pass in $(seq 60); do
    left=($(for k in $ids; do [ -s $2/$k.txt ] || echo $k; done))
    echo "$2 pass $pass: ${#left} left $(date)"
    [ ${#left} = 0 ] && return
    [ $pass = 1 ] || sleep 900
    print -l $left | MODEL=$m EFFORT=$e PROMPTS=$1 OUT=$2 xargs -P ${P:-8} -n 1 $ask
  done
}
go $L/haiku/prompts.json $H/replies-$m-$e-notools
go $L/stated-fallback/prompts.json $L/stated-fallback/replies-$s-$e-notools
go $L/stated-matched/prompts.json $L/stated-matched/replies-$s-$e-notools
go $L/extension/prompts.json $L/extension/replies-$s-$e-notools
echo "done $m $e $(date)"
