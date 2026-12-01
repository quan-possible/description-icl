#!/bin/zsh
# ask.sh K: send prompt K of $PROMPTS (default ../haiku/prompts.json) (index = cell * 200 + task) to $MODEL (default gpt-6-sol) through
# Codex with reasoning effort $EFFORT (default none), as ../agent-check/ask.sh does; reply in $OUT/K.txt (default replies-MODEL-EFFORT).
#
# The call is a bare model call: an empty Codex home (tmp/codex-bare, holding only a link to the sign-in file), so neither
# the user's AGENTS.md nor config.toml loads, and every tool that could run code is off. Before 4 November 2026 this
# harness used the user's Codex home with its shell on, and Sol ran Python or awk in about 8% of replies
# (`../tool_use.py` counts them per run).
set -u
cd "$(dirname "$0")"
k=$1; m=${MODEL:-gpt-6-sol}; e=${EFFORT:-none}; d=${OUT:-replies-$m-$e}; p=${PROMPTS:-../haiku/prompts.json}
ch=../../../tmp/codex-bare
mkdir -p $d $ch
[ -e $ch/auth.json ] || ln -s ~/.codex/auth.json $ch/auth.json
[ -e $ch/config.toml ] || : > $ch/config.toml
[ -s $d/$k.txt ] && exit 0
off=(); for f in shell_tool unified_exec code_mode_host code_mode_interrupt apps browser_use browser_use_external computer_use \
  plugins image_generation multi_agent multi_agent_v2 goals sleep_tool tool_suggest memories chronicle; do off+=(--disable $f); done
python3 -c "import json; print(json.load(open('$p'))[$k]['prompt'], end='')" \
 | CODEX_HOME=$ch codex exec -m $m -s read-only --ephemeral --skip-git-repo-check -C /tmp $off \
     -c model_reasoning_effort="\"$e\"" -c project_doc_max_bytes=0 -c web_search='"disabled"' -c 'notify=[]' \
     --json -o $d/$k.txt - > $d/$k.jsonl 2>&1
