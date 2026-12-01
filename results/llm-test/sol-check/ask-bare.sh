#!/bin/zsh
# ask-bare.sh K: as ask.sh, but a bare model call. ask.sh left Codex's own agent prompt (about 9,000 tokens) and its
# code tool in place: the tool failed closed, yet GPT-6 Sol called it in 12 to 15% of replies (found 19 Nov 2026).
# Here the model entry Codex uses for $MODEL is replaced by gpt-6-sol-bare.json (no shell or code tool, no agent
# prompt, no multi-agent tools; instructions "You are a helpful assistant."), and Codex's remaining tools, skill list
# and context blocks are switched off, so the request carries no tools and only that instruction and the prompt
# (27 input tokens for "Hi"). Reply in $OUT/K.txt, log in $OUT/K.jsonl.
set -u
cd "$(dirname "$0")"; H=$PWD
k=$1; m=${MODEL:-gpt-6-sol}; e=${EFFORT:-none}; d=${OUT:-replies-$m-$e-notools}; p=${PROMPTS:-../haiku/prompts.json}
ch=$H/../../../tmp/codex-bare
mkdir -p $d $ch
[ -e $ch/auth.json ] || ln -s ~/.codex/auth.json $ch/auth.json
[ -e $ch/config.toml ] || : > $ch/config.toml
[ -s $d/$k.txt ] && exit 0
off=(); for f in shell_tool unified_exec code_mode_host code_mode_interrupt apps browser_use browser_use_external computer_use \
  plugins image_generation multi_agent multi_agent_v2 goals sleep_tool tool_suggest memories chronicle view_image \
  collaboration_modes skill_search in_app_local_automation; do off+=(--disable $f); done
python3 -c "import json; print(json.load(open('$p'))[$k]['prompt'], end='')" \
 | CODEX_HOME=$ch codex exec -m $m -s read-only --ephemeral --skip-git-repo-check -C /tmp $off \
     -c model_catalog_json="\"$H/gpt-6-sol-bare.json\"" -c model_instructions_file="\"$H/system.txt\"" \
     -c tools.experimental_request_user_input.enabled=false -c skills.include_instructions=false -c skills.bundled.enabled=false \
     -c include_environment_context=false -c include_environment_context_time=false -c include_permissions_instructions=false \
     -c include_apps_instructions=false -c include_collaboration_mode_instructions=false \
     -c model_reasoning_effort="\"$e\"" -c project_doc_max_bytes=0 -c web_search='"disabled"' -c 'notify=[]' \
     --json -o $d/$k.txt - > $d/$k.jsonl 2>&1
