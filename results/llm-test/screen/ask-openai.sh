#!/bin/zsh
# ask-openai.sh K: ../sol-check/ask-bare.sh for any Codex model: a bare call (no tools, no agent prompt, the
# instruction "You are a helpful assistant."), with ../sol-check/gpt-6-sol-bare.json's model entry renamed to $MODEL.
# EFFORT (default none) is the reasoning effort; reply in $OUT/K.txt, log with token counts in $OUT/K.jsonl.
set -u
cd "$(dirname "$0")"; H=$PWD; B=$H/../sol-check
k=$1; m=${MODEL:?}; e=${EFFORT:-none}; d=${OUT:-replies-$m-$e}; p=${PROMPTS:-../haiku/prompts.json}
ch=$H/../../../tmp/codex-bare
mkdir -p $d $ch
[ -e $ch/auth.json ] || ln -s ~/.codex/auth.json $ch/auth.json
[ -e $ch/config.toml ] || : > $ch/config.toml
[ -s $d/$k.txt ] && exit 0
cat=$ch/$m-bare.json
[ -s $cat ] || python3 -c "import json; d=json.load(open('$B/gpt-6-sol-bare.json')); d['models'][0].update(slug='$m', display_name='$m'); json.dump(d, open('$cat','w'))"
off=(); for f in shell_tool unified_exec code_mode_host code_mode_interrupt apps browser_use browser_use_external computer_use \
  plugins image_generation multi_agent multi_agent_v2 goals sleep_tool tool_suggest memories chronicle view_image \
  collaboration_modes skill_search in_app_local_automation; do off+=(--disable $f); done
python3 -c "import json; print(json.load(open('$p'))[$k]['prompt'], end='')" \
 | CODEX_HOME=$ch codex exec -m $m -s read-only --ephemeral --skip-git-repo-check -C /tmp $off \
     -c model_catalog_json="\"$cat\"" -c model_instructions_file="\"$B/system.txt\"" \
     -c tools.experimental_request_user_input.enabled=false -c skills.include_instructions=false -c skills.bundled.enabled=false \
     -c include_environment_context=false -c include_environment_context_time=false -c include_permissions_instructions=false \
     -c include_apps_instructions=false -c include_collaboration_mode_instructions=false \
     -c model_reasoning_effort="\"$e\"" -c project_doc_max_bytes=0 -c web_search='"disabled"' -c 'notify=[]' \
     --json -o $d/$k.txt - > $d/$k.jsonl 2>&1
