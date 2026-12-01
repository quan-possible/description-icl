#!/bin/zsh
# run.sh claude|openai|gemini|openrouter-free|openrouter: the screen's pilot. Sends the 225 prompts of pilot_prompts.txt, with reasoning off, to
# every model of that provider whose reasoning can be switched off (README.md). Replies in replies-MODEL/.
cd "$(dirname "$0")"; H=$PWD
case $1 in
 claude) for m in claude-sonnet-4-6 claude-haiku-4-5 claude-opus-4-7 claude-opus-4-8; do
           xargs -P 8 -I{} env -u CLAUDECODE -u CLAUDE_CODE_ENTRYPOINT -u CLAUDE_CODE_SSE_PORT -u ANTHROPIC_BASE_URL -u CLAUDE_AGENT_SDK_VERSION -u CLAUDE_CODE_OAUTH_TOKEN \
             MAX_THINKING_TOKENS=0 CLAUDE_BIN=${CLAUDE_BIN:-claude-aclmr2} MODEL=$m EFFORT=high OUT=$H/replies-$m RUN_CWD=$H/../../../tmp ../haiku/ask.sh {} < pilot_prompts.txt
           echo "$m: $(ls replies-$m 2>/dev/null | grep -c '\.json$') replies"; done ;;
 openai) for m in gpt-6.1-terra gpt-6-luna gpt-5.6-sol gpt-5.6-terra gpt-5.6-luna; do
           xargs -P 10 -I{} env MODEL=$m EFFORT=none OUT=$H/replies-$m ./ask-openai.sh {} < pilot_prompts.txt
           echo "$m: $(ls replies-$m 2>/dev/null | grep -c '\.txt$') replies"; done ;;
 gemini) python3 gemini_off.py gemini-3.6-flash replies-gemini-3.6-flash '{"thinkingBudget":0}'
         python3 gemini_off.py gemini-3.5-flash replies-gemini-3.5-flash '{"thinkingBudget":0}'
         python3 gemini_off.py gemini-3.5-flash-lite replies-gemini-3.5-flash-lite '{"thinkingLevel":"minimal"}'
         python3 gemini_off.py gemini-3.1-flash-lite replies-gemini-3.1-flash-lite '{"thinkingBudget":0}' ;;
 # open-weight models served through OpenRouter. free: the two with a free version (run 23 Nov). paid: one or more
 # models a lab, about 0.2 USD for all of them; needs credit on the key. A model that refuses the switch is skipped.
 openrouter-free) python3 openrouter_off.py nvidia/nemotron-3.5-lightning:free replies-nemotron-3.5-lightning
                  python3 openrouter_off.py nvidia/nemotron-3-ultra-550b-a55b:free replies-nemotron-3-ultra-550b ;;
 openrouter) for m in qwen/qwen3.5-27b qwen/qwen3.8-27b qwen/qwen3.5-397b-a17b z-ai/glm-4.7-flash z-ai/glm-5.3 \
               deepseek/deepseek-v4.1-flash deepseek/deepseek-v4-pro meta/muse-glimmer-30b meta/muse-spark-open \
               thinkingmachines/inkling-2-mini thinkingmachines/inkling-2-small mistralai/mistral-small-2603 \
               mistralai/mistral-large-4-0 moonshotai/kimi-k3 minimax/minimax-m3 tencent/hy4 \
               nvidia/nemotron-3-super-120b-a12b ibm-granite/granite-4.2-8b cohere/command-a-plus \
               xiaomi/mimo-v2.6-pro google/gemma-4-31b-it; do
               python3 openrouter_off.py $m replies-${m##*/} --workers 8; done ;;
esac
echo "DONE $1"
