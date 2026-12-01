#!/bin/bash
# vllm_speed_job.sh NAME SERVED_REPO BASE_REPO PROMPTS LIMIT MINUTES [key=value ...]: on a Colab GPU, from
# /content/work, serve SERVED_REPO (a compressed copy of BASE_REPO that fits the GPU with room for many replies at
# once) with vLLM, and answer PROMPTS through vllm_client.py with reasoning switched on by the key=value switches.
# It answers one question before any full run with reasoning: how many new tokens a second this GPU gives when
# replies are batched continuously, where open_screen.py through transformers gave about 140 (24 Nov).
# vLLM goes into its own environment so that it cannot change the packages open_screen.py uses.
# Results: /content/NAME-results.tgz with NAME.jsonl (the replies), NAME.out (the client's output) and NAME.server
# (the server's log, with its own throughput lines and the number of replies its memory holds at once).
cd /content/work
name=$1 served=$2 base=$3 prompts=$4 limit=$5 minutes=$6; shift 6
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; df -h /content | tail -1
pip install -q -U transformers uv 2>&1 | tail -1
uv venv -q /content/vl && uv pip install -q -p /content/vl/bin/python vllm 2>&1 | tail -2
/content/vl/bin/python -c 'import vllm; print("vllm", vllm.__version__)'
rm -f server.exit
( /content/vl/bin/vllm serve $served --port 8000 --served-model-name m --max-model-len $((limit + 1500)) \
    --gpu-memory-utilization 0.93 --max-num-seqs 128 > $name.server 2>&1; touch server.exit ) &
SERVED=$served PRECISION="$served through vLLM" python3 -u vllm_client.py $name.jsonl $base $prompts $limit $minutes "$@" 2>&1 | tee $name.out | grep --line-buffered -v -e Warning
pkill -f "vllm serve"; sleep 5
rm -rf ~/.cache/huggingface
tar czf /content/$name-results.tgz $(ls $name.jsonl $name.out $name.server 2>/dev/null)
echo "-- $name: $(grep -h -e 'Maximum concurrency' $name.server | tail -1 | cut -c1-120) | $(tail -1 $name.out | cut -c1-140) | $(grep -h -i -e 'error' $name.server | tail -1 | cut -c1-160)"
