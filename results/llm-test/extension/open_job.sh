#!/bin/bash
# open_job.sh TAG "MODELS" PLAIN_TASKS REASON_TASKS [extra open_run.py flags for the reasoning passes]: on a Colab GPU,
# from /content/work, run open_run.py for each of MODELS (gptoss, qwen, gemma) on the four prompt sets (the main
# experiment, the new cells, and the two arms of the unreliable design), first without reasoning on the stock
# environment (tasks below PLAIN_TASKS; 0 skips), then with reasoning under vLLM (tasks below REASON_TASKS; 0 skips),
# then the resampling pass for replies cut off at the token limit. Results: /content/TAG-results.tgz, repacked after
# every pass.
cd /content/work
tag=$1 models=$2 pt=$3 rt=$4; shift 4
P="main=main.json ext=ext.json fallback=fallback.json matched=matched.json"
RP=${RP:-$P}  # the prompt sets of the reasoning passes (Qwen and Gemma: without main, which is the paper's run)
repo() { case $1 in gptoss) echo openai/gpt-oss-20b;; qwen) echo Qwen/Qwen3.5-9B;; gemma) echo google/gemma-4-31B-it;; esac; }
quiet() { grep --line-buffered -v -e Warning -e Fetching -e Loading -e 'it/s\]' -e 's/it\]'; }
pack() { tar czf /content/$tag-results.tgz.tmp *.jsonl 2>/dev/null && mv /content/$tag-results.tgz.tmp /content/$tag-results.tgz; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; df -h /content | tail -1
python3 -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"
if [ "$pt" != 0 ]; then
  for m in $models; do
    mode=written b=100; [ $m = gptoss ] && mode=dist; [ $m = gemma ] && b=25
    python3 -u open_run.py $mode $(repo $m) $m-plain.jsonl $P --tasks $pt --batch $b 2>&1 | quiet; pack
  done
fi
if [ "$rt" != 0 ]; then
  pip install -q vllm 2>&1 | tail -2
  python3 -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__)"
  for m in $models; do
    python3 -u open_run.py reason $(repo $m) $m-reason.jsonl $RP --tasks $rt "$@" 2>&1 | quiet; pack
    [ $m != gptoss ] && { python3 -u open_run.py reason $(repo $m) $m-reason.jsonl $RP --tasks $rt --sample "$@" 2>&1 | quiet; pack; }
    df -h /content | tail -1
  done
fi
echo JOB DONE
