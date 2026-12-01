#!/bin/bash
# gmed_job.sh TAG TASKS [qwen|sample|- [J N]]: on a Colab GPU, from /content/work, gpt-oss-20b with reasoning at medium effort on the
# tasks below TASKS of the four prompt sets (open_run.py: vLLM, greedy, 32,768 new tokens; answered ids are skipped, so
# the full run continues a small batch on the same VM). With "qwen", then the one rerun of the Qwen3.5 9B replies that
# qwen-reason.jsonl lists as still cut off. Results: /content/TAG-results.tgz, repacked after each pass.
cd /content/work
tag=$1 tasks=$2
P="main=main.json ext=ext.json fallback=fallback.json matched=matched.json"
quiet() { grep --line-buffered -v -e Warning -e Fetching -e Loading -e 'it/s\]' -e 's/it\]'; }
pack() { tar czf /content/$tag-results.tgz.tmp *.jsonl && mv /content/$tag-results.tgz.tmp /content/$tag-results.tgz; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python3 -c "import vllm" 2>/dev/null || pip install -q vllm 2>&1 | tail -2
part=; [ -n "$4" ] && part="--part $4 $5"  # one of N VMs: the tasks t with t % N == J
extra=; [ "$3" = sample ] && extra=--sample  # only the one rerun of the replies gptoss-reason-medium.jsonl lists as cut off
python3 -u open_run.py reason openai/gpt-oss-20b gptoss-reason-medium.jsonl $P --tasks $tasks --effort medium --budget 32768 $part $extra 2>&1 | quiet; pack
[ "$3" = qwen ] && { python3 -u open_run.py reason Qwen/Qwen3.5-9B qwen-reason.jsonl ext=ext.json fallback=fallback.json matched=matched.json --sample 2>&1 | quiet; pack; }
echo JOB DONE
