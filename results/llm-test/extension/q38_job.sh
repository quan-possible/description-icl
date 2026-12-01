#!/bin/bash
# q38_job.sh TAG STEP...: on a Colab A100, from /content/work, Qwen3.8 27B on the four prompt sets (open_run.py),
# served by vLLM from a 4-bit AWQ copy because the released weights do not fit 40 GB; both modes use that copy.
# One STEP after another:
#   plain     without reasoning, every prompt
#   reason:N  with reasoning at medium effort, tasks below N; answered ids are skipped, so each step continues the
#             last one and the full run is a row of steps, each of which returns everything answered so far
#   sample    the one rerun, with Qwen's sampling, of the replies the greedy pass cut off at the token limit
#   xhigh:N   the unreliable description at c = 36 with 8 and 16 demonstrations (mix.json), tasks below N, at the
#             template's default effort: a check that the result does not turn on the effort
# Results: /content/TAG-results.tgz, repacked every 10 minutes and at the end.
cd /content/work
tag=$1; shift
R=Qwen/Qwen3.8-27B W=cyankiwi/Qwen3.8-27B-AWQ-INT4
P="main=main.json ext=ext.json fallback=fallback.json matched=matched.json"
quiet() { grep --line-buffered -v -e Warning -e Fetching -e Loading -e 'it/s\]' -e 's/it\]'; }
pack() { tar czf /content/$tag-results.tgz.tmp qwen38-*.jsonl 2>/dev/null && mv /content/$tag-results.tgz.tmp /content/$tag-results.tgz; }
( while sleep 600; do pack; done ) & packer=$!
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; df -h /content | tail -1
py=/content/vl/bin/python
[ -x $py ] || { pip install -q uv 2>&1 | tail -1; uv venv -q /content/vl && uv pip install -q -p $py vllm==0.34.0 2>&1 | tail -2; }
$py -c 'import vllm, torch, transformers; print("vllm", vllm.__version__, "torch", torch.__version__, "transformers", transformers.__version__)'
run() { $py -u open_run.py "$@" --weights $W --gpu-mem 0.93 --max-seqs 64 2>&1 | quiet; }
for step in "$@"; do
  echo "== $step $(date +%H:%M:%S)"
  case $step in
    plain) run served $R qwen38-plain.jsonl $P;;
    reason:*) run reason $R qwen38-reason.jsonl $P --tasks ${step#*:};;
    sample) run reason $R qwen38-reason.jsonl $P --sample;;
    xhigh:*) run reason $R qwen38-reason-xhigh.jsonl mix=mix.json --tasks ${step#*:} --effort xhigh;;
  esac
done
kill $packer; pack
echo JOB DONE
