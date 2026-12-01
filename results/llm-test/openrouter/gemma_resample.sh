#!/bin/zsh
# gemma_resample.sh: once gemma31-think/ has all 7,800 replies, resample each one cut off at the token limit once with the
# model card's sampling (gemini.py --sample) into gemma31-think-resampled/, rerunning until done or out of credit.
cd "$(dirname "$0")"
until [ $(ls gemma31-think/*.json 2>/dev/null | wc -l) -ge 7800 ] || [ -f gemma31-think/OUT_OF_CREDIT ]; do sleep 60; done
[ -f gemma31-think/OUT_OF_CREDIT ] && { echo "main run out of credit"; exit; }
keys=$(python3 -c "import json,glob,os;print(','.join(os.path.basename(f)[:-5] for f in glob.glob('gemma31-think/*.json') if json.load(open(f))['finish_reason']=='length'))")
n=$(echo $keys | tr ',' '\n' | wc -l)
while true; do
  python3 gemini.py gemma-4-31b-it gemma31-think-resampled --workers 90 --sample --only $keys
  [ -f gemma31-think-resampled/OUT_OF_CREDIT ] && { echo "OUT OF CREDIT $(date)"; break; }
  [ $(ls gemma31-think-resampled/*.json 2>/dev/null | wc -l) -ge $n ] && { echo "COMPLETE $(date)"; break; }
  sleep 60
done
