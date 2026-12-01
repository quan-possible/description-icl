#!/bin/zsh
# resample.sh MODEL OUT PROVIDER: once OUT has all 7,800 replies, resample each reply cut off at the token limit once,
# with the model card's sampling (run.py --sample), into OUT-resampled/. Reruns until done or out of credit.
cd "$(dirname "$0")"
until [ $(ls $2/*.json 2>/dev/null | wc -l) -ge 7800 ] || [ -f $2/OUT_OF_CREDIT ]; do sleep 60; done
[ -f $2/OUT_OF_CREDIT ] && { echo "main run out of credit"; exit; }
keys=$(python3 -c "import json,glob,os;print(','.join(os.path.basename(f)[:-5] for f in glob.glob('$2/*.json') if json.load(open(f))['finish_reason']=='length'))")
while true; do
  python3 run.py $1 $2-resampled --provider $3 --max-tokens 24576 --workers 100 --cap 1000 --sample --only $keys
  [ -f $2-resampled/OUT_OF_CREDIT ] && { echo "OUT OF CREDIT $(date)"; break; }
  [ $(ls $2-resampled/*.json 2>/dev/null | wc -l) -ge $(echo $keys | tr ',' '\n' | wc -l) ] && { echo "COMPLETE $(date)"; break; }
  sleep 30
done
