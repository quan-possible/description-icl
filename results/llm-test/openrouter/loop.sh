#!/bin/zsh
# loop.sh MODEL OUT PROVIDER: rerun run.py until every prompt has a reply or the key runs out of credit (OUT_OF_CREDIT).
cd "$(dirname "$0")"
while true; do
  python3 run.py $1 $2 --provider $3 --max-tokens 24576 --workers 100 --cap 1000
  [ -f $2/OUT_OF_CREDIT ] && { echo "OUT OF CREDIT $(date)"; break; }
  n=$(ls $2/*.json 2>/dev/null | wc -l)
  [ $n -ge 7800 ] && { echo "COMPLETE $(date)"; break; }
  sleep 30
done
