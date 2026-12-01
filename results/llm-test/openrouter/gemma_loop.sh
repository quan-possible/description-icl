#!/bin/zsh
# gemma_loop.sh: rerun gemini.py on Gemma 4 31B until all 7,800 replies are in or the credit runs out. 90 workers fill
# under the Tier 1 quota of 30 requests per minute per model (calls take up to ~3 min on the long cells; requests over the cap get 429 and retry).
cd "$(dirname "$0")"
while true; do
  python3 gemini.py gemma-4-31b-it gemma31-think --workers 90
  [ -f gemma31-think/OUT_OF_CREDIT ] && { echo "OUT OF CREDIT $(date)"; break; }
  [ $(ls gemma31-think/*.json | wc -l) -ge 7800 ] && { echo "COMPLETE $(date)"; break; }
  sleep 60
done
