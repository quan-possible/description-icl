#!/bin/bash
# open_screen_job.sh NAME REPO [switch ...]: on a Colab GPU, from /content/work, run open_screen.py for one
# open-weight candidate with its reasoning switched off, then delete its weights. One model a job: each model's
# results are downloaded before the next starts, so a lost machine loses one model, not all of them (round 2,
# 23 Nov). Results: /content/NAME-results.tgz, holding NAME.jsonl and NAME.out (everything the run printed). The
# last line printed is a digest of the load errors or the reply count, short enough for the heartbeat to carry.
cd /content/work
name=$1; shift
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; free -g | sed -n 2p; df -h /content | tail -1
pip install -q -U transformers accelerate bitsandbytes 2>&1 | tail -1
python3 -u open_screen.py $name.jsonl "$@" 2>&1 | tee $name.out | grep --line-buffered -v -e Warning -e Fetching -e Loading -e 'it/s\]' -e 's/it\]' -e 'B/s\]'
rm -rf ~/.cache/huggingface
tar czf /content/$name-results.tgz $(ls $name.jsonl $name.out 2>/dev/null)
echo "-- $name: $(grep -h -e 'device_map' -e 'done:' -e 'Error' $name.out | cut -c1-130 | tail -2 | tr '\n' ' ')"
