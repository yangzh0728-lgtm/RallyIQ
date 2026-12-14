#!/bin/bash
cd ~/Desktop/RallyIQ/court_v1
for f in 0 1 2 3; do
  [ -f /Volumes/T7/RallyIQ_training/court_v1/learn/eval_fold$f.json ] && continue
  nice -n 10 ~/RallyIQ-app/.venv/bin/python learn/train.py $f 40 < /dev/null
done
echo ALLDONE
