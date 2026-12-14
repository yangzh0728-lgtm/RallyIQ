#!/bin/bash
# resumable: skips keys with median.jpg
while IFS=$'\t' read -r key rel; do
  [ -f "/Volumes/T7/RallyIQ_training/court_v1/frames/$key/median.jpg" ] && continue
  nice -n 15 ~/RallyIQ/.venv/bin/python ~/Desktop/RallyIQ/court_v1/scripts/extract.py "$key" "/Volumes/T7/YZH/Badminton Film/$rel" 15 600 < /dev/null
done < ~/Desktop/RallyIQ/court_v1/videos.tsv
echo DONE
