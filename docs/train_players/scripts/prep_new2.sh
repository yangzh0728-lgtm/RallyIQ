#!/bin/zsh
# prep_new.sh KEY SRC FIT : transcode to 1080p h264 (fps kept) -> probe/calibration -> pose dump. Resumable (skips done steps).
K=$1; SRC=$2; FIT=$3; SS=${4:-}; PL=/Volumes/T7/RallyIQ_training/players; D=$PL/newvids/$K; mkdir -p $D
[ -s $D/source.mp4 ] || nice -n 15 ffmpeg -nostdin -loglevel error -y ${=SS} -i "$SRC" -vf scale=1920:1080 -c:v libx264 -preset veryfast -crf 20 -an $D/source.tmp.mp4 && mv $D/source.tmp.mp4 $D/source.mp4
[ -s $D/calibration.json ] || ~/RallyIQ/.venv/bin/python $PL/scripts/mkcal.py $K $FIT $D/source.mp4 $D
cd ~/RallyIQ-players
[ -s $PL/dumps/$K.npz ] || RTREPO=~/RallyIQ-players nice -n 15 ~/RallyIQ/.venv/bin/python $PL/scripts/dump2.py $K $D/source.mp4 $D
echo DONE $K
