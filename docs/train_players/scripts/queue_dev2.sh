#!/bin/zsh
PL=/Volumes/T7/RallyIQ_training/players
$PL/scripts/prep_new2.sh own_20260320_0238 "/Volumes/T7/YZH/Badminton Film/2026/Walnut 03202026/DJI_20030224231449_0238_D.MP4" $PL/newvids/fit_own_20260320_0238.json
$PL/scripts/prep_new2.sh own_20260324_0242 "/Volumes/T7/YZH/Badminton Film/2026/Walnut 03242026/DJI_20030228225037_0242_D.MP4" $PL/newvids/fit_own_20260324_0242.json
for k in own_20260320_0238 own_20260324_0242; do [ -s $PL/cands/$k.json ] || RTREPO=~/RallyIQ-players nice -n 10 ~/RallyIQ/.venv/bin/python $PL/scripts/candump.py $k; done
echo ALLDONE
