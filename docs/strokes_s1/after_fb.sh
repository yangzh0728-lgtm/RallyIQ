#!/bin/bash
cd /Volumes/T7/RallyIQ_training/strokes_s1
until grep -q "^done" logs/fb_emb2.log || ! pgrep -f fb_emb.py >/dev/null; do sleep 60; done
nice -n 10 venv/bin/python scripts/fb_transfer.py > logs/fb_transfer.log 2>&1
