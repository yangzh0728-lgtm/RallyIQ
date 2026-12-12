"""pose-v2 P2: eval_clips metrics with OUTLIER_FILTER med3 vs hampel. usage: p2_eval.py SPLIT CONFIG"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.expanduser('~/Desktop/RallyIQ/pose_v1/repo'))
from rallyiq.footwork import tracks as T
import eval_clips as E
for mode in ('med3', 'hampel'):
    T.OUTLIER_FILTER = mode; print('==', mode, flush=True); E.run(sys.argv[1], sys.argv[2:])
