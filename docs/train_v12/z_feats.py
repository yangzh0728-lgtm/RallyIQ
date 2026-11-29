"""f_feats.py: TCN per-frame features (train_v10 r_feats.feats, unchanged) for the FineBadminton clips -> /Volumes/T7/RallyIQ_training/cache/seq_ac/fbtrain__<cid>.npz"""
import os, sys, json
from pathlib import Path
from multiprocessing import Pool
src = open(os.path.expanduser('~/Desktop/RallyIQ/train_v10/scripts/r_feats.py')).read().split("if __name__=='__main__':")[0]
src = src.replace("OUT=Path(os.path.expanduser('~/Desktop/RallyIQ/train_v10/ckpt/seq'))", "OUT=Path('/Volumes/T7/RallyIQ_training/cache/seq_ac')")
exec(src)
if __name__ == '__main__':
    jobs = [('actrain', c) for c in LH.load_clips(Path('/Volumes/T7/RallyIQ_training/cache/aicup'), 'index.json')]
    with Pool(3) as p: print(len(p.map(ss, jobs)), 'aicup clips', flush=True)
