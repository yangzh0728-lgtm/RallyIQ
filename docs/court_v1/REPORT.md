# Court recovery and detection (court_v1)

## Recovered courts (data, on the T7)
33 parked own videos (auto calibration failed or picked the wrong court) now have courts:
`/Volumes/T7/RallyIQ_training/court_v1/courts/<clip>.json` (image_from_court per time segment, 1920x1080; listed in DATA_INDEX.md).
Method: Claude fits the played court with `scripts/cfit.py` (court-line correspondences incl. vanishing points, DLT, optional chamfer snap; see PLAYBOOK.md), then an independent Claude reviewer tries to refute it; refuted fits get one repair round.
Blind tests against earlier hand courts: Wilson 0319_0233 0.11 m, Walnut 0320_0239 0.11 m, Diamond Bar 0310_01 0.18 m (mean court-point error); Fairmont 0302_07 0.37 m (singles vs doubles sideline disagreement, unresolved).
Side views (camera on the net line: 0310_02/04/05, practice 0251/0252): y=0 is the baseline on the image left.

## Current auto calibration (baseline)
`scripts/eval_auto.py`: production `calibrate_frame` on 15 frames each of 21 videos with trusted courts: 32 of 301 frames within 0.3 m (0529_0003-0008 hand court later found shifted and excluded).

## Learned keypoint detector (experiment, not wired in)
`learn/train.py`: small UNet (3.8 M params), 32 court-keypoint heatmaps + line mask, 705 frames, 4 folds by hall group (every test hall unseen in training).
| decoding | frames within 0.3 m (of 690, held-out halls) |
|---|---|
| v1 argmax + RANSAC | 48 |
| v1 + chamfer snap (`hybrid_eval.py`) | 38 |
| hypothesis-verify (`decode2.py`) | 117 |
On the 196 frames also in the baseline set: baseline 19, decode2 22. Good halls: Wilson 0319 41/60, Walnut 0320 37/60, practice 22/60; Fairmont, Diamond Bar, Toby, Eric, Walnut 0324 ~0. Not good enough to ship; next: more data per hall type, player-aware court choice, lens distortion.
