# pose-v2 plan (written 2026-12-12 ~01:50 Los Angeles time, before any result)

Branch claude/pose-v2 (from claude/pose-v1, PR #94 still open). Data: /Volumes/T7/RallyIQ_training/pose_v1 (clips.json now also has
split "new": 29 rallies from 15 videos the pose thread never used: the 8 v11 videos (7695-7698, 0302_06, 0310_03/06, 0623) and the
7 hard-view videos (3505, 0255/0256/0257, 0312_01, 0302_01, 0302_05). Pose is label-free here, so using the hit thread's locked
test videos does not touch hit scoring.)

## P1: does the shipped feet model generalise to new halls? (report only)
eval_clips.py on split new: prod+blazepose (old production) vs rtmpose-m-h26+rtmpose-m-h26 (PR #94). Same metrics as v1
(jitter, sole%, dtoe, heel wander), near/far. Plus a contact sheet of the worst 6 far-player frames per config for a visual check.

## P2: Hampel outlier filter before smoothing (pre-registered)
Change: in footwork.tracks.smooth replace the median-of-3 step by a Hampel filter (window +-3 frames, threshold 3 x 1.4826 x MAD,
MAD floor 1 px), moving average unchanged. Selection on dev only; test and new are scored once.
Ship rule: on dev AND test, near and far, heel wander and dtoe median not worse by more than 5%, and far jitter better by >= 5%
on dev; on new not worse by > 5% on any of these. Otherwise not shipped. No other variants tried after seeing results unless
written here first.

## P2 result (dev, 2026-12-12 ~02:05 LA)
med3 -> hampel, rtmpose-m-h26 ankles + feet: far jitter 0.061 -> 0.061 (needed >= 5% better), heel wander 0.064 -> 0.064,
dtoe 9.89 -> 9.78; near jitter 0.022 -> 0.022, dtoe 12.6 -> 12.1. Fails the ship rule on dev (no jitter gain): the existing
median-of-3 + moving average already removes the single-frame spikes. Not shipped; test/new not scored for P2.
Code kept as pose_v2/p2_hampel.patch only.

## P1 result (split new: 29 rallies, 15 videos never used by the pose thread; 2026-12-12 ~03:00 LA)
| | old prod (RTMO ankles + BlazePose) | PR #94 (RTMPose-m halpe26) |
|---|---|---|
| far jitter (m) | 0.097 | **0.063** |
| far players with usable foot direction | 15/42 | **30/42** |
| far contacts with a usable sole | 24.9% | **49.7%** |
| far heel wander (m) / toe-direction change med | 0.127 / 12.1° | **0.069 / 9.5°** |
| near jitter | 0.035 | **0.023** |
| near heel wander / dtoe | 0.067 / 16.7° | **0.032 / 12.9°** |
Same direction and similar size as the v1 held-out test (far jitter 0.097 -> 0.057, 6/31 -> 22/31). The PR #94 feet model
generalises to the new halls (iPhone hall, wood-floor doubles gyms, hand-held 0302_05). Visual check sheet: review/far_feet_new.jpg.
Visual self-check of the sheet (16 far-player tiles, green = PR #94, red = old): green lands on the shoe (heel at the back,
toe at the front) in 14/16; red misplaces the toe below/outside the shoe in about 5/16 (e.g. 0302_06, 0255 f8722, 0302_01).
Both fail where the two feet overlap (0255 f5488) and on the dark shoe in 0310_03.

## P3: horizontal-flip test-time augmentation for the feet model (pre-registered 2026-12-12 ~09:45 LA, before any result)
RTMPose-m halpe26: run each crop also mirrored, swap left/right keypoints, average the SimCC vectors (standard flip test).
Cost 2x feet-stage inference. Config rtmpose-m-h26-flip+rtmpose-m-h26-flip vs rtmpose-m-h26+rtmpose-m-h26 in eval_clips.
Ship rule: far jitter >= 5% better on dev AND test, and far usable-direction players / sole% / heel wander / dtoe not worse
by > 5% on dev, test or new; near not worse by > 5%. Visual sheet on new (green flip vs red plain) checked before shipping.

## P3 result (2026-12-12 ~10:25 LA)
| split | far jitter | far heel wander | far dtoe med | far players w/ direction | near jitter |
|---|---|---|---|---|---|
| dev | 0.061 -> 0.059 (-3%) | 0.064 -> 0.055 | 9.9 -> 8.6 | 16 -> 18 /24 | 0.022 -> 0.023 |
| test | 0.057 -> 0.056 (-2%) | 0.057 -> 0.053 | 9.6 -> 8.4 | 22 -> 22 /31 | 0.020 -> 0.021 |
| new | 0.063 -> 0.056 (-11%) | 0.069 -> 0.060 | 9.5 -> 8.5 | 30 -> 27 /42 | 0.023 -> 0.023 |
Fails the pre-registered rule (far jitter not >= 5% better on dev or test; new loses 3 far players with a usable direction).
Not shipped. Flip averaging does steady the heel/toe while the foot is planted (heel wander -7 to -14%, toe-direction change
-1 deg everywhere), so if foot direction quality becomes the goal it is worth a new pre-registered test; it doubles feet cost.

## S: split-step (启动步) check, set A (2026-12-12, WIP)
29 lower-body strips (10 fps, -0.4..+0.4 s around the opponent's hit; 14 detected, 15 not) from dev/test singles clips,
judged blind by me before opening the key (split_check/my_labels.txt). Every one I called a split step was detected (6/6),
but 6 detections I call plain running steps or push-offs (precision about 50% on decided cases); 7 unsure. Set B (32 strips
from the new videos) is rendered for an independent check of any rule change; not judged yet.
