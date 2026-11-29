# Players thread: doubles player tracking + hitter attribution (started 2026-11-28)

Code: worktree ~/RallyIQ-players, branch claude/train-players (from claude/train-v10 = PR #91 head).
Data/work: /Volumes/T7/RallyIQ_training/players (this folder). Python: ~/RallyIQ/.venv/bin/python, RTREPO=~/RallyIQ-players.

## Facts at start
- Replay of tracking from saved pose dumps (train_v5/dumps/<key>.npz, stride 2, score>=0.2) reproduces production
  players.json exactly (0239: 12763/12763 frames identical) and takes ~20 s per video -> tracker work needs no GPU.
- Old doubles hitter set (train_v6/labels/hitter_px.json, 4 videos 0310_01/0239/0241/0622, 134 hits): attribution
  108/111 (97.3%) with bridging metric (train_v8/scripts/hmetric.py). Saturated: 3 errors.

## Metrics
1. Coverage (new): ~200 rally frames from the 4 doubles dev videos, Claude labels which raw detections are the 4 players
   and which players have no detection (ID_PROTOCOL.md). scripts/covmetric.py.
2. Hitter attribution: hmetric on hitter_px.json (dev) + v11 labels for 0302_06 (held-out).
3. ID swaps between partners: targeted audit of moments where two same-half tracks come close (to build).

## Held-out
Dev = 0310_01, 0239, 0241, 0622. Held-out = 0302_06 (+ new doubles videos as they get courts). qa6 (0615) and
fresh 0529_0005/7/9 are never used for tuning.

## Ideas queue
- re-acquire missing partner via low-score dets / far crop at higher res; keypoint-based association;
  occlusion-aware bridging (carry hidden far player behind near player); ReID embedding; bigger pose model (rtmo-m).

## Literature scan (2026-11-28, licences checked by a research agent)
Ranked for our problems: (1) OC-SORT observation-centric recovery (MIT) - match lost slot vs last real observation,
re-fit after gap; (2) ByteTrack low-score second pass (MIT) - unmatched slots vs dets 0.1-0.4 (our dumps keep >=0.2 only);
(3) occlusion-aware hold: far slot vanishing while overlapping near player's box -> occluded, hold behind/follow x, bridge
to ~1.5 s (arXiv 2508.13507 badminton doubles; its code has NO licence -> ideas only); (4) OSNet x0_25 ReID (torchreid MIT;
use ImageNet weights, fine-tune on own crops; Market/Duke weights research-only); (5) keypoint/ankle-based association;
(6) per-player keypoint-window hitter classifier; (7) RTMO-m/l or det+RTMPose crops for far players (mmpose/rtmlib Apache-2.0).
Avoid: BoxMOT/Ultralytics (AGPL), Sapiens (CC BY-NC), sn-gamestate (GPL), KPR (Hippocratic), SportsMOT data (NC).
