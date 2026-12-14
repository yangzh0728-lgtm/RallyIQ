# Shuttle tracking round (shuttle_v12, 2026-11-28 to 2026-12-12)

Work folder on the T7: `/Volumes/T7/RallyIQ_training/shuttle_v12` (scripts, logs, labels, review images, checkpoints;
`NEXT.md` is the step-by-step log).

## Summary

| item | before | after | shipped? |
|---|---|---|---|
| Held-out shuttle frames (540 Claude-labelled frames, 5 videos no shuttle model trained on), tracking F1 | 0.762 | **0.779** | yes (3D flight fit) |
| same, next-court shuttle points on frames where ours is not in flight | 18 | **12** | yes |
| Hand-labelled next-court tracklet frames still in our track (17 own videos, 3D weights fitted leaving each video out) | 1,960 / 12,489 | **1,772** | yes |
| Hand-checked frames of our own shuttle kept | 6,115 / 6,379 | **6,193** | yes |
| Hit F1, 17 own videos (bundled v3b scorer) | 0.8624 | **0.8662** (95% CI of gain −0.002 to +0.011) | yes |
| Hit F1, the 11 non-qa6 / qa6 | 0.9127 / 0.6920 | 0.9150 / 0.7029 | |
| New detector ft2: held-out tracking F1 (with 3D fit) | 0.779 | 0.821 | **no** |
| ft2: hit F1, 17 videos | 0.8662 | 0.8157 (45 more missed hits) | no |
| ft3 (ft2 + 3,852 near-contact shuttle points): hit F1, 17 videos | 0.8662 | 0.8195 (qa6 0.664) | no |

## What changed (code)

- `rallyiq/perception/shuttle/flight3d.py` (new). Recovers the camera (focal length, pose) from the court homography and
  fits each flight between sharp turns with gravity plus quadratic drag (terminal speed 6.7 m/s, MonoTrack-style). Per flight
  it reports where the free fit lies (`inside`, `off_x`) and how much worse the fit gets when it must stay over our court
  (`lrat`). Pure numpy, about 0.16 s per trajectory.
- `ownership.py`: the court-ownership logit adds the 3D terms (and can judge trajectories where our players are not
  tracked). Weights are fitted on the tracker's own ownership calls on the 17 own videos, labelled by overlap with the
  hand-labelled tracklets of train_v5. Off with stage config `flight3d: off`.
- `target_court.py`: the player-span and player-support tests read all four player slots (doubles partners were ignored).
  No measurable change on the 17 videos.
- `scripts/finetune_shuttle.py`: `split_by_time` no longer crashes with a validation share of 0.
- Tests: `tests/perception/shuttle/test_flight3d.py` (camera recovery, inside/next-court flights, ownership without players).

## Held-out test set

The old track metrics scored candidate tracks against flights cut from tracks of the current detector, so they favoured it.
New set: 1,187 frames (2 Hz) from own_20260529_0005/0007/0009, own_20250820_7697 and own_20260310_06, each rendered with our
court, our players and numbered detector candidates (union of two detectors at peak >= 0.05). Claude labelled 633 of them
(1 Hz, `LABEL_PROTOCOL.md`): our shuttle in flight / at rest / not visible, plus next-court shuttles. Hard frames were read
again by an independent reader and disagreements adjudicated; 93 unresolved frames are left out, so the set leans toward
easier frames. Result: `labels/test_frames.json`, 540 frames, 210 with our shuttle in flight. Metric: `scripts/test_eval.py`.

## Detector fine-tune (ft2), not shipped

Training data added: 140 hit-to-hit flights from 6 newly labelled videos (train_v11 labels) and 169 hard frames (white walls,
lights) that Claude confirmed out of 516 detector gaps. Own validation F1 0.879 -> 0.949 (hard frames 0.42 -> 0.70), TrackNet
validation unchanged. On the held-out frames it tracks better (0.821 vs 0.779), as does last round's ft1 (0.823), so ft1's
earlier loss was partly the biased metric. But end to end both lose hits (ft1 0.832, ft2 0.816 vs 0.866): the misses are
near contact, where the new detector has fewer points just before the hit, or the track is the same but the hit scorer
(trained on the current detector's tracks) no longer fires. Score distributions are nearly identical, so a calibration does
not help. Next: add near-contact frames to the detector training and retrain the hit scorer on ft2 tracks together.

## ft3 (2026-12-12/13)

To test the near-contact explanation, ft3 adds 3,852 track points within 0.12 s of reviewed hits (one-sided smooth-path test;
a 32-point sample was about 85-90% on the shuttle). Own validation F1 0.912, TrackNet unchanged, but hit F1 is still 0.820, so
the loss is not mainly missing near-contact training data: the hit scorer is tuned to the current detector's tracks. A
detector change needs the hit scorer retrained with it (hit-detection thread). Not shipped.

## Remaining

- 0245 white-wall misses are not confirmed fixed (ft2 sees more hard frames but is not shipped).
- The 3D fit adds about 0.16 s per trajectory to tracking.
