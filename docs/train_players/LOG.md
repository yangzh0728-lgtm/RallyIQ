# players thread log
2026-11-28 08:30 UTC start; see PLAN.md

## 2026-11-28 ~08:45 UTC (stopped at usage limit; resume from here)
- Coverage truth: 200 sheets (sheets/id, labels/id_items.json), protocol ID_PROTOCOL.md. Labelled so far: batch_a, b, rc, re, rf
  (125 frames); batch_ra, rb, rd were still running in labelling agents -> check labels/raw/, missing ones re-dispatch.
  Parse: scripts/parse_labels.py (DUP map for reviewer-noted duplicate boxes) -> labels/id_labels.json.
- Baseline (tracks/base = production replay) on 125 frames: coverage of all players 0.932, of detected players 0.967,
  all-4-right frames 0.728. 19 of 500 players have no detection (hidden behind a partner / merged box).
- In rally windows only 59-81% of frames have 4 observed tracked players (gapstat.py); lostwhy.py: most short frames have an
  unassigned on-court det.
- Root cause found on 0241 f7950-7998 (scripts/dbg.py): the near girl (det 0.6-0.95, every frame) is gated out of slot P1
  because her foot point jumps 1-1.5 m between frames on this low camera (depth compression), gate = 0.8 + 7 m/s*dt
  (1.27 m at 4 frames missed) -> P1 empty ~0.8 s, then re-grabbed a wrong far-ish det (5.11,6.79).
  NEXT: image-space fallback gate (box IoU / centre distance vs body height with last box) so a slot keeps a person whose
  court foot jitters; then low-score pass + occlusion hold (PLAN.md literature list). Evaluate covmetric + hmetric.
- 0302_06 pose dump running detached (scripts/dump2.py -> dumps/own_20260302_06.npz, log logs/dump_0302_06.log).
- batch_rb finished after the pause (f023834: boxes 6/7 duplicate, 7 kept -> add to DUP map {6:7}).

## 2026-11-28 evening: harness + first fixes
- Labels: 250 frames (dev 200 + held 0302_06 50), 2nd pass 20/20 agree (labels/pass2raw). scripts/evalall.py NAME [--held] [k=v].
- base dev: cov .930 all4 .73 jumps 29 hitF1 .8456 attr 109/111. base held: cov .905 all4 .66 hitF1 .7385 attr 22/23.
- New config knobs (default off) in ~/RallyIQ-players: tracker.image_gate_iou/_max_missed, tracker.lost_relax_s/lost_appearance_scale,
  PlayerTrackingConfig.max_occluded_gap_s (postprocess.fill_occluded_gaps).
- gA iou .3: cov .9375 but jumps 47, hitF1 .8235 -> reject. gB relax 3 s: cov .9337 jumps 22 hitF1 .8339 -> no.
- gC occluded bridge 1.5 s: cov .9625, all4 .85, jumps 29, hitF1 .8498, attr 108/110 -> candidate.
- held-out check gC25 (2.5 s): first run changed 0302_06 hits (bridged boxes fed shuttle court lock + events as observed poses);
  fixed by dropping bridged boxes for shuttle/events (postprocess.without_bridged, events.adapters). Then gC25f:
  dev cov .9725 all4 .89 hitF1 .8456 attr 109/111 jumps 29 (= base for hits); held cov .95 all4 .82 hitF1 .7385 attr 22/23 (= base).
  Shipped as default max_occluded_gap_s=2.5. Note: reports/stats skip interpolated boxes, so the gain is in the player
  track itself (overlay, downstream users), not in the stats numbers.

## 2026-12-12: two more held-out doubles videos, relabel swap fix
- New held-out (coverage/jumps only, no hit labels): own_20260302_01 (Anna&Nandini) and own_20260312_01k (0312_01, 300-780 s).
  Courts from court_v1 fits; 50 Claude-labelled frames each (labels/raw/new_*.txt), reviewer-noted duplicate boxes parsed.
- Occluded bridge (PR #97 default) on new videos: cov .905/.894 -> .920/.920, all4 .66/.64 -> .70/.70. lost_relax_s=10: identical, not shipped.
- Bug: apply_relabels renamed a moved track's earlier frames and dropped the slot's real earlier holder on collision
  (0312_01k lost a correctly tracked far player for minutes). Now the earlier holder takes the vacated id (swap).
  0312_01k cov .920 -> .975, all4 .70 -> .88; dev and 0302_06 identical (cov .9725/.95, hitF1 .8456/.7385, attr 109/111, 22/23).
- Whole-track swap (ids swapped for all frames before the move, not only clash frames): ID-jump proxy dev 29 -> 11,
  new held-out 24 -> 10; coverage, hits and attribution unchanged everywhere.
- Swap window limited to the moved track's lifetime (an earlier, different holder of the old slot is left alone):
  jumps dev 11 -> 10, new held-out 10 -> 6; everything else unchanged.
- Correction: the swap variants mixed teams across halves in 0312_01k (team-half consistency 99.6 -> 79 %), because the
  retroactive rename itself is wrong there. Final: no retroactive relabel at all (runner no longer calls apply_relabels;
  moved tracks keep their online ids). Same coverage/hits as the swap; jumps dev 11, new held-out 2; team-half
  consistency 0312_01k 94 % (rest in a break with non-players on court), all other videos unchanged. scripts/teamcons.py.
