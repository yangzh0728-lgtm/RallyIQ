# train-v11 plan (start 2026-11-27 ~22:00 UTC; claude/train-v11 from claude/train-v10 fc0ba15)

Goal: more fully labelled own videos (whole length, not windows), then retrain what the evidence supports.
Rules as v7-v10: pre-register here before looking at any result; fresh set (own_20260529_0005/0007/0009) test-only;
qa6 labels untouched and nothing selected on qa6 (as before, qa6 videos still take part in leave-one-video-out like in
every earlier scorer retrain); ShuttleSet test must not drop; ship only if the per-video bootstrap CI of the gain is > 0
and no gate drops.

## Data (step 1-2)
- 8 never-labelled own videos with a verifiable court (others: no usable court, see LOG.md): own_20260310_03,
  own_20260310_06, own_20260302_06 (doubles), own_20260906_0623, own_20250820_7695/7696/7697/7698 (new hall, iPhone).
- Pipeline: claude/train-v11 code, profile=own + the own batch settings (runs/*/queue.json, scripts/batch_v11.py).
- Pre-labels: every production hit (P), every low-threshold scorer candidate (L, 0.1), every rules candidate (R), and a gap
  probe (G) for every > 1.6 s stretch of a rally without a row. Each row checked by Claude on contact sheets
  (REVIEW_PROTOCOL.md), with a reason. Second pass: an independent re-review of a random 10% of rows (seed 11), agreement
  reported (hit/not-a-hit, side, hitter, stroke).
- Label file labels/amateur_v11.json = amateur_v6_newids (hits) / amateur_v9 (strokes) for the 11 old videos + the new ones.

## H: hit scorer, v3b recipe retrained on the larger set (pre-registered)
- Recipe exactly as v3b / retrain8.sh: train_hits_v3.py collect/lovo/fit, features v2+all, hidden 16, l2 0.01, 5 seeds,
  am-weight 3, ShuttleSet train v3, thresholds {min_candidate_conf 0.1, keep 0.3, ok 0.7}; own labels = old 17 + new 8.
- Baseline arm: the shipped v3b scorer with its leave-one-video-out models (train_v4/ckpt/lovo_B5; videos it never saw use
  full.json, which includes all 8 new videos). Candidate arm: the retrained recipe, leave-one-video-out over all labelled
  own videos (each video scored by a model that never saw it); fresh set scored by the all-video fit.
- Both arms: same tracks (shipped tracker on the saved candidates, peak 0.3), production events settings, the same
  nested dead-ball models (train_v7/ckpt/dead_lovo_aug; full model for videos outside its training).
- Primary metric: hit F1 pooled over all 25 own videos (17 old + 8 new), per-video paired bootstrap (5,000) of the
  difference. Gates: fresh set F1 not lower, qa6 not lower by more than one hit's worth (0.005), ShuttleSet test (14 clips)
  not lower than the shipped 78.9 by more than 0.5. Also reported: old 17, new 8 separately.
- No hyper-parameter search (no selection inside the folds is needed).

## S: own stroke residual refit (pre-registered)
- Shipped residual (court_v2 + own residual, features rise/fall/oh/first, L2 0.003, unsure rows weight 0.5) refit on the old
  trusted rows + the new rows. Baseline arm: same residual fit on the old rows only. Both leave-one-video-out over every
  video with typed rows (old and new), scored on trusted (sure) rows of the held-out video; fresh set (78 typed) with each
  arm's all-video fit. Ship if the LOVO CI > 0 and fresh not lower.

## Anything else
Only if the H/S results point to it, and pre-registered here before running.

## Addendum 2026-11-28 ~08:00 UTC (sam: "增加训练内容"; written before any H/S/C result)
- A (rescue courts): 0 rescued by me (LOG.md); CLICK_ME.md asks sam for ~10 min of corner clicks on 8 positions. Videos that
  arrive in time are run and labelled exactly like the 8 and join the same tests; a list of which ones made it goes in
  the report. If none arrive before the retrain starts, H/S/C run on the 8.
- B (public data): no download (licences unclear or broadcast-only, see LOG.md / REPORT.md); nothing changes in H/S.
- C (viewpoint augmentation, pre-registered): each of the 88 ShuttleSet train clips gets 2 synthetic copies: an exact
  camera-rotation homography R = K Rot K^-1 (f = 0.9 x width; yaw U[-15, 15] deg, pitch U[-10, 10], roll U[-3, 3]) applied
  to every image-space quantity (shuttle x/y, player boxes, keypoints, foot points, calibration: H_new = H_old R^-1, corners);
  points leaving the image are dropped; then own-footage-like detection loss: bursts (start p = 0.03 per frame, length
  U{2..10} frames) + independent drop 0.10 + Gaussian noise sigma = 2 px (1080p scale). Labels unchanged (same times / sides).
  A rotation cannot move the camera lower (sam's cameras are low behind the baseline), so this covers orientation and detection
  quality, not height; court-space re-projection of the shuttle needs its unknown height, so it is not attempted.
  Arm C = H's recipe and own labels + the 176 augmented clips in the ShuttleSet train set. Same LOVO evaluation, same gates
  and the same ship rule against the shipped baseline. If both H and C pass, the one with the higher pooled own F1 ships
  (a post-hoc choice between two pre-registered arms, stated as such).
- The stroke residual (S) does not use augmented ShuttleSet rows: it is an own-footage correction on top of the
  ShuttleSet-trained court model, and adding broadcast rows would remove what it corrects.

## Scope change 2026-11-28 08:07 UTC (sam: separate threads for tracking / strokes / hitter attribution)
- This thread: data expansion (own + public, on the T7) and hit detection (scorer, sequence model, dead-ball, alternation,
  broadcast TCN). S (stroke residual) is handed to the strokes thread unrun; its labels are published in
  /Volumes/T7/RallyIQ_training/DATA_INDEX.md. H and C (hit scorer) proceed as pre-registered.
- FineBadminton (pre-registration to follow before any FineBadminton result) will target the hit models only.

## F: FineBadminton-20K as extra hit-detection training data (pre-registered 2026-11-28 ~09:10 UTC, before any F result)
- Data: /Volumes/T7/datasets/FineBadminton (annotations Apache-2.0 per dataset card; BWF broadcast video, research use).
  Leakage guard: every FB match whose player pair (surname sets) equals a ShuttleSet match's pair (any of the 44 matches,
  train or test) is dropped; FB is never used as a test set.
- Sample (compute-bounded, seed 11): from each eligible match up to 2 windows of whole rallies, <= 40 s each, starting at
  the rally 1/3 and 2/3 into the annotations. Hit time = annotation segment start_frame (verified on the data: median offset
  to the pipeline's shuttle direction changes; if |median| >= 2 frames all labels shift by the median, decided on FB only).
  Side: hitter bottom = near, top = far.
- Pipeline: same code and settings as the ShuttleSet train clips (auto calibration, players stride 2), artifacts and labels
  under /Volumes/T7/RallyIQ_training/cache/finebadminton/.
- F1 (broadcast TCN): R3 protocol unchanged (grouped 5-fold by ShuttleSet match, inner threshold choice, production path
  decode), arm F adds all FB clips to every fold's training set. Ship for the broadcast profile if the production-path
  per-match CI of F - R3 is > 0.
- F2 (own scorer): like C, FB clips added to the ShuttleSet train set of the v3b recipe (own labels as H). Own LOVO, same gates
  and ship rule as H/C; if several pass, the highest pooled own F1 (stated as a post-hoc choice among pre-registered arms).

## v12 pre-registration (2026-11-28 ~09:25 UTC, before any A-C result; research input PR #92)
Common: base = the v3b-recipe arm that wins (or the shipped v3b recipe if none of H/C wins), same v11 own labels and candidate
caches; evaluation as H (own nested LOVO over all labelled own videos + per-video bootstrap 5,000, fresh, qa6 untouched,
ShuttleSet test clips); ship only if CI > 0 and no gate drops. One variant per idea unless listed; no tuning on test.
- A (camera-independent direction): add to the scorer features dir_in/out expressed (i) relative to the hitter->net
  direction in the image and (ii) in court-plane coordinates via the calibration homography (court_xy filled where H exists).
  Arms A-rel (relative only replacing image dirs), A-both (image + relative + court). Ship at most one (the higher pooled own
  F1 among those that pass).
- B (swing evidence): scorer features wrist speed + p_swing of the nearest player on each side within +-150 ms (pose_hits
  swing curve) with a missing flag (B1). B2 = B1 + post-merge: at most one hit per swing segment where pose exists.
- C (post-processing): per-rally candidate probability series smoothed with a Gaussian (sigma 3 frames at 30 fps-equivalent;
  2 and 4 as a nested inner choice on the training videos of each fold), peaks kept before the existing resolve_sequence.
  Own implementation (idea credit lRomul in EXTERNAL.md; no code copied).
- D (kwyoke/Badminton-hit-detection): NOT used: no licence, and sam's standing rule (2026-11-28 08:03) is licensed data only;
  recorded in DECISIONS.
- E (RGB spotting model): planned only after A-C report.

## v12 amendment (2026-11-29 ~00:10 UTC, after H/C/F2 results, before any A-C result; code reading only)
- A-rel already exists: the shipped v3b features include toward_in / away_out (shuttle motion relative to the best player,
  learned.py EXTRA_FEATURES, train_v3). Only the court-plane variant is new -> A = A-court only: dir/speed in/out in court
  metres via the calibration homography (shuttle height ignored, i.e. the ground projection), added to v2+all.
- B1 already exists: v3b uses p_swing_hitter / p_swing_other (pose swing model) and the production swing veto; wv_* (wrist
  speed) was tested in train_v8 (no gain). B2 (one hit per swing segment) overlaps the alternation programme, which already
  removes same-side repeats; kept as a cheap post-rule test on v3b (B2 only).
- C as stated does not apply: candidates are non-max-suppressed at >= min_hit_gap_ms (280 ms) BEFORE scoring, so a Gaussian
  of sigma 2-4 frames (67-133 ms) on the candidate score series gives neighbour weights exp(-(280/sigma)^2/2) <= 0.11: peaks
  are unchanged. Per-frame scoring + smoothing is what the v10 TCN does (R: lost on own footage). C is dropped, not run.
- Base for A and B2: the shipped v3b (no v11 arm won). A is a retrain -> it must also beat v3b, not just H.

## v12 amendment 2 (2026-11-29 ~05:40 UTC; before any A-court or Z result)
- A-court dropped: at a hit the shuttle is airborne (1-3 m); its ground projection through the floor homography mixes height
  into court position and is not a court-plane direction. The camera-independent variant that is meaningful (shuttle motion
  relative to the hitter) is already in v3b. Not run.
- Z (pre-registered): Zenodo 14677727 / AICUP 2023 clips (CC BY 4.0 record; 720p30 fixed high rear camera; HitFrame = contact
  frame, hitter A/B with image positions). 300 of the 800 labelled train clips (seed 11) through the same pipeline as the
  ShuttleSet clips. Side per hit: near if HitterLocationY > DefenderLocationY (image), else far. No time shift unless
  estimate_offset gives |median| >= 2 frames (same rule as F).
  Z1 (broadcast TCN): R3 protocol (grouped 5-fold by ShuttleSet match, inner threshold choice), arm Z adds the AICUP clips to
  every training set; harness first, ship for the broadcast profile only if the production-path per-match CI > 0.
  Z2 (own scorer): the v3b recipe + AICUP clips in the ShuttleSet train set vs the shipped v3b (+B2) on the 25 own videos,
  same gates. AICUP val/test clips are not used.

## Hard-view videos from the court thread (pre-registered 2026-11-29 ~05:50 UTC, before any of their results)
- Videos: court_v1 courts own_20260302_01, own_20260302_05, own_20260312_01, own_20260420_0255/0256/0257, own_20250720_3505
  (+ later batches, same handling). First 600 s of each (inside the court thread's checked span). Pipeline as the 8 v11 videos
  (claude/train-v12 code, own batch config + own profile incl. B2); each court time segment's homography used for its frames.
- Labels as v11 (every candidate row, refine, independent 10% second pass), rallies pre-labelled in order of hit-score entropy
  (rule J; the labelling itself is unchanged).
- Use (a), reported separately: per-video and pooled hit F1 of the shipped pipeline (v3b + B2, full scorer model since none of
  these videos is in any training set) = the "hard-view" set. No decision depends on (a); it is a measurement.
- Use (b): these videos join the own LOVO pool (as additional held-out videos and training videos) for every later scorer
  retrain from this point (Z2 and later); the ship rule then applies to the enlarged pool, with the hard-view subset reported
  separately. A-court stays dropped (reason above), so (b) applies to Z2 first.

## Split amendment (2026-11-29 ~17:40 UTC; audit docs/train_v12/AUDIT.md; before Z2 and before any hard-view labelling)
- LOCKED TEST: the 0820 hall (own_20250820_7695/7696/7697/7698; caveat: scripts/err.py already looked at them, and their v11
  numbers were reported), hard-view own_20260312_01, own_20260420_0255/0256/0257, own_20250720_3505, and future court batches
  from new sessions. test_secondary: own_20260302_01, own_20260302_05 (same session as dev 0302_06/07).
- DEV: everything else: the old 17 (incl. qa6), the 0529 "fresh" videos (renamed dev: 0009 is DJI_0009, a main-era tuning
  video; fresh window 1 lies inside its tuning clip), 0310_03, 0310_06, 0302_06, 0906_0623.
- Hard-view use (b) is withdrawn: no test video enters any LOVO pool. Z2 and every later arm train and tune on DEV only.
- Manifest evaluation/own_split.json (split + session per video); amateur_hits.load_truth and train_v11/scripts/tune.py
  refuse test keys unless RALLYIQ_SCORE_TEST=1 (the once-per-round scoring).
- Test labels: dense manual pass incl. serves + independent second pass, frozen with a sha256 before any arm is scored.
  Scored once per round, no error analysis on test; reported per session with a session-level bootstrap.
- Gates from now on: dev nested LOVO CI > 0 (dev = the 25 minus the 0820 hall, i.e. 21 videos) + the locked test reported
  (not tuned on). The fresh "not lower" gate is retired; fresh is reported as dev with window 1 of 0009 dropped.

## Z under the split (2026-11-29 ~22:15 UTC, before any Z result)
- Z label check: estimate_offset on 60 AICUP clips: median candidate-label gap 0.0 frames -> no shift.
- Z2 trains on DEV labels only (labels/own_dev_train.json) + ShuttleSet + 300 AICUP clips; compared with the shipped v3b on the
  21 dev videos with the dev-only rule (nested LOVO, per-video CI > 0) and per session; the locked test is not scored for it.
- Z1 as pre-registered (ShuttleSet grouped 5-fold by match; repeated matches counted in the bootstrap).

## v13 pre-registration (2026-11-29 ~22:15 UTC; DEV only; before any v13 result)
Protocol for every item: DEV videos only (evaluation/own_split.json); any parameter chosen by nested leave-one-SESSION-out
(each held-out session's videos scored with the value best on the other sessions); per-session table + session-level
bootstrap (5,000) of the pooled dev F1 difference vs the current own pipeline (v3b, own profile). Ship only if CI > 0;
the locked test is scored once at the end of the round for whatever ships.
- F (rally split at serve anchors): split a detected rally at a gap > T_gap without a predicted hit when, inside the gap,
  one player stands still (foot speed < 0.3 m/s) inside a service box and the opponent inside the diagonal box for >= 0.4 s
  (RTMO foot_court points); the hit after the gap is then the first hit of a new rally (serve). T_gap chosen in {2.5, 3.25, 4.0} s
  (nested). Measured on hit F1 and on rally boundaries (rally count error vs labelled rallies where windows allow).
- B3 (pose-only timing): weighted joint speed s(t) = 0.5 wrist + 0.3 elbow + 0.2 shoulder (body heights/s, max over the
  candidate's side players); new scorer-free rule: move each predicted hit's time to the s(t) peak within +-w ms when the
  peak is >= q x the rally median (w in {80, 120} ms, q in {2, 3}, nested). Compared with the same rule on pose_hits.swing_curve.
- I (rally-length prior): flag rallies whose predicted hit count is < 0.5 x duration_s; in them admit the best candidate
  in each gap > 2 s with scorer prob >= p_low (p_low in {0.15, 0.2}, nested).
- G (audio): skipped unless it differs from train_v8 J/J2 (which already used SuperFlux onsets > 2 kHz with the measured
  +86 ms median offset): planned difference = per-video offset estimated from high-confidence hits + onset-match features in a
  post-rule (no retrain). Pre-registered as G-post: drop a predicted hit with scorer prob < 0.5 when no onset lies within
  +-60 ms of (t + video offset), only for videos with audio; no parameters.

## Locked test labels frozen (2026-12-12 ~02:40 Los Angeles time, before any scoring on them)
labels/test_hardview.json (train_v11 folder; 7 videos 3505, 0255, 0256, 0257, 0312_01, 0302_01, 0302_05; 956 hits incl. 425 sure,
186 unsure_hit ignored, 1,056 not_a_hit) sha256 3aee1123cb36a316a1a307b60bcffe7b9dc3786c7219a62de23e9513001fc370.
Scored once per round (RALLYIQ_SCORE_TEST=1), only for whatever ships.

## v14 pre-registration (2026-12-12 ~10:15 LA, dev only; locked test already scored this round)
Miss diagnosis on dev (scripts/miss_diag.py, miss_diag2.py; shipped v3b, 21 videos): 167 missed true hits. 101 have no candidate
at all even at conf 0.01 (100 of them inside a detected rally, 92 with >= 9 shuttle detections within +-0.3 s), 66 have a
candidate the scorer rejects (median prob 0.23). Relaxing generation (turn 20 deg, speed ratio 1.15, NMS gap 180 ms) gives a
candidate for 28 of the 101; NMS gap 120 ms alone for 16.
- K1 (candidate generation, bundled v3b scorer unchanged): grid min_turn_deg {35, 25}, speed_jump_ratio {1.8, 1.4},
  min_hit_gap_ms {280, 200} (8 configs incl. shipped); config chosen by nested leave-one-session-out on dev F1; ship rule as
  before (dev per-video CI of the gain > 0 and session CI > 0). No other configs after seeing results.
