# STOPPED 2026-11-29 (23:40 UTC, on sam's request)

**Finished**
- v11: 8 new own videos labelled whole-length (962 hits, 10% second pass); H / C / F2 / F1 retrains all lost to v3b; nothing shipped.
- v12 audit: locked split (evaluation/own_split.json), test guard in amateur_hits.py, B2 one-swing merge kept off (dev CI [0.0000,+0.0052]).
- v13 on DEV only: I 0.8490 -> 0.8418 (CI [-0.011,-0.002]), B3 0.8490 -> 0.8474 (CI [-0.011,+0.003]), G-post lost; none shipped. Z2 retrain finished (not yet scored).
- Locked-test hard-view videos (3505, 0255, 0256, 0257, 0312_01, 0302_01, 0302_05): dense pass incl. serves done for all rows
  (2,474 lines; 1,002 hits) -> train_v11/labels/raw/<KEY>.txt (T7). Refine sheets (75 gap/missed rows) and 10% pass-2 sheets (249 rows) built.
  NOT scored, not frozen yet.

**Interrupted**
- Z1 (broadcast TCN + AICUP, runner job z1_feats_kf): features built, final step crashed on a SyntaxError in
  train_v11/scripts/kf_ac.py line 66 (unclosed parenthesis). Marked failed_or_stopped in queue/state.json.
- Runner (pid 15156) stopped with kill; no runner child jobs left. Downloads: none running (HeartFlow still pending sam's yt-dlp command).
- Test labels: refine pass and independent second pass not run; sha256 freeze not done.
- v13 F (serve-anchor rally split) not started.

**Resume steps**
1. Fix kf_ac.py line 66, re-queue z1_feats_kf (runner: `cd /Volumes/T7/RallyIQ_training/queue && nohup python3 runner.py &`), check with match_boot.py.
2. Score Z2 on dev (21 videos, labels/own_dev_eval.json, session bootstrap) vs v3b.
3. Test labels: label review/sheets/<KEY>__refine (refine lines -> labels/raw/<KEY>.refine.txt) and <KEY>__pass2
   (independent, -> labels/pass2/), run scripts/agree.py, then convert.py -> labels/test_hardview.json and record its sha256 in
   PLAN.md before any scoring. Score test once per round only (RALLYIQ_SCORE_TEST=1). Sub-agents: Read-only, return text; I save it.
4. Sheets need ~/RallyIQ/.venv/bin/python (system python3 has no cv2).
5. v13 F, then REPORT for v12/v13.

# train-v11 log (started ~22:00 UTC 2026-11-27; claude/train-v11 from claude/train-v10 fc0ba15). Plan: PLAN.md.

## Step 1: candidates
- T7 mounted, read only. Unlabelled own videos listed from ~/Desktop/RallyIQ/videos_2026_status.csv + T7 folders (cand/grid*.jpg).
- Usable court (verified by overlay at 4 times, courts/checks/): own_20260310_03 / _06 (sam's clicks p02/p04),
  own_20260302_06 (existing Claude doubles court), own_20260906_0623 (SIFT transfer from 0621's points),
  own_20250820_7695 (my fit: 4 line intersections + 2 net-post feet, ICP snap to paint, residual 0-2 px on lines),
  7696/7697/7698 (SIFT transfer from 7695 every 10 s; same hall, same camera spot).
- Rejected: Rowland 0312_*, Wilson 0319/0420, Walnut 0320/0324 others, practice 0250-0253, Fairmont 0302_01/03/04/05,
  Diamond Bar 0310_02/04/05: wood floors with overlapping lines, auto calibration failed and sam skipped all of them as
  "too hard" on the click page; my attempt on 0312_03 could not identify the lines reliably. With Toby IMG_35xx: ultra-wide lens
  distortion (a homography fit on 7 points leaves 120-130 px residuals). Wilson 0233: crowded team practice. 0324_0243:
  moving camera. Short (< 60 s) and first-person clips skipped.
- Sources: 1080p H.264 (transcodes from ~/rallyiq-data/own/full stream-copied; iPhone/4K re-encoded with videotoolbox) in src/.

## Review method pilot (before labelling the new videos)
- Tools: scripts/items.py (P/L/R/G rows), scripts/sheet.py (4 panels per row, 6 rows per sheet), REVIEW_PROTOCOL.md.
- Pilot on own_20260906_0617 (already labelled in amateur_v9 windows; reviewer did not see those labels): 51 rows.
  Inside the v9 windows: 13 of 13 v9 hits found (times within 0.15 s); 1 extra hit (63.76, v9 says not_a_hit; on the sheet the
  rising track has no swing: I side with v9 -> protocol now requires a racket at the shuttle). Not-a-hit rows agree.
  Strokes agree on 8 of 13; disagreements are serve length (2, sheet shows a high serve: pilot looks right) and lift/drive,
  drop/clear (1 each). 17 of 26 hits marked unsure:stroke -> strokes from the rear camera stay mostly "unsure", as in v9.
- One hit had no row (noted by the reviewer) -> protocol: `missed_hit` lines, refined on a second sheet.

## Step 1 runs (resumed 2026-11-28 ~07:00 UTC)
- Batch (4 parallel) finished 6 videos: 0302_06 (doubles, 39 pipeline hits), 0310_03 (players stage nearly empty:
  players_both_frac 0.003, so hitter ids are mostly missing there), 0310_06, 7695, 7696, 7697 (108-119 hits each).
- 0623 and 7698 failed in the shuttle stage ("MPS command buffer ... victim of GPU error/recovery": 4 GPU jobs at once);
  re-run 2 at a time (runs/E, runs/F).
- Review rows: P/L/R/G 111-253 per video, sheets in review/sheets/<KEY>/; 10 review agents (one per <= 21 sheets), each
  given REVIEW_PROTOCOL.md and only the sheets/items (no prior labels).
- inputs/ = inputs_C (old 17, symlinks) + new runs; harness scripts/tune.py reproduces v7 exactly on it:
  v3b all 0.8604 / other 0.9102 / qa6 0.6920.
- Refine pass (30 gap/missed-hit rows, frames at -0.3/-0.1/+0.1/+0.3): 26 hit, 3 not, 1 unsure. Follow-ups fixed by me in
  labels/raw/own_20260310_06.txt: row 2 -> hit 4.20 (P2 lift); rows 32/33 (36.17/36.80) -> unsure_hit (full frames show the
  near player walking, racket down; detections likely from the neighbouring court).
- 10% second pass (119 rows, random per video, seed "11-<KEY>", independent reviewer that saw only the sampled rows, each row on
  its own): hit / no-hit agreement 97 of 97 rows that both passes decided (22 rows: one or both passes unsure); on the 51
  common hits contact time within 0.15 s 51/51, side 51/51, hitter id 51/51; stroke 38/46 (83%) where both typed it, 22/22
  where both marked the stroke sure. Caveat: both passes are Claude reviewers (correlated errors possible); sam's spot-check
  is the independent check. (ckpt/agree_pass2.txt)
- Fresh-set harness check: scripts/tune.py on train_v6 d_run inputs + labels/fresh_d.json reproduces v7 fresh 0.8208.
- Production pipeline (v3b, bundled models) on the first 6 new videos vs the new labels: F1 0.874
  (7695 0.919, 7696 0.951, 7697 0.943, 0302_06 0.738, 0310_06 0.727, 0310_03 0.779).

## A: rescuing videos without a court (2026-11-28, after sam's "增加训练内容")
- With Toby IMG_3504-3507 (~45 min, iPhone 1080p30): plumb-line check (white-line mask, undistort grid k1 in [-0.5, 0.1],
  Hough length score) gives no consistent k1 across the 4 files (best k1 0.00 / -0.50 / -0.20 / -), and the long floor lines
  near the left edge measure straight (slope -1.70 vs -1.69 along 450 px). So lens distortion is small; my earlier diagnosis
  (130 px residual) came from wrong line identities. The real problem: a diagonal corner view over 3-4 side-by-side courts
  whose baselines are collinear; the automatic post fitter (fit_court_posts.py, 62k hypotheses) and my hand reading both
  give inconsistent assignments (rescue/toby/). Not rescued; no undistort step added (not needed for these files).
- Diamond Bar 0310_02/04/05: floor-only SIFT transfer from 0310_03/06 courts finds 3-13 inliers (unusable); frames show the
  camera on the net line beside a post with players on both sides and people sitting on court (rescue/g_0310_04.jpg).
- Walnut 0320_0237: crowded team practice (10+ people on and around 3 courts); 0239's court does not transfer (other gym end,
  5 floor inliers). practice 0251: camera at the net post looking along the net (rescue view in courts/g_own_20260322_0251.jpg),
  near/far halves are left/right of the image: the pipeline's side model does not apply.
- Fairmont 0302_01/03/04/05 (blue tape courts like the labelled 0302_07): floor-only SIFT transfer of hs0302_07 gives 6-8
  inliers; the post+line fitter with the blue-tape mask finds no consistent hypothesis on 0302_05 (diagonal view, singles
  court partly hidden behind spectators' chairs).
- Not examined closely (thumbnails only, cand/grid1-2.jpg): Rowland 0312_01/02, Wilson 0319_0232/0234/0235, 0420_0255-0257,
  Walnut 0320_0236/0238, 0324_0240/0242, practice 0250/0252/0253. Thumbnails show the same kinds of view (crowded team
  practice, sideline / net-line camera, overlapping basketball lines); I stopped after the closer checks above all failed.
- Result: 0 rescued this round. Honest limit: these need sam's eye on which court is being played (or 4 clicks per video).

## C: augmented ShuttleSet clips built (scripts/aug_ss.py, seed 11)
- 88 succeeded train clips x 2 copies -> aug/ss_train_aug (266 clips incl. originals; 174 MB). Shuttle points kept after rotation +
  loss: ~55-75% of the original. Loader check (learn_hits.load_clips + collect): candidates and recall ceiling unchanged in
  kind (st02_set1: 15/17/14 candidates, ceiling 9/10 in all three). Calibration consistency: H_new maps the moved corners
  back to (0,0)/(6.1,0)/(6.1,13.4)/(0,13.4) exactly.

## Storage (sam's rule 2026-11-28: all local data on the T7)
- T7 layout: /Volumes/T7/RallyIQ_training/{videos, datasets, cache, ckpt, train_v11}. Copied with rsync, md5 checked
  (videos) / diff -r (other folders), then the Desktop folders were replaced by symlinks: src -> videos/train_v11_src,
  review/labels/courts/aug/cand/rescue -> train_v11/<same>. runs/ and ckpt/ move after the running jobs finish.
  Code (git worktree repo/) and small text (PLAN/LOG/scripts) stay on the Desktop.
- FineBadminton: dataset card + file list in /Volumes/T7/datasets/FineBadminton (KB); the 43 GB download itself was refused
  twice by this machine's auto-mode permission classifier; script ready: fetch_finebadminton.sh (resumable, manifest).

## Unattended operation (2026-11-28 08:10 UTC)
- Runner: /Volumes/T7/RallyIQ_training/queue/runner.py (nohup; jobs.json / state.json; logs in /Volumes/T7/RallyIQ_training/logs).
  Queued: v11_H_retrain, v11_C_retrain (need labels/amateur_v11_train.json, written by me after the final label check).
- Archive copy of train_v3..v10 data (not repo/) to /Volumes/T7/RallyIQ_training/archive/ (logs/archive.log); Desktop untouched.
- RESUME CHECKLIST: read this LOG, queue/state.json, logs/*.log, runs/E,F/run.log, collect_*.log, FineBadminton download.log,
  click/clicks.json (sam's court clicks).
- External survey (ckpt/external_survey.md, copy in /Volumes/T7/RallyIQ_training/EXTERNAL.md): ranked 1) audio onset feature
  (already tested in v8: no gain), 2) TrackNetV3 tracker (tracking thread's scope), 3) AdaSpot fine-tune (CUDA only). Nothing
  new to run on this Mac for hit detection from it right now.
- yt-dlp 2026.10.26 (Homebrew) already installed. HeartFlow CC BY videos (3 chosen, licence re-checked 2026-11-28 08:20 UTC):
  download and helper script both refused by auto mode; sam has the one-line command. DATASETS.md has the attribution rows.
- Zenodo 14677727 (hit-event clips, CC BY 4.0, 14.5 GB) downloading via ~/Desktop/RallyIQ/fetch_dataset.sh.

## DECISIONS (one line each: chose / instead of / why)
- Videos: 8 with a verifiable court / instead of 10 with guessed courts / a wrong court corrupts both pre-labels and features.
- Long videos: first 600 s labelled (0623 later re-run in full, 885 s) / instead of whole files / keeps the review load ~200-430 rows per video.
- Review split: one agent per <= 21 sheets, each sees only its sheets + items, never prior labels / instead of one reviewer per video / parallel and independent; the 10% second pass is a separate agent that sees one row at a time.
- Gap / missed hits: refined on finer sheets (-0.3..+0.3 s) before use; unrefined ones become unsure_hit (ignored) / instead of using rough times / scoring tolerance is 0.25 s.
- Rescue (A): stopped after 6 close checks failed; asked sam for clicks (CLICK_ME.md) / instead of guessing courts / same reason as above.
- Public data (B): no VideoBadminton / Drone_BD (no licence); FineBadminton (Apache-2.0 card) and Zenodo 14677727 (CC BY 4.0) downloaded / licence first.
- Augmentation (C): camera-rotation homography + detection loss only / instead of court-space re-projection / shuttle height is unknown, rotation is exact.
- S (stroke residual): handed to the strokes thread unrun / scope change from sam.
- HeartFlow pilot: 3 videos (~4 h; Tokyo Badcox, Tokyo Ahiru-dan, Vancouver ERSC = 3 venues) / instead of 5 / smallest set that spans venues; scale up only if they help hit F1.
- Folder move: option A, frozen rounds v3..v10 one at a time (verify sha1 per subtree, keep subtrees that contain symlinks on the Desktop), train_v11 data last after its jobs finish / instead of moving everything / exFAT has no symlinks; code and git stay on APFS.
- Runner caps: 2 CPU jobs + 1 GPU job; my nohup jobs keep OMP threads 1-3 / Mac is shared with other threads.
- 2026-11-28 ~08:30 UTC (usage limit): 0623 labelled (440 lines, all 435 rows); refine + 10% pass-2 agent for 0623 running.
  7698 pipeline still running (runs/F). NEXT ON RESUME: harvest labels/raw/own_20260906_0623.refine.txt + labels/pass2/,
  run scripts/agree.py; when 7698 finishes: items -> sheets -> 2 label agents -> refine -> pass2; then build
  labels/amateur_v11_train.json (v6_newids + convert.py of all 8) -> the runner starts v11_H/C retrains automatically;
  evaluate with scripts/tune.py (cfg: v3b vs scorer_dir ckpt/lovo_H / lovo_C) + tboot, fresh with labels/fresh_d.json.
- DECISION: v12 item D (kwyoke dataset, no licence) skipped / instead of eval-only use / sam's own rule says licensed data only
  (the coordinator's eval-only suggestion conflicts with it; sam can override).
- 2026-11-28 ~09:30 UTC: labels/v11_new.json = 8 videos (1,752 rows; refine for 0623/7698 pending, their unrefined gap/missed
  hits are unsure_hit = ignored). amateur_v11_train.json (v6_newids + 8) and amateur_v11_eval.json (v6 + 8) written -> runner
  starts v11_H / v11_C. (A first write with only 6 videos existed for ~1 min; renamed before the runner picked it up: state
  still pending.)
- 2026-11-28 21:01 UTC: runner started v11_H_retrain and v11_C_retrain (labels/amateur_v11_train.json, 19 own videos + qa6).
  fb_build done overnight: 112 FineBadminton clips (1,472 hits) in /Volumes/T7/RallyIQ_training/cache/finebadminton.
  Zenodo 14677727 assets.zip complete (14.46 GB). HeartFlow: not downloaded (sam's command not run yet). No court clicks yet.
- 0623 refine/pass-2 agent stopped (stuck on an ffmpeg permission prompt); 7698 refine not written (pass 2 done). Unrefined
  gap/missed hits of both stay unsure_hit (ignored in scoring and training). 0623 pass 2 redone by a Read-only agent.
- Second pass so far (7 videos, 201 rows): hit/no-hit 169/176 decided rows (96%), time within 0.15 s 99/101, side 101/101,
  hitter 100/100, stroke 75/94 (sure-sure 43/45). Disagreements are mostly GAP rows (4 coarse panels): 4 of 7.
## DECISIONS (cont.)
- Unrefined gap/missed hits kept as unsure_hit / instead of guessing their time / ignored rows cannot bias training.
- Stopped the agent waiting on a permission prompt and re-ran its check Read-only / instead of waiting for sam.
- v12-D (kwyoke, no licence) skipped / sam's licensed-data rule.
- Speed ideas (single decode, Core ML FP16 TrackNet): not changed in shared pipeline code this round; noted for pipeline owners.
- F label alignment (pre-registered rule): learn_hits.estimate_offset on 40 FB clips: rule candidates a median 1.89 frames
  after the FB start_frame (ShuttleSet clips: -1.0, as before) -> all FB hit times +2 frames (67 ms), in both label folders.
  Leakage guard kept 56 of 70 FB matches (14 share a player pair with ShuttleSet). F2 queued in the runner after H.

## H / C / F2 results (pre-registered; tune.py, nested dead-ball models, 25 own videos = old 17 + new 8)
| arm | all 25 | old 17 | new 8 | qa6 |
|---|---|---|---|---|
| shipped v3b (LOVO lovo_B5; full.json for videos it never saw) | 0.8786 | 0.8604 | 0.8890 | 0.6920 |
| H: v3b recipe on old + new labels (LOVO) | 0.8711 [-0.0175, +0.0024] | 0.8518 | 0.8823 | 0.6610 [-0.065, -0.003] |
| C: H + 176 rotated/degraded ShuttleSet copies | 0.8721 [-0.0144, +0.0008] | 0.8508 | 0.8845 | 0.6639 [-0.045, -0.013] |
| F2: H + 112 FineBadminton clips | 0.8684 [-0.0210, -0.0011] | 0.8496 | 0.8794 | 0.6580 |
-> none ships (all point estimates below v3b, qa6 drops). Even on the 8 new videos, which v3b never saw, models that saw the
other 7 new videos are not better. Fresh set not run (no arm passed the primary rule).
- F1 (broadcast TCN, grouped 5-fold by match, harness decode): R3 arm reproduces v10 exactly (0.8626); + FineBadminton clips
  0.7653, diff -0.0973 CI [-0.116, -0.078] -> not shipped. Likely cause (not tested): FB "start_frame" is a segment start, not
  a contact frame, with a variable lead; a constant +2 frame shift does not fix per-hit timing noise of several frames, which
  the +-1 frame TCN target punishes. Production-path check skipped (harness already far below).

## v12 (branch claude/train-v12 from claude/train-v11 627f69d)
- B2 (pre-registered in the v12 amendment; the 0.45 s swing span chosen when writing scripts/b2.py, before its first run):
  25 own videos 0.8786 -> 0.8808, CI [+0.0004, +0.0046]; qa6 0.6920 -> 0.6979 (not lower); fresh 0.8208 = 0.8208; same-side
  pairs < 0.45 s among 3,761 predicted hits: 15. Production path (events.one_swing_ms=450 via segment_events, tune.py)
  reproduces the harness exactly (0.8808 / qa6 0.6979). ShuttleSet unaffected by construction (own profile only; broadcast
  uses the seq model). -> shipped on claude/train-v12: rallyiq/events/swing_merge.py, EventsConfig.one_swing_ms (default 0),
  own profile 450; tests/events/test_one_swing.py, tests/pipeline/test_profiles.py.
- DECISION: B2 in the own profile only / instead of the default / the gain was measured on own footage; broadcast keeps the
  seq model path untouched.
- B2 fix (coordinator review of b05a0e1): swing_merge renumbered kept hits from 0; the pipeline numbers hits from 1
  (_to_hit, dead_ball, pose_hits, seqhits). Now enumerate(start=1); test expectations 1-based. F1 unaffected (ids only).
- Error analysis of v3b + B2 on the 25 own videos (scripts/err.py): predictions 1,254 on true hits, 89 on not-a-hit rows,
  72 on unsure rows, 25 within 0.25-0.5 s of a hit (timing), 14 elsewhere; misses 144 plain, 34 timing (0.25-0.5 s),
  28 in fast exchanges (< 0.6 s). Timing errors are both early (9) and late (17), no constant bias -> no time-shift rule.
- DECISION: hard-view batch queued right after the AICUP build (runner GPU cap; z_build not interrupted).
- 2026-11-29 ~06:10 UTC (usage limit): hard-view transcodes (7, first 600 s) to the T7 src; courts converted to
  courts/courts_v1 (segment start/end frames as keys); runner job hardview_batch_G (runs/G) queued after z_build.
  NEXT: when runs/G done -> items/sheets/labels (rule J order) -> hard-view F1 (a); Z1/Z2 after z_build.

## Audit 2026-11-29 (docs/train_v12/AUDIT.md) - actions
1. Split amendment (PLAN.md) + evaluation/own_split.json (35 videos: dev 24, test 9, test_secondary 2) +
   amateur_hits.check_split (refuses test keys unless RALLYIQ_SCORE_TEST=1; tests/test_own_split.py). Dev label files
   labels/own_dev_eval.json / own_dev_train.json (old 11 am7 + 0310_03/0310_06/0302_06/0906_0623; qa6 via hits_truth).
2. "fresh" and qa6 are dev; the fresh "not lower" gate is retired. v7 fresh on the frozen v6 labels: 0.798 -> 0.814
   (as quoted by the audit); fresh is reported as dev with 0009's window 1 dropped from now on.
3. Own profile now sets AMATEUR_BASE (swing_veto 0.1, keep_exchange 2700, min_no_hit_rally 2500, landed 0) + test.
   Re-measured through config_from_env(profile='own') alone on the 21 dev videos (LOVO scorers, nested dead-ball):
   v3b 0.8490 (787/108/172), v3b+B2 0.8508 (787/104/172) = identical to the harness.
4. Match bootstrap with repeated matches counted (scripts/match_boot.py; v10/v11 copies fixed in docs): v10 R3 production
   path 0.787 -> 0.811 CI [+0.008, +0.041] (was [+0.012, +0.037]); harness [+0.059, +0.094]; v11 F1 (FineBadminton)
   -0.097 CI [-0.123, -0.074]. Conclusions unchanged; profiles.py / train_v10 REPORT updated.
5. B2 re-stated: 7 false hits removed, 0 true hits lost, 4 of 25 videos change. Dev-only (21 videos): 0.8490 -> 0.8508,
   CI [0.0000, +0.0052] -> NOT > 0 under the new split -> B2 removed from the own profile (code kept, off by default).
   Its risk case (fast same-side doubles exchanges) gets checked on the locked test when it is scored.
6. learn_hits.py train: --out required (no default to the bundled scorer); its OOF rows say "thresholds tuned in-sample".
   events/stage.events_from_artifacts (off-court mask + frame size as the stage) used by the stage, events_tune.py and
   hits_ablation.py; AmClip gets frame_size (no effect on own numbers: frame_size only feeds the seq model).
7. config.py / sides.py: DJI_0009 evidence marked "dev evidence"; train_v6 docs no longer say 0009 was never labelled.
## DECISIONS (cont.)
- B2 off in the own profile / instead of keeping it / under the dev-only split its CI lower bound is 0.0000, not > 0.
- Test labels for the hard-view videos will be a dense pass incl. serves + independent second pass, hashed before scoring.

## v13 (dev only)
- G-post (audio, pre-registered, scripts/g_post.py): 17 dev videos with audio, 6 sessions: 0.8604 -> 0.8029, session-level
  CI [-0.078, -0.041]; every session lower. The estimated per-video offsets came out 0 ms (the onset grid and the hit times
  agree to a frame), so the loss is the rule itself: many true low-confidence hits have no onset >= 4 within +-60 ms (quiet
  contacts: net shots, blocks, far player). Not shipped; G closed for this thread (v8 J/J2 + this).
- Z: 300 AICUP clips built (cache/aicup, 1 label check: median candidate-label gap 0 frames). Z2 (dev-only own labels) and
  Z1 (after runs/G) queued in the runner.
- I (rally-length prior, pre-registered, scripts/i_rule.py): 21 dev videos, 6 sessions, p_low nested by session (0.2 chosen
  everywhere): 0.8490 -> 0.8418, session CI [-0.011, -0.002]; 5 of 6 sessions lower. Admitted low-probability candidates
  in sparse rallies are mostly not hits (sparse rallies are sparse because of pickups/feeds, not missed hits). Not shipped.
- B3 (pose-only timing, pre-registered, scripts/b3.py): hit time moved to the weighted wrist/elbow/shoulder speed peak;
  (w, q) nested by session (80 ms / q 2 mostly): 21 dev videos 0.8490 -> 0.8474, session CI [-0.011, +0.003]. Not shipped
  (the 0529 session loses 0.023: pose peaks on the low far player are noisy). The swing_curve comparison was not run since
  the primary arm did not pass.

## 2026-12-12 (resumed after T7 reconnect; times Los Angeles)
- kf_ac.py line 66 fixed (closing paren was inside the comment); Z1 final step rerun directly (features were already built).
- Z2 dev scoring: scripts/z2_score.py (v3b LOVO vs Z2 LOVO, own profile, nested dead-ball; video + session bootstrap).
- Locked test: refine (75 rows) and independent 10% pass 2 (244 rows) labelled by read-only helpers that returned text.
  Pass-2 agreement on the 7 test videos: decided hit/no-hit 124/144 (86%; v11 videos were 96%); contact time within 0.15 s
  73/76; side 74/76; hitter 63/64; sure strokes 30/30. All 20 hit/no-hit disagreements are pass 2 calling a lone row a hit
  where pass 1 (which saw the neighbouring rows) said between-rally knock-back / serve already on the previous row /
  neighbouring court. I checked each against pass 1's neighbouring rows (rally over, catches, next serve seconds later):
  pass 1 kept on all 20. Pass-2 rows lack rally context; that is the source of the lower rate, not contact errors.
- convert.py -> labels/test_hardview.json, 10 near-duplicates (< 0.25 s) dropped, sha256 in PLAN.md.
- Z2 result (dev, pre-registered): v3b 0.8490 -> Z2 0.8363, video CI [-0.020, -0.005], session CI [-0.017, -0.009]; every
  session lower. Z2 recovers some missed hits but adds about twice the false hits (e.g. 0623: fn 32 -> 26, fp 11 -> 23).
  Not shipped. AICUP clips as extra scorer training data do not help own footage (same story as FineBadminton F2).
- Locked test, scored once this round (scripts/test_score.py, RALLYIQ_SCORE_TEST=1, sha256 checked): shipped v3b + own
  profile, full scorer and dead-ball models (they never saw these videos).
  Hard-view 7: F1 0.817 (tp 746 / fp 124 / fn 210), video bootstrap [0.756, 0.860]; per video 3505 0.895, 0255 0.788,
  0256 0.759, 0257 0.822, 0312_01 0.652 (55 misses), 0302_01 0.818, 0302_05 0.876.
  The 6 older windowed test videos (0529_0003/4/6/8, 0906_0615/0620): 0.701 [0.616, 0.750]. All 13: 0.804 [0.740, 0.844].
  Dev (21 videos) is 0.849, so hard views cost ~3 points; misses outnumber false hits ~1.7 : 1 there.
- Z1 result (pre-registered; broadcast TCN + 300 AICUP clips, grouped 5-fold by ShuttleSet match, 43 matches): r3 0.8626 ->
  ac 0.8704, diff +0.0077, match CI [-0.0027, +0.0178]. CI includes 0 -> not shipped (broadcast profile stays R3).
- 2026-12-12 miss diagnosis (dev, scripts/miss_diag.py + miss_diag2.py): of 167 missed true hits, 101 have no candidate even
  at conf 0.01 (100 inside a detected rally, 92 with >= 9 shuttle detections nearby); relaxed generation reaches only 28 of
  them. 66 have a candidate the scorer rejects (median prob 0.23). The remaining misses need a better shuttle track at the
  contact (tracking thread), not a different scorer.
- K1 result (pre-registered, candidate-generation grid, bundled v3b scorer): dev 0.8490 -> 0.8446 nested, video CI
  [-0.011, +0.001], session CI [-0.015, -0.001]. Looser generation adds more false hits than it recovers. Not shipped.
