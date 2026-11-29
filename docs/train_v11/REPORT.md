# RallyIQ train-v11: more own videos (whole-video labels) + more training data (2026-11-27 → 29)

Branch `claude/train-v11` = `claude/train-v10` + docs/scripts/labels only. **No model or code change shipped** this round: every
pre-registered retrain lost to the shipped v3b scorer. Work folder `~/Desktop/RallyIQ/train_v11/` (PLAN.md with all
pre-registrations, LOG.md with every step and the DECISIONS list); data on the T7 under `/Volumes/T7/RallyIQ_training/`.
Fresh set test-only (not reached: no arm passed), qa6 untouched (labels unchanged, nothing selected on it).

## What was added

| item | size | where |
|---|---|---|
| 8 never-labelled own videos, **whole length**, every candidate row checked (P/L/R/G rows, 1,752 rows, 962 hits) | 7695/7696/7697/7698 (new hall, iPhone), 0302_06 (doubles), 0310_03, 0310_06, 0906_0623 | labels/v11_new.json, raw lines labels/raw/, sheets review/sheets/ |
| 10% independent second pass (201 rows, all 8 videos) | hit/no-hit 169/176 decided rows (96%); contact time within 0.15 s 99/101; side 101/101; hitter 100/100; stroke 75/94 (sure-sure 43/45) | labels/pass2/, scripts/agree.py |
| FineBadminton-20K (Apache-2.0 card; BWF broadcast video, research use) | 70 matches, 43.4 GB; 112 training clips / 1,472 hits built from 56 matches that share no player pair with ShuttleSet | /Volumes/T7/datasets/FineBadminton, /Volumes/T7/RallyIQ_training/cache/finebadminton |
| Zenodo 14677727 "A New Perspective for Shuttlecock Hitting Event Detection" (CC BY 4.0; AICUP 2023 clips, research use) | 14.5 GB, 800+169+230 clips with hit events | /Volumes/T7/RallyIQ_training/datasets/zenodo_14677727_hit_event (not used yet) |
| ShuttleSet viewpoint augmentation (C) | 176 synthetic copies (camera rotation + detection loss) | /Volumes/T7/RallyIQ_training/train_v11/aug |

Video rescue (A): 0 of the unlabelled wood-floor / corner-view videos rescued by me (LOG.md: net-line cameras, crowded team
practice, 3-4 collinear courts in the With-Toby videos; lens distortion there turned out small). `CLICK_ME.md` lists 8
positions (~10 min of corner clicks, est. ~1,900 hits) that would rescue them; no clicks yet.

## Results (all pre-registered; hit F1, nested dead-ball models, per-video bootstrap 5,000)

| arm | all 25 own | old 17 | new 8 | qa6 | shipped? |
|---|---|---|---|---|---|
| shipped v3b (LOVO models; videos it never saw: full model) | 0.8786 | 0.8604 | 0.8890 | 0.6920 | stays |
| H: v3b recipe retrained on old + new labels | 0.8711, CI [-0.018, +0.002] | 0.8518 | 0.8823 | 0.6610 | no |
| C: H + rotated/degraded ShuttleSet copies | 0.8721, CI [-0.014, +0.001] | 0.8508 | 0.8845 | 0.6639 | no |
| F2: H + FineBadminton clips | 0.8684, CI [-0.021, -0.001] | 0.8496 | 0.8794 | 0.6580 | no |
| F1: broadcast TCN + FineBadminton (grouped 5-fold by ShuttleSet match, 43 matches) | R3 0.8626 → 0.7653, CI [-0.116, -0.078] | | | | no |

Findings:
- The shipped pipeline already reaches **0.889 on the 8 new videos it never saw** (0.92-0.95 on the iPhone hall, 0.73-0.78 in
  the wood-floor gyms). More own labels did not make a retrained scorer better, even on the new videos themselves: the
  v3b recipe's run-to-run / data variance (~0.01) is as large as the gains on offer. More data of the same kind is not the
  bottleneck for the scorer.
- FineBadminton's hit times are segment starts, not contacts (median +1.9 frames vs the shuttle's turn, with per-hit spread);
  as training targets for a ±1-frame sequence model they hurt badly.
- The new whole-video labels are the main lasting output: 962 checked hits from 8 videos and 2 new halls, published for the
  other threads in `/Volumes/T7/RallyIQ_training/DATA_INDEX.md`.

## Infrastructure
- Runner `/Volumes/T7/RallyIQ_training/queue/runner.py` (jobs.json / state.json, caps 2 CPU + 1 GPU, resumes after unplug).
- `~/Desktop/RallyIQ/fetch_dataset.sh NAME` (registry on the T7; writes only under datasets/NAME). Allow rule (if sam wants
  unattended downloads): `Bash(bash /Users/mac/Desktop/RallyIQ/fetch_dataset.sh *)`.
- Folder move option A: train_v3..v10 data on the T7 (~9.2 GB freed), every swap in archive/MOVE_LOG.md (reversible);
  code and git stay on the Desktop. train_v11 runs/ckpt not moved yet.

## Public data (sources and licences: /Volumes/T7/RallyIQ_training/datasets/DATASETS.md, CANDIDATES.md)
Used: ShuttleSet (MIT repo), FineBadminton-20K (Apache-2.0 card, BWF video), Zenodo 14677727 (CC BY 4.0). Not used (no
licence): VideoBadminton, Drone_BD_ControlArea, kwyoke/Badminton-hit-detection. Pending sam: HeartFlow CC BY YouTube videos
(the download was blocked by auto mode; one-line yt-dlp command in LOG.md).

## Proposed for pipeline owners (not changed here)
- Decode each video once (the pipeline decodes three times).
- TrackNet as FP16 Core ML on the Neural Engine (~7x on M-series); avoid INT8 for the shuttle model. (Tracking thread.)

## DECISIONS
See LOG.md "DECISIONS" (data choices, review split, refine policy, rescue stop, licences, augmentation design, folder move,
runner caps, v12-C dropped as not applicable, v12-D skipped for licence).

## Next (v12, pre-registered in PLAN.md)
A-court (court-plane direction features, retrain) and B2 (one hit per swing segment, post-rule on v3b); then the Zenodo hit
clips (the only public set with contact-level labels from a fixed camera) as a held-out/extra set; HeartFlow once sam's
download lands; clicked videos when they arrive.
