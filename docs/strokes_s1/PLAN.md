# strokes_s1 plan (stroke type classifier; started 2026-11-28 08:10 UTC)

Branch claude/strokes-s1 from claude/train-v10 (fc0ba15, PR 91). Work folder /Volumes/T7/RallyIQ_training/strokes_s1
(repo/ worktree, scripts/, ckpt/, logs/, LOG.md). Python: ~/RallyIQ-app/.venv (torch + MPS + sklearn), PYTHONPATH=repo.

Rules (as train_v7-v11): pre-register here before looking at a result; fresh set (own_20260529_0005/0007/0009, 78 typed
strokes from train_v8) is TEST ONLY; qa6 untouched; ship only if the per-video bootstrap CI of the gain is > 0, fresh not
lower, and ShuttleSet / broadcast behaviour unchanged (own profile only) or not lower.

Current production (profile own): court_v2 x strokes_v3 (geometric mean) + own residual (rise/fall/oh/first, L2 0.003,
unsure weight 0.5, fitted on 240 train_v4 rows). Previously reported: trusted LOVO 76-77%, fresh 55.6%.

## Data
- Own labels: train_v11 labels/amateur_v11_eval.json, 17 videos (11 old windows + 6 new whole videos), 842 typed strokes,
  442 marked stroke_sure ("trusted"). Labels by Claude (v11 second pass: stroke 38/46 agree, 22/22 where both sure).
- Rows: scripts/rows.py, events with the own batch settings (AMATEUR_BASE) on the train_v11 pipeline runs, labels matched
  to the nearest shot within 0.3 s -> ckpt/rows_v1.pkl.

## S: residual refit on the larger set (pre-registered in train_v11/PLAN.md, run here)
- Candidate: shipped residual recipe refit on all 17 videos' rows; baseline arm: same recipe on the 11 old videos' rows only.
  Both LOVO over the 17 videos (each video's model never saw it), scored on trusted rows; fresh with each arm's all-video fit.
- Also reported: the bundled production residual (no refit) on the same rows (the 6 new videos are unseen by it).
- Ship if LOVO CI > 0 and fresh not lower.

## Next arms (each pre-registered below before it is run)

### S result (08:40 UTC): not shipped
prod trusted 84.1% (323/384), all typed 72.2%; S refit 84.9%, CI vs prod [-0.029, +0.052]; fresh 55.6% = 55.6%.
Caveat found: the v11 review sheets showed the production stroke guess; on the 6 new videos labels agree with the guess
88% of the time (= its measured accuracy). Every later comparison on these labels favours the current model.

## B: blind relabel (pre-registered 08:45 UTC, before any blind label exists)
- One sheet per row (scripts/blind_sheet.py: hitter close-ups at -0.2/-0.07/0/+0.13 s, contact + next-hit wide views with
  the shuttle track, hitter side / shot number / time to previous and next labelled hit). No model output, no earlier label.
- Two independent Claude passes (different batch groupings), 12 classes + unknown, sure/unsure. Items where the passes
  differ get a third blind label; consensus = label with >= 2 votes; "blind trusted" = both passes agree and both sure.
- Primary benchmark from here on: blind-consensus labels, own rows (17 videos), LOVO; fresh blind labels test only.
  The old labels stay as a secondary report.

## V: hitter-crop image features (pre-registered 08:45 UTC)
- crops.py: 7 hitter crops -200..+200 ms; emb.py: frozen DINOv2 ViT-S/14 (timm vit_small_patch14_dinov2.lvd142m,
  Apache-2.0) CLS + mean-patch per frame.
- Model: residual-style logistic layer on top of log p(prod) with PCA-reduced crop features (PCA fitted inside each fold),
  L2 chosen by inner LOVO. Same LOVO / CI / fresh rules; compared with prod on blind-consensus labels.
