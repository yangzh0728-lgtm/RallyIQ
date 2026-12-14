# strokes_s1 log

- 08:15 UTC rows_v1 (rows.py): own 731 rows / 384 trusted, fresh 63 / 23. prod trusted 84.1%, all 72.2%, fresh 55.6%.
- 08:40 S (pre-registered): refit 84.9% vs prod 84.1%, CI [-0.029, +0.052]; fresh equal. Not shipped.
- Anchoring: v11 sheets showed the production guess; new-video labels agree with it 88%.
- Blind sheets: review/blind/<i>.jpg (794) + items.json. Crops: ckpt/crops_v1b (794 x 7 x 224^2). DINOv2-S embeddings:
  ckpt/emb_dinov2s.npz.
- 21:05 pilot blind labels (rows 0-19, workflow wf_de1268e8-494): A/B agree 19/20 -> labels/blind_pilot.json.
- 21:10 full blind run rows 20-793: workflow run wf_b7d0264a-914 (resume with the same script + args {from:20,to:794,batch:10}).
- rows_v2.pkl (rows.py with all shots per video for context features) building.
- 2026-11-28 PR #96 opened (residual on blind labels). Next: blind sheets for new rows_v2 rows -> review/blind_v2, then same workflow.
- blind v2 labelling: workflow run wf_8bc90333-b95, args {dir: review/blind_v2, ranges [[588,731],[874,1066]], batch 10} (rows_v2 indices)
- 2026-12-12 C (rally context): RC 88.2% vs R 89.0% trusted (CI [-2.3, +1.1]), all 68.9 vs 71.5 (CI < 0); fresh equal. Not shipped.
- 2026-12-12 P: fb_emb.py running (RTMO on CPU; CoreML provider fails), ~2 min/video; then scripts/fb_transfer.py
- 2026-12-12 fb_emb crashed at a hit without start_frame after 21/70 videos (fixed, resumed -> logs/fb_emb2.log). Preliminary transfer on 21 videos: FB crop classifier only 33.9% on held-out FB matches, 16.5% on own; RF 89.3 vs R 87.8 trusted, CI [-3.0, +4.6]: no pass. Full rerun queued (after_fb.sh).
- 2026-12-12 P full (70 videos, 20,597 FB hits): FB crop classifier 40.3% on held-out FB matches, 12.8% on own; RF 89.3 vs R 87.8 trusted CI [-0.7, +3.9], fresh 65.6 < 67.2: not shipped.
- 2026-12-12 G: GB alone 92.2% trusted / 75.4% all / fresh 73.8%; blend RG 91.2 / 76.0 / 73.8 vs R 89.0 / 71.5 / 68.9. RG-R trusted CI [-0.3, +4.7] (pre-registered rule needs > 0) -> not shipped yet; all-rows CI [+2.4, +6.9]. Next: confirm on more blind-labelled videos.
