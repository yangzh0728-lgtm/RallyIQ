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
