# train_v11 review sheets for sam (spot-check)

Labels: every row of every sheet was checked by Claude (REVIEW_PROTOCOL.md). Please spot-check; the 10 most uncertain rows per video come first.
Sheet for row n: `../sheets/<KEY>/<KEY>_NNN.jpg` with NNN = n // 6 (6 rows per sheet, panels -0.2/0/+0.2/+0.4 s).
Uncertainty score: unsure hit 3, second pass disagrees 3, label disagrees with the pipeline (pipeline hit rejected / hit the pipeline missed) 2, unsure hitter or side 1, gap-found hit 1.

## own_20250820_7695 (229 rows, 115 hits)

| row | sheet | t (s) | label | why uncertain | reason given |
|---|---|---|---|---|---|
| 167 | [own_20250820_7695_027](../sheets/own_20250820_7695/own_20250820_7695_027.jpg) | 286.684 | not_a_hit - - - | unsure hit; pipeline hit rejected | P1 lunging back, shuttle continues down beside P1 to the floor at +0.2/+0.4 with no direct |
| 124 | [own_20250820_7695_020](../sheets/own_20250820_7695/own_20250820_7695_020.jpg) | 217.5 | gap_hit far P1 unknown | unsure hit; found in a gap | at 217.57 trail leaves P1's racket rising toward P2, at 217.96 shuttle arrives at P2; coul |
| 5 | [own_20250820_7695_000](../sheets/own_20250820_7695/own_20250820_7695_000.jpg) | 34.33 | hit far P1 lift | unsure hit | trail already rising from P1 racket (low) at -0.2, climbs high toward near back court at + |
| 21 | [own_20250820_7695_003](../sheets/own_20250820_7695/own_20250820_7695_003.jpg) | 57.44 | not_a_hit - - - | unsure hit | after rally end P1 hits shuttle high to relaxed P2 who catches it (passing back to next se |
| 29 | [own_20250820_7695_004](../sheets/own_20250820_7695/own_20250820_7695_004.jpg) | 70.45 | unsure_hit far P1 long_serve | unsure hit | P1 forehand contact sends shuttle high to P2 but P2 never plays it and later passes it bac |
| 50 | [own_20250820_7695_008](../sheets/own_20250820_7695/own_20250820_7695_008.jpg) | 97.70 | hit near P2 short_serve | 2nd pass says unsure_hit | shuttle at P2 racket at 0, rises over net toward P1 at +0.2/+0.4 |
| 69 | [own_20250820_7695_011](../sheets/own_20250820_7695/own_20250820_7695_011.jpg) | 130.44 | hit far P1 net_shot | 2nd pass says unsure_hit | shuttle at P1 racket at chest at 0, stays slow near P1/net; P2 lunges to net next |
| 71 | [own_20250820_7695_011](../sheets/own_20250820_7695/own_20250820_7695_011.jpg) | 132.90 | hit far P1 net_shot | unsure hit | P1 lunging, racket at descending shuttle at -0.2; shuttle drops near the net and P2 later  |
| 75 | [own_20250820_7695_012](../sheets/own_20250820_7695/own_20250820_7695_012.jpg) | 140.69 | gap_none - - - | unsure hit | serve descends onto P1 who raises racket at 140.89 but shuttle keeps falling to his feet;  |
| 93 | [own_20250820_7695_015](../sheets/own_20250820_7695/own_20250820_7695_015.jpg) | 170.49 | gap_none - - - | unsure hit | clear descends onto P1 (racket up at 170.71) but falls to his feet by 171.59; no outgoing  |

All rows: `../../labels/raw/own_20250820_7695.txt`; all sheets `../sheets/own_20250820_7695/`.

## own_20250820_7696 (244 rows, 123 hits)

| row | sheet | t (s) | label | why uncertain | reason given |
|---|---|---|---|---|---|
| 75 | [own_20250820_7696_012](../sheets/own_20250820_7696/own_20250820_7696_012.jpg) | 120.329 | not_a_hit - - - | unsure hit; pipeline hit rejected | P1 taps shuttle up but P2 is walking away, not ready: not a rally (no serve played) |
| 177 | [own_20250820_7696_029](../sheets/own_20250820_7696/own_20250820_7696_029.jpg) | 280.39 | not_a_hit - none - | unsure hit; pipeline hit rejected | smash falls steeply beside lunging P2 to the floor at +0.2 and stays there; no direction c |
| 5 | [own_20250820_7696_000](../sheets/own_20250820_7696/own_20250820_7696_000.jpg) | 15.352 | not_a_hit - - - | unsure hit | shuttle still incoming from P1 (appears to rise as it nears camera); P2 overhead contact o |
| 63 | [own_20250820_7696_010](../sheets/own_20250820_7696/own_20250820_7696_010.jpg) | 110.100 | not_a_hit - - - | unsure hit | cyan at 0 sits on the equipment at the net-post base, not the shuttle; real shuttle still  |
| 83 | [own_20250820_7696_013](../sheets/own_20250820_7696/own_20250820_7696_013.jpg) | 129.524 | not_a_hit - - - | unsure hit | P2 reaches back but shuttle keeps falling straight past his racket to the floor, no direct |
| 106 | [own_20250820_7696_017](../sheets/own_20250820_7696/own_20250820_7696_017.jpg) | 158.35 | unsure_hit near P2 smash | unsure hit | P2 in overhead preparation under descending shuttle at 158.05, follow-through posture at 1 |
| 183 | [own_20250820_7696_030](../sheets/own_20250820_7696/own_20250820_7696_030.jpg) | 290.85 | unsure_hit near P1 unknown | unsure hit | shuttle reaches P1 racket at chest at 0, then low beside him at +0.2; P1 hits again at 291 |
| 58 | [own_20250820_7696_009](../sheets/own_20250820_7696/own_20250820_7696_009.jpg) | 104.87 | hit far P1 long_serve | hit the pipeline missed | shuttle leaves P1 racket at 0, rises high toward near back court at +0.2/+0.4; P2 in posit |
| 89 | [own_20250820_7696_014](../sheets/own_20250820_7696/own_20250820_7696_014.jpg) | 136.90 | hit far P1 long_serve | hit the pipeline missed | shuttle still at P1 at 0/+0.2, high in the air rising toward near court at +0.4; contact ~ |
| 98 | [own_20250820_7696_016](../sheets/own_20250820_7696/own_20250820_7696_016.jpg) | 146.28 | hit far P1 long_serve | hit the pipeline missed | shuttle just off P1 racket at 0, rises high toward near court at +0.2/+0.4; P2 in position |

All rows: `../../labels/raw/own_20250820_7696.txt`; all sheets `../sheets/own_20250820_7696/`.

## own_20250820_7697 (239 rows, 103 hits)

| row | sheet | t (s) | label | why uncertain | reason given |
|---|---|---|---|---|---|
| 112 | [own_20250820_7697_018](../sheets/own_20250820_7697/own_20250820_7697_018.jpg) | 201.257 | not_a_hit - - - | unsure hit; pipeline hit rejected | shuttle hovers at P2's hand/chest by the net for 0.6 s with P1 across the net, no visible  |
| 133 | [own_20250820_7697_022](../sheets/own_20250820_7697/own_20250820_7697_022.jpg) | 228.02 | not_a_hit - - - | unsure hit; pipeline hit rejected | P1 sends shuttle high to P2 who stands relaxed and catches it with his hand at #134 (passi |
| 161 | [own_20250820_7697_026](../sheets/own_20250820_7697/own_20250820_7697_026.jpg) | 269.92 | not_a_hit - - - | unsure hit; pipeline hit rejected | serve descends past P1's head and falls to the floor at his left (+0.2/+0.4) with no direc |
| 197 | [own_20250820_7697_032](../sheets/own_20250820_7697/own_20250820_7697_032.jpg) | 347.20 | not_a_hit - - - | unsure hit; pipeline hit rejected | P2's smash falls to the floor beside lunging P1 (near floor at 0), then is scooped up slow |
| 209 | [own_20250820_7697_034](../sheets/own_20250820_7697/own_20250820_7697_034.jpg) | 366.36 | not_a_hit - - - | unsure hit; pipeline hit rejected | P1 sends shuttle up to P2 who stands relaxed and catches it with his hand at 367.9 (passin |
| 235 | [own_20250820_7697_039](../sheets/own_20250820_7697/own_20250820_7697_039.jpg) | 407.89 | not_a_hit - - - | unsure hit; pipeline hit rejected | shuttle low at P1's feet as he crouches, stays low (+0.4 at his feet); no upward flight; h |
| 212 | [own_20250820_7697_035](../sheets/own_20250820_7697/own_20250820_7697_035.jpg) | 372.40 | gap_hit far P1 unknown | unsure hit; found in a gap | at 371.93 P2 in receive stance and P1 with shuttle at serve position; at 372.96 shuttle on |
| 8 | [own_20250820_7697_001](../sheets/own_20250820_7697/own_20250820_7697_001.jpg) | 44.637 | gap_none - - - | unsure hit | P1 lunges low at 44.37 but shuttle ends on the floor by his racket at 44.90/45.44; no visi |
| 124 | [own_20250820_7697_020](../sheets/own_20250820_7697/own_20250820_7697_020.jpg) | 214.74 | not_a_hit - - - | unsure hit | P1 sends shuttle up to P2 who stands relaxed with racket down (passing shuttle back betwee |
| 155 | [own_20250820_7697_025](../sheets/own_20250820_7697/own_20250820_7697_025.jpg) | 264.38 | not_a_hit - - - | unsure hit | P1 sends shuttle up to P2 who stands relaxed, racket down, and catches it at #156/#157 (pa |

All rows: `../../labels/raw/own_20250820_7697.txt`; all sheets `../sheets/own_20250820_7697/`.

## own_20250820_7698 (376 rows, 166 hits)

| row | sheet | t (s) | label | why uncertain | reason given |
|---|---|---|---|---|---|
| 216 | [own_20250820_7698_036](../sheets/own_20250820_7698/own_20250820_7698_036.jpg) | 316.34 | unsure_hit far P1 unknown | unsure hit; 2nd pass says hit | kill arrives at P1's left side; shuttle stops abruptly there and drops to floor (#217); ca |
| 253 | [own_20250820_7698_042](../sheets/own_20250820_7698/own_20250820_7698_042.jpg) | 377.90 | not_a_hit - - - | unsure hit; 2nd pass says hit | P1's lift descending onto P2; P2 looks up with racket raised but shuttle keeps falling pas |
| 30 | [own_20250820_7698_005](../sheets/own_20250820_7698/own_20250820_7698_005.jpg) | 71.87 | not_a_hit - none - | unsure hit; pipeline hit rejected | shuttle falls steeply to floor level beside P2's right foot, P2 bent looking down with rac |
| 231 | [own_20250820_7698_038](../sheets/own_20250820_7698/own_20250820_7698_038.jpg) | 352.34 | not_a_hit - - - | unsure hit; pipeline hit rejected | P2 holding/tossing shuttle up in front of his body, no racket swing at it, P1 not in recei |
| 49 | [own_20250820_7698_008](../sheets/own_20250820_7698/own_20250820_7698_008.jpg) | 99.11 | gap_none - none - | unsure hit | shuttle falls vertically next to lunging P1 at 98.3 and lies on floor at 98.84; no clear s |
| 67 | [own_20250820_7698_011](../sheets/own_20250820_7698/own_20250820_7698_011.jpg) | 115.99 | unsure_hit near P2 unknown | unsure hit | shuttle drops steeply to P2's right at hip/floor level while he leans low; cannot see a co |
| 70 | [own_20250820_7698_011](../sheets/own_20250820_7698/own_20250820_7698_011.jpg) | 124.10 | gap_none - none - | 2nd pass says gap_hit | shuttle in high flight to P2 who prepares overhead; contact is row #71 |
| 89 | [own_20250820_7698_014](../sheets/own_20250820_7698/own_20250820_7698_014.jpg) | 147.45 | gap_none - none - | 2nd pass says gap_hit | shuttle in high flight from P1's serve down to P2 preparing overhead; contact is row #90 |
| 91 | [own_20250820_7698_015](../sheets/own_20250820_7698/own_20250820_7698_015.jpg) | 149.40 | unsure_hit near P2 unknown | unsure hit | shuttle seen moving away from P2 toward the far court at +0.2/+0.4 but no visible swing (r |
| 153 | [own_20250820_7698_025](../sheets/own_20250820_7698/own_20250820_7698_025.jpg) | 231.99 | not_a_hit - - - | unsure hit | smash trail continues straight down past P2's right hip to the floor, no visible swing/dir |

All rows: `../../labels/raw/own_20250820_7698.txt`; all sheets `../sheets/own_20250820_7698/`.

## own_20260302_06 (111 rows, 46 hits)

| row | sheet | t (s) | label | why uncertain | reason given |
|---|---|---|---|---|---|
| 19 | [own_20260302_06_003](../sheets/own_20260302_06/own_20260302_06_003.jpg) | 26.35 | hit far P2 unknown | unsure hit; hit the pipeline missed; unsure hitter/side | shuttle falls vertically to P2/P1 overlap near net at 0, rising again at +0.2; P2 (far, be |
| 48 | [own_20260302_06_008](../sheets/own_20260302_06/own_20260302_06_008.jpg) | 68.68 | hit far P2 drive | unsure hit; hit the pipeline missed; unsure hitter/side | shuttle comes down to far-left player's racket at 0 (P2 box drawn at -0.2), goes up-right  |
| 58 | [own_20260302_06_009](../sheets/own_20260302_06/own_20260302_06_009.jpg) | 82.65 | hit far P2 long_serve | unsure hit; hit the pipeline missed; unsure hitter/side | serve: shuttle at P2's extended racket at 0 (P4 next to him), flies flat right to P1 at ba |
| 94 | [own_20260302_06_015](../sheets/own_20260302_06/own_20260302_06_015.jpg) | 128.30 | hit far P4 lift | unsure hit; hit the pipeline missed; unsure hitter/side | shuttle comes down to P4's low racket at 0 (P2 box at -0.2), rises at +0.2/+0.4 |
| 95 | [own_20260302_06_015](../sheets/own_20260302_06/own_20260302_06_015.jpg) | 129.20 | hit near P3 lift | unsure hit; hit the pipeline missed; unsure hitter/side | shuttle falling at 0 (spectator partly occludes), moving up-left at +0.2 while P3 lunges l |
| 12 | [own_20260302_06_002](../sheets/own_20260302_06/own_20260302_06_002.jpg) | 20.55 | not_a_hit - none unknown | unsure hit; pipeline hit rejected | shuttle bobbing around P4's head (pre-serve handling); P2 in front is the server and serve |
| 53 | [own_20260302_06_008](../sheets/own_20260302_06/own_20260302_06_008.jpg) | 74.11 | not_a_hit - none unknown | unsure hit; pipeline hit rejected | between rallies: P1 bats shuttle back high to far side from head height; receivers upright |
| 16 | [own_20260302_06_002](../sheets/own_20260302_06/own_20260302_06_002.jpg) | 23.82 | hit near P1 lift | unsure hit; unsure hitter/side | shuttle at right edge of P1 box (P3 close by) at 0, rises high toward far at +0.2/+0.4 |
| 20 | [own_20260302_06_003](../sheets/own_20260302_06/own_20260302_06_003.jpg) | 27.15 | hit near P1 lift | unsure hit; unsure hitter/side | shuttle moving down-left between P4 and P1 at 0, goes up at +0.2/+0.4; P1 reaching; P2 not |
| 21 | [own_20260302_06_003](../sheets/own_20260302_06/own_20260302_06_003.jpg) | 27.85 | hit far P4 lift | unsure hit; unsure hitter/side | shuttle falling at P4's racket side near net (P1 box overlaps) at 0, rises toward near at  |

All rows: `../../labels/raw/own_20260302_06.txt`; all sheets `../sheets/own_20260302_06/`.

## own_20260310_06 (120 rows, 50 hits)

| row | sheet | t (s) | label | why uncertain | reason given |
|---|---|---|---|---|---|
| 10 | [own_20260310_06_001](../sheets/own_20260310_06/own_20260310_06_001.jpg) | 10.56 | not_a_hit - - - | unsure hit; pipeline hit rejected | rally over: P1 upright with racket down, no swing; detections beside P1 belong to the lung |
| 96 | [own_20260310_06_016](../sheets/own_20260310_06/own_20260310_06_016.jpg) | 110.56 | not_a_hit - - - | unsure hit; pipeline hit rejected | P1 in serve stance, shuttle not yet struck (detections at his head are false); serve at ~1 |
| 99 | [own_20260310_06_016](../sheets/own_20260310_06/own_20260310_06_016.jpg) | 112.16 | not_a_hit - - - | unsure hit; pipeline hit rejected | P1 moving; shuttle still arcing toward him (descends at +0.2/+0.4); detections at P1's rig |
| 3 | [own_20260310_06_000](../sheets/own_20260310_06/own_20260310_06_000.jpg) | 4.77 | gap_hit far P2 unknown | unsure hit; found in a gap | 4.42 shuttle next to P1 (possible P1 touch), 4.77 detections at P2, 5.12 shuttle high desc |
| 31 | [own_20260310_06_005](../sheets/own_20260310_06/own_20260310_06_005.jpg) | 35.60 | gap_hit far P2 unknown | unsure hit; found in a gap | P2's serve not seen clearly; at 35.76 shuttle high near P1 and P1 returns at ~36.15 |
| 51 | [own_20260310_06_008](../sheets/own_20260310_06/own_20260310_06_008.jpg) | 58.30 | gap_hit far P2 unknown | unsure hit; found in a gap | P2 appears to swing/lunge at 58.29-58.89; shuttle later comes down to P1 at 59.3-59.5 |
| 74 | [own_20260310_06_012](../sheets/own_20260310_06/own_20260310_06_012.jpg) | 83.10 | gap_hit far P2 unknown | unsure hit; found in a gap | P1's lift high to P2 (82.64), P2 lunging at 83.05, P1 then runs forward to lift at 84.3 |
| 6 | [own_20260310_06_001](../sheets/own_20260310_06/own_20260310_06_001.jpg) | 7.44 | not_a_hit - - - | unsure hit | P2 standing, not swinging; detections are a shuttle at the right edge by the neighbouring  |
| 8 | [own_20260310_06_001](../sheets/own_20260310_06/own_20260310_06_001.jpg) | 9.10 | unsure_hit far P2 unknown | unsure hit | shuttle reaches P2 at net height at -0.2/0 then drops vertically to the floor in front of  |
| 26 | [own_20260310_06_004](../sheets/own_20260310_06/own_20260310_06_004.jpg) | 30.05 | hit far P2 block | unsure hit | P2 tiny; detection near P2 29.8-30.4; P1 then rushes to the net and shuttle drops near the |

All rows: `../../labels/raw/own_20260310_06.txt`; all sheets `../sheets/own_20260310_06/`.

## own_20260310_03 (253 rows, 126 hits)

| row | sheet | t (s) | label | why uncertain | reason given |
|---|---|---|---|---|---|
| 185 | [own_20260310_03_030](../sheets/own_20260310_03/own_20260310_03_030.jpg) | 269.15 | hit far P1 lift | unsure hit; hit the pipeline missed; unsure hitter/side | far player (box labelled P1 at contact, P3 earlier) lunges, shuttle at racket low at 0, ri |
| 110 | [own_20260310_03_018](../sheets/own_20260310_03/own_20260310_03_018.jpg) | 165.099 | not_a_hit - - - | unsure hit; pipeline hit rejected | near player lunges but shuttle keeps falling past the racket to the floor (+0.2/+0.4), no  |
| 210 | [own_20260310_03_035](../sheets/own_20260310_03/own_20260310_03_035.jpg) | 314.88 | not_a_hit - - - | unsure hit; pipeline hit rejected | shuttle flies from near side down toward the far player who lunges low at the net at +0.2; |
| 238 | [own_20260310_03_039](../sheets/own_20260310_03/own_20260310_03_039.jpg) | 352.67 | not_a_hit - - - | unsure hit; pipeline hit rejected | near player moving forward with racket low; rising trail at top-left belongs to the neighb |
| 134 | [own_20260310_03_022](../sheets/own_20260310_03/own_20260310_03_022.jpg) | 194.9 | hit far P1 smash | unsure hit; unsure hitter/side | far player (P1 box; P3 box beside him) jumps and swings at descending shuttle at 0, shuttl |
| 155 | [own_20260310_03_025](../sheets/own_20260310_03/own_20260310_03_025.jpg) | 232.6 | gap_hit near P2 drop | unsure hit; found in a gap | contact occluded by a spectator (232.36/232.72) but the lift from #154 must be returned: a |
| 227 | [own_20260310_03_037](../sheets/own_20260310_03/own_20260310_03_037.jpg) | 337.75 | hit far P4 lift | unsure hit; unsure hitter/side | shuttle descends to far player at the net, at racket low at 0, rises toward near back cour |
| 8 | [own_20260310_03_001](../sheets/own_20260310_03/own_20260310_03_001.jpg) | 11.85 | unsure_hit far P1 unknown | unsure hit | shuttle descends to the far player who dives low; no clear rebound in later panels, he sta |
| 9 | [own_20260310_03_001](../sheets/own_20260310_03/own_20260310_03_001.jpg) | 12.988 | gap_none - - - | unsure hit | no shuttle visible near any racket; near player moving around after the far player's dive, |
| 21 | [own_20260310_03_003](../sheets/own_20260310_03/own_20260310_03_003.jpg) | 31.95 | unsure_hit far P3 unknown | unsure hit | smash descends to the crouched far player at 0, no clear return trajectory; near player re |

All rows: `../../labels/raw/own_20260310_03.txt`; all sheets `../sheets/own_20260310_03/`.

## own_20260906_0623 (435 rows, 233 hits)

| row | sheet | t (s) | label | why uncertain | reason given |
|---|---|---|---|---|---|
| 328 | [own_20260906_0623_054](../sheets/own_20260906_0623/own_20260906_0623_054.jpg) | 700.35 | unsure_hit near P2 unknown | unsure hit; 2nd pass says gap_hit | P2 jumps with racket cocked overhead at 700.27 as the lift falls, but the track keeps desc |
| 5 | [own_20260906_0623_000](../sheets/own_20260906_0623/own_20260906_0623_000.jpg) | 20.80 | hit near P2 lift | 2nd pass says not_a_hit; hit the pipeline missed | near player swings underarm, falling shuttle meets racket at about +0.4 of #4 / 0 of #5, t |
| 15 | [own_20260906_0623_002](../sheets/own_20260906_0623/own_20260906_0623_002.jpg) | 43.15 | hit near P2 unknown | 2nd pass says not_a_hit; hit the pipeline missed | shuttle by near player's upper body at -0.2, then trail rises from him high toward far cou |
| 83 | [own_20260906_0623_013](../sheets/own_20260906_0623/own_20260906_0623_013.jpg) | 254.89 | not_a_hit - - - | unsure hit; pipeline hit rejected | far player taps shuttle over while near player stands relaxed with racket down (not ready) |
| 155 | [own_20260906_0623_025](../sheets/own_20260906_0623/own_20260906_0623_025.jpg) | 387.59 | not_a_hit - - - | unsure hit; pipeline hit rejected | P1's drop falls to floor level in front of crouching P2 at 0, then the shuttle rises slowl |
| 368 | [own_20260906_0623_061](../sheets/own_20260906_0623/own_20260906_0623_061.jpg) | 766.4 | not_a_hit - - - | unsure hit; pipeline hit rejected | P2 lunges at the net but the shuttle keeps falling past his racket to the floor at +0.2/+0 |
| 60 | [own_20260906_0623_010](../sheets/own_20260906_0623/own_20260906_0623_010.jpg) | 225.05 | hit near P2 short_serve | unsure hit; unsure hitter/side | serve pose of near player (same as #6/#74), trail leaves his hand/racket and rises toward  |
| 14 | [own_20260906_0623_002](../sheets/own_20260906_0623/own_20260906_0623_002.jpg) | 38.00 | gap_none - - - | unsure hit | near player knocks shuttle up near the left side while far player stands still at baseline |
| 16 | [own_20260906_0623_002](../sheets/own_20260906_0623/own_20260906_0623_002.jpg) | 44.68 | not_a_hit - - - | unsure hit | shuttle falls to far player at baseline, he stands with racket down and does not swing (le |
| 53 | [own_20260906_0623_008](../sheets/own_20260906_0623/own_20260906_0623_008.jpg) | 200.03 | not_a_hit - - - | unsure hit | near player walking sideways casually taps shuttle over to far player (who catches it in # |

All rows: `../../labels/raw/own_20260906_0623.txt`; all sheets `../sheets/own_20260906_0623/`.
