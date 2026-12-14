# Court fitting playbook (Claude-guided, self-checked)

Goal: for each parked video, find the homography of THE court being played (the one where the
rally happens), good to a few pixels, or say honestly that it cannot be done.

Python: `P=~/RallyIQ-app/.venv/bin/python` (has cv2 + scipy). Tool: `~/Desktop/RallyIQ/court_v1/scripts/cfit.py`.
Run from `~/Desktop/RallyIQ/court_v1`. Keep CPU low (the Mac is shared): no loops over video, only the
extracted frames. Frames per video (1920x1080, 15 spread over the first 10 min + per-pixel median):
`/Volumes/T7/RallyIQ_training/court_v1/frames/<KEY>/` (`median.jpg`, `fNN_<sec>.jpg`, `meta.json`).

## Court model (metres)
x across 0..6.1 (doubles sidelines x=0 and x=6.1; singles sidelines 0.46 and 5.64; centre line x=3.05
only between each short service line and its baseline), y along 0..13.4 (y=0 = the baseline NEARER the
camera; y=0.76 near doubles long service line; 4.72 near short service; net at 6.7; 8.68 far short
service; 12.64 far long service; 13.4 far baseline). Left/right = as seen from the near baseline.
Net posts stand on y=6.7 at (or, for portable stands, up to ~1 m outside) x=0 and x=6.1; net top 1.55 m.

## Commands
- `$P scripts/cfit.py look KEY blue|white` -> `grid.jpg` (median with a 100 px coordinate grid) and
  `lines_blue.jpg` (dark/blue tape on wood: Lab b* dip) or `lines_white.jpg` (bright thin paint).
- `$P scripts/cfit.py crop KEY x0 y0 x1 y1 [IMG]` -> `crop.jpg`: zoom with grid labelled in full-frame px.
  IMG can be `median.jpg`, a frame `fNN_...jpg`, `fit_overlay.jpg`, `lines_blue.jpg`...
- `$P scripts/cfit.py fit KEY spec.json` -> `fit.json`, `fit_overlay.jpg` (red = court), `mask.png`.
  spec: `{"mask": "blue"|"white"|"any", "snap": true, "img": "median.jpg",
          "lines": [{"court": "x=0", "img": [[x1,y1],[x2,y2]]}, {"court": "y=6.7", ...}, ...],
          "pairs": [[court_x, court_y, img_x, img_y], ...]}`
  Each line = a court line (x=const or y=const) and two image points on it. All pairwise
  intersections (incl. vanishing points of parallel lines) become correspondences, so 2 x-lines +
  2 y-lines already fix the homography. Prefer lines (long, precise) over points. Net floor line
  (through both post bases) is `y=6.7`. Then `snap` refines by chamfer matching to the mask (moves at most
  20 px). If snapping makes it worse (compare overlays), set `"snap": false`.
  Output prints `support` (share of visible model line samples on mask pixels) and per-line support.
- `$P scripts/cfit.py where KEY fit.json x,y x,y` -> court coordinates of image points (use on player feet).
- `$P scripts/cfit.py sheet KEY [fit.json]` -> `sheet.jpg` (or `sheet_fit.jpg` with the court drawn): 6 frames
  across the video with a 200 px grid. Use it first to see where the players are, and last to check the fit.
- `$P scripts/cfit.py check KEY fit.json` -> `check.jpg`: the court drawn on 4 frames across the video
  (camera-move check).

## Method that worked (0302_01, Fairmont blue tape)
1. Look at `grid.jpg`, a contact sheet of a few frames (players!), and the line mask. Decide WHICH
   court is being played: the two players / four players and the net they hit over.
2. Find the net (top tape is ~horizontal at camera height; posts' floor points give the y=6.7 line).
3. Identify long lines and their families. Lines of one family meet at one vanishing point (VP). Lines
   parallel to the net share the net's VP. Use this to tell sidelines from baselines. Two lines that meet
   in a corner are from different families.
4. Assign court identities and fit. Then CHECK with independent evidence that was not used in the fit:
   - other tape/paint marks (e.g. a T mark where centre line meets short service line, should map to
     (3.05, 4.72) or (3.05, 8.68));
   - post bases map to y~6.7, x~0 / 6.1 (portable stands up to ~1 m outside);
   - player feet during play map inside the court, near players y<6.7, far players y>6.7, doubles
     pairs side by side at plausible spots; servers near the short service line;
   - cross-ratio along a sideline: with the sideline VP, near line, net and far baseline, the projective
     spacing must match (e.g. the far baseline position predicted from VP + two known lines).
   Try competing hypotheses (e.g. is this line the baseline y=0 or the long service line y=0.76?) and
   keep the one whose independent checks agree. In 0302_01 the T mark mapped to (3.2, 4.67) under the
   right hypothesis and (3.2, 4.26) under the wrong one.
5. Run `check` to see if the camera moved. If it moved, fit each segment separately with `"img"` set to a
   frame from that segment, and record the segment start times.
6. Zoom (crop on `fit_overlay.jpg`) on corners and the far end to verify the lines sit on the paint.

## Pitfalls
- Halls have several overlapping courts (badminton, volleyball, basketball). Tape colour/style differs per
  court; the badminton court may be only partly taped (e.g. crosses at intersections only).
- Neighbouring badminton courts share collinear baselines: the played court is decided by players + net.
- Don't trust the snapping blindly on busy floors.
- Don't look at existing hand labels for a video you are asked to label blind.

## Deliverable per video (write into the frames folder)
`fit_final.json` (copy of the accepted fit.json; for camera moves: `fit_final_segN.json` + `segments.json`
`[{"start_s":..,"end_s":..,"fit":"fit_final_segN.json"}]`), and `verdict.json`:
`{"key":..., "verdict": "ok"|"probable"|"fail", "which_court": "how you chose the played court",
  "evidence": ["independent checks and their numbers"], "camera_moves": false, "notes": "..."}`
"ok" = lines sit on paint in zooms AND independent checks agree. "probable" = plausible but some
evidence missing. "fail" = cannot determine (say why).

## Special views
- Camera on/near the net line looking along the net (Diamond Bar 0310_02/04/05, practice 0251): still fit the
  court; put y=0 at the baseline on the image-LEFT side and say `"view": "side"` in verdict.json.
- Several files of one session often share the camera spot: fit each file anyway (check camera moves).
- iPhone files (keys t35xx, e769x) are 1920x1080 already; DJI files were downscaled from 3840x2160.
  Pixel coordinates are always in the 1920x1080 frames.
