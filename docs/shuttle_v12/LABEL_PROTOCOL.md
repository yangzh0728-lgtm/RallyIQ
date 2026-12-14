# Shuttle test-frame labelling protocol (shuttle_v12)

Each image is one video frame of amateur badminton filmed from a fixed camera. Layout:

- **Header**: video key, frame number, time.
- **Main view** (1280x720, the full 1920x1080 frame scaled by 2/3): the **yellow polygon** is the floor outline of OUR court
  (the court the camera is filming; its rally is the one we track). **Green boxes P1-P4** are our players as tracked.
  White tick labels on the left/bottom edges give ORIGINAL-frame pixel coordinates (0, 200, 400, ...).
  **Red numbered circles** are shuttle candidates proposed by detectors (not all are shuttles).
- **Crop grid** (below): for each candidate #n, two 150x150 crops (100x100 px of the original, enlarged) centred on it:
  left = 3 frames (~0.05-0.1 s) EARLIER, right = this frame. A flying shuttle is a small white/bright blob or short streak
  (often blurred into a line in the direction of motion) that is at a different place in the earlier crop (or absent from its
  centre); a static light, logo, line, shoe or racket head looks the same in both crops.

## What to decide for each frame

1. **ours**: where is OUR court's shuttle in this frame?
   - `F n` - our shuttle is **in flight** (between rackets / after a hit / during a serve toss in the air) and candidate #n is it.
   - `M x y` - our shuttle is clearly visible in flight but **no candidate is on it**; give its approximate ORIGINAL-frame pixel
     position (use the tick labels; +-30 px is fine).
   - `R n` or `R` - our shuttle is visible but **not in flight** (in a hand, on a racket being carried, on the floor, being
     picked up); `n` if a candidate is on it.
   - `0` - our shuttle is not visible / not in flight (dead time with the shuttle out of view, or hidden behind a player).
   - `?` - you genuinely cannot tell (say why in the note).
   "Our court's shuttle" = the shuttle used by the players on the yellow court (P1-P4). Shuttles of the neighbouring courts
   (players outside the yellow polygon, other nets) are NOT ours even when they fly over our court in the image.
2. **foreign**: list the candidate numbers that are a **neighbouring court's shuttle in flight** (empty list if none).
3. **confidence**: `sure` or `unsure`.
4. **note**: one short line (what you saw), especially for `M`, `?`, `unsure`, or foreign.

Rules of thumb: a candidate on a player's head/shoe/racket, a ceiling light, a wall sign or a court line is not a shuttle.
If two candidates sit on the same shuttle, give the one closest to its centre. Use the earlier crop to confirm motion.
Do not guess: when the shuttle is not visible, the answer is `0` (or `?`), not a candidate.
