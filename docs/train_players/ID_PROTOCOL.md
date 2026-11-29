# Player coverage labels (doubles) — reviewer protocol

Each sheet is one video frame (1600x900, downscaled from 1920x1080). The yellow quadrilateral is the court being
analysed (the "target court"); the yellow line across it is the net. Every box the pose model found is drawn with a
number (green = confident, orange = weaker). Boxes on other courts or spectators are expected.

For each sheet decide:

1. Which numbered boxes are the **players of the target court** (the 4 people playing this doubles game on the
   yellow court; players can step outside the lines, e.g. a deep lunge, still count). Do not include people on other
   courts, people standing at the side, coaches, or people walking by. If unsure whether a person plays on this court,
   say so (`?` after the number).
2. For each such box, its half: `near` (between camera and net) or `far` (beyond the net).
3. **Missing players**: a target-court player who is visible (fully or partly) or clearly hidden behind someone but has
   **no box on them**. Report the half and where (e.g. `far, hidden behind box 1`, `near, left edge, only legs visible`).
   A box that covers two people at once counts for one of them; report the other as missing with note `merged in box N`.
4. Bad boxes on a player: a box that covers only part of the player (e.g. legs only) — mark with `partial`.

Count check: a doubles game has 2 near + 2 far players. If your count differs, recheck the frame; between rallies
players may walk off — then just report what you see and add `note: between rallies`.

Output one line per sheet, exactly:

`<sheet file name> | near: 0,1 | far: 2,4 | missing: far hidden behind 1 | partial: - | note: -`

Use `-` for empty fields. Do not guess numbers you cannot read; zoom by reading the image again if needed.
