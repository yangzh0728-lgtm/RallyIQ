# Hitter labels (doubles) — reviewer protocol

Each sheet shows one moment where the system thinks the shuttle was hit. It has 4 panels from the same video:
top-left -10 frames, top-right -4, bottom-left 0 (the predicted hit moment, thick boxes), bottom-right +6 frames
(about -0.17 s .. +0.1 s at 60 fps). The numbered boxes are person detections at the hit frame (same numbers in every
panel; people move a little between panels). The red circle is where the system tracked the shuttle (can be wrong).

For each sheet decide who hit the shuttle at (or within about 0.2 s of) this moment:
- the racket swing / contact, the shuttle direction change, and body motion are the evidence;
- only players of the doubles game on this court count (2 near the camera, 2 beyond the net).

Output one line per sheet, exactly:

`<sheet file name> | hitter: N | half: near/far | sure: yes/no | note: -`

- `hitter: N` = box number of the hitter. If the hitter has no box of their own: `hitter: none-near` or `hitter: none-far`
  (say in the note where they are, e.g. hidden behind box 0).
- `hitter: nohit` if nobody hits the shuttle around this moment (e.g. between rallies, shuttle picked up, a serve
  that has not happened yet, a bounce on the floor). `hitter: ?` if you cannot tell at all.
- `sure: no` if you are guessing between two players; name the other candidate in the note.
Use `-` for an empty note. Zoom by reading the image again if needed.
