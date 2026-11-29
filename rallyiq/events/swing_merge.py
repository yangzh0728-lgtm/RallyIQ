"""One swing, at most one hit (train_v12 B2).

Two consecutive hits of a rally on the same side of the net closer than ``one_swing_ms`` cannot both be real: the same
player (or pair) cannot swing twice that fast, and the opponent must have hit in between. The less confident one is
dropped. Side = the hitter's pose side in the nearest pose frame (within 60 frames); hits with an unknown side are kept.

Own-footage evaluation (train_v11 labels, shipped v3b with leave-one-video-out scorers and nested dead-ball models):
7 false hits removed, 0 true hits lost, 4 of 25 videos change. On the 21 dev videos (evaluation/own_split.json) hit F1
0.8490 -> 0.8508, per-video CI [0.0000, +0.0052]: not > 0, so it stays off (default and own profile) until the locked
test is scored. Risk case: true hits dropped in fast same-side doubles exchanges.
"""
from __future__ import annotations

import bisect
from typing import Optional, Sequence

from .types import PoseFrame, RallySegment


def _side_lookup(poses: Sequence[PoseFrame]):
    seq: dict[str, list[tuple[int, str]]] = {}
    for f in poses:
        for p in f.players:
            if p.side in ("near", "far"):
                seq.setdefault(p.player_id, []).append((f.frame, p.side))

    def side(pid: Optional[str], frame: int) -> Optional[str]:
        s = seq.get(pid or "")
        if not s:
            return None
        i = bisect.bisect_left(s, (frame, ""))
        best = min((s[j] for j in (i - 1, i) if 0 <= j < len(s)), key=lambda x: abs(x[0] - frame))
        return best[1] if abs(best[0] - frame) <= 60 else None

    return side


def merge_same_swing(rallies: list[RallySegment], poses: Sequence[PoseFrame], one_swing_ms: float) -> None:
    """In place: drop the less confident of two consecutive same-side hits closer than ``one_swing_ms``."""
    if one_swing_ms <= 0:
        return
    side = _side_lookup(poses)
    for r in rallies:
        kept, sides = [], []
        for h in sorted(r.hits, key=lambda h: h.t_ms):
            sd = side(h.hitter_id, h.frame)
            if kept and sd is not None and sd == sides[-1] and h.t_ms - kept[-1].t_ms < one_swing_ms:
                if h.confidence > kept[-1].confidence:
                    kept[-1], sides[-1] = h, sd
                continue
            kept.append(h)
            sides.append(sd)
        if len(kept) != len(r.hits):
            for k, h in enumerate(kept, start=1):  # 1-based like _to_hit / dead_ball / seqhits
                h.index_in_rally = k
                h.hit_id = f"{r.rally_id}_S{k:02d}"
        r.hits = kept
