"""Offline clean-up after tracking: fill short gaps and flag them.

Filled frames are marked ``interpolated=True`` and get reduced confidence so
they are never mistaken for observations.
"""

from __future__ import annotations

import numpy as np

from .geometry import PlayArea, court_side
from .models import COURT_WIDTH_M, PlayerFrameResult, PlayerState
from .tracker import TEAM_OF


def _lerp(a: np.ndarray | None, b: np.ndarray | None, t: float) -> np.ndarray | None:
    if a is None or b is None:
        return None
    return (1 - t) * a + t * b


def fill_short_gaps(frames: list[PlayerFrameResult], max_gap: int = 6) -> list[PlayerFrameResult]:
    """Linearly interpolate a player across gaps of at most ``max_gap`` processed
    frames when the same ``track_id`` is seen on both sides of the gap."""
    order = sorted(frames, key=lambda f: f.frame)
    last_seen: dict[str, tuple[int, PlayerState]] = {}
    for fi, frame in enumerate(order):
        for p in list(frame.players):
            if p.player_id is None or p.interpolated:
                continue
            prev = last_seen.get(p.player_id)
            if prev is not None:
                pf, ps = prev
                gap = fi - pf - 1
                p_frame = frame.frame
                if 0 < gap <= max_gap and ps.track_id == p.track_id:
                    for g in range(1, gap + 1):
                        f = order[pf + g]
                        if any(q.player_id == p.player_id for q in f.players):
                            continue
                        span = p_frame - order[pf].frame
                        t = (f.frame - order[pf].frame) / span
                        fc = _lerp(ps.foot_court, p.foot_court, t)
                        kps = _lerp(ps.keypoints, p.keypoints, t)
                        kps[:, 2] = np.minimum(ps.keypoints[:, 2], p.keypoints[:, 2]) * 0.5
                        f.players.append(
                            PlayerState(
                                player_id=p.player_id,
                                track_id=p.track_id,
                                side=court_side(fc) if fc is not None else ps.side,
                                bbox=_lerp(ps.bbox, p.bbox, t),
                                keypoints=kps,
                                foot_px=_lerp(ps.foot_px, p.foot_px, t),
                                foot_court=fc,
                                on_court=ps.on_court if ps.on_court == p.on_court else None,
                                confidence=0.5 * min(ps.confidence, p.confidence),
                                interpolated=True,
                                team=ps.team,
                            )
                        )
            last_seen[p.player_id] = (fi, p)
    for f in frames:
        f.players.sort(key=lambda p: p.player_id or "")
    return frames


def _covered(b: np.ndarray, others: list[np.ndarray], min_frac: float = 0.3) -> bool:
    """True when another box covers at least ``min_frac`` of ``b``."""
    area = max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)
    for o in others:
        w = min(b[2], o[2]) - max(b[0], o[0])
        h = min(b[3], o[3]) - max(b[1], o[1])
        if w > 0 and h > 0 and w * h / area >= min_frac:
            return True
    return False


def fill_occluded_gaps(frames: list[PlayerFrameResult], max_gap: int) -> int:
    """Bridge a player across a gap of at most ``max_gap`` processed frames when the box at either end of the gap
    is largely covered by another player's box (hidden behind someone). Works across a re-acquisition (new
    ``track_id``) because occlusions often outlast the tracker's lost limit. Returns the number of boxes added."""
    order = sorted(frames, key=lambda f: f.frame)
    obs: dict[str, list[tuple[int, PlayerState]]] = {}
    for fi, f in enumerate(order):
        for p in f.players:
            if p.player_id is not None and not p.interpolated:
                obs.setdefault(p.player_id, []).append((fi, p))
    added = 0
    for pid, seq in obs.items():
        for (fa, a), (fb, b) in zip(seq, seq[1:]):
            gap = fb - fa - 1
            if gap <= 0 or gap > max_gap or a.side != b.side:
                continue
            oa = [q.bbox for q in order[fa].players if q.player_id != pid and not q.interpolated]
            ob = [q.bbox for q in order[fb].players if q.player_id != pid and not q.interpolated]
            if not (_covered(np.asarray(a.bbox), oa) or _covered(np.asarray(b.bbox), ob)):
                continue
            span = order[fb].frame - order[fa].frame
            for g in range(fa + 1, fb):
                f = order[g]
                if any(q.player_id == pid for q in f.players):
                    continue
                t = (f.frame - order[fa].frame) / span
                fc = _lerp(a.foot_court, b.foot_court, t)
                kps = _lerp(a.keypoints, b.keypoints, t)
                kps[:, 2] = 0.0
                f.players.append(PlayerState(
                    player_id=pid, track_id=a.track_id, side=a.side, bbox=_lerp(a.bbox, b.bbox, t), keypoints=kps,
                    foot_px=_lerp(a.foot_px, b.foot_px, t), foot_court=fc,
                    on_court=a.on_court if a.on_court == b.on_court else None,
                    confidence=0.25 * min(a.confidence, b.confidence), interpolated=True, team=a.team))
                added += 1
    for f in frames:
        f.players.sort(key=lambda p: p.player_id or "")
    return added


def drop_offcourt_runs(
    frames: list[PlayerFrameResult],
    play_area: PlayArea | None = None,
    min_frames: int = 3,
    min_outside_frac: float = 0.6,
    min_median_outside_m: float = 0.5,
    still_min_frames: int = 90,
    still_outside_frac: float = 0.8,
    still_outside_m: float = 0.3,
    still_extent_m: float = 1.0,
    min_inside_frac: float = 0.0,
    inside_margin_m: float = 0.3,
    side_outside_frac: float = 0.7,
) -> int:
    """Track-level court lock: remove whole runs (same ``player_id`` and
    ``track_id``) that mostly stand outside the target play area.

    Per-frame filtering is soft near the margin so a lunge past the run-off is
    not lost. A person on the next court can sit in that soft band for a long
    time though, and over a whole run the difference is clear: our players
    spend nearly all their time inside.

    A bystander right next to the court (an umpire or spectator by the net post)
    sits inside the run-off margins, so a second test drops runs that stay still
    (``still_extent_m`` across, 5th-95th percentile) outside the court lines
    themselves for at least ``still_min_frames`` observations.

    ``min_inside_frac`` (0 = off): also drop runs inside the court lines (plus
    ``inside_margin_m``) for less than this share of their frames. People who move
    about at the sideline or behind a post (spectators, a coach, the next court's
    players waiting) stay within the run-off margin and are not still, so the rules
    above keep them; our players are inside the lines most of the time.
    ``side_outside_frac``: drop runs whose feet are past a sideline line, by however little, in at
    least this share of frames. In 0239 and 0241 every such run was a line judge or spectator; real
    players stayed below 0.3. 1.01 disables. Returns the number of runs dropped.
    """
    area = play_area or PlayArea()
    lines = PlayArea(margin_side=0.0, margin_end=0.0)
    inside_lines = PlayArea(margin_side=inside_margin_m, margin_end=inside_margin_m)
    runs: dict[tuple[str, int], list[np.ndarray]] = {}
    for f in frames:
        for p in f.players:
            if p.player_id is None or p.interpolated or p.foot_court is None:
                continue
            runs.setdefault((p.player_id, p.track_id), []).append(np.asarray(p.foot_court, dtype=np.float64))
    bad = set()
    for key, pts in runs.items():
        if len(pts) < min_frames:
            continue
        arr = np.asarray([area.distance_outside(xy) for xy in pts])
        if (arr > 0).mean() >= min_outside_frac and float(np.median(arr)) >= min_median_outside_m:
            bad.add(key)
            continue
        side = np.mean([max(-float(q[0]), float(q[0]) - COURT_WIDTH_M) > 0 for q in pts])
        if len(pts) >= 30 and float(side) >= side_outside_frac:
            bad.add(key)
            continue
        if min_inside_frac > 0:
            inside = np.mean([inside_lines.distance_outside(xy) == 0.0 for xy in pts])
            if float(inside) < min_inside_frac:
                bad.add(key)
                continue
        if len(pts) < still_min_frames:
            continue
        xy = np.asarray(pts)
        out = np.asarray([lines.distance_outside(q) for q in xy])
        extent = np.percentile(xy, 95, axis=0) - np.percentile(xy, 5, axis=0)
        if (out >= still_outside_m).mean() >= still_outside_frac and np.all(extent < still_extent_m):
            bad.add(key)
    if bad:
        for f in frames:
            f.players = [p for p in f.players if (p.player_id, p.track_id) not in bad]
    return len(bad)


def apply_relabels(frames: list[PlayerFrameResult], relabels: dict[int, str]) -> int:
    """Rename whole tracks the tracker moved to another slot (``PlayerTracker.relabels``).

    Frames emitted before the move carry the old id; afterwards the track's
    earlier frames follow it. While the track held its old id (from its first
    frame up to the move) the two ids are swapped: whoever held the destination id then (a real player tracked in that slot, or a
    bystander) takes the id the moved track left, so nobody is deleted and no id
    flips between two people. A remaining clash in a frame (should not happen)
    keeps the moved track. Returns the number of observations renamed.
    """
    if not relabels:
        return 0
    moves = []
    for tid, new in relabels.items():
        seen = [(i, p.player_id) for i, f in enumerate(frames) for p in f.players if p.track_id == tid]
        if not seen:
            continue
        old = seen[0][1]
        m = next((i for i, pid in seen if pid == new), seen[-1][0] + 1)
        moves.append((m, seen[0][0], tid, old, new))
    n = 0
    for m, start, tid, old, new in sorted(moves):
        for i, f in enumerate(frames):
            for p in f.players:
                if p.track_id == tid:
                    target = new
                elif start <= i < m and old != new and p.player_id == new and p.track_id not in relabels:
                    target = old
                else:
                    continue
                if p.player_id != target:
                    p.player_id = target
                    p.team = TEAM_OF.get(target, p.team)
                    n += 1
    for f in frames:
        ids = [p.player_id for p in f.players]
        if len(ids) != len(set(ids)):
            keep: dict[str, PlayerState] = {}
            for p in f.players:
                cur = keep.get(p.player_id)
                if cur is None or (p.track_id in relabels and cur.track_id not in relabels):
                    keep[p.player_id] = p
            f.players = list(keep.values())
    return n


def is_bridged(p) -> bool:
    """A box added by ``fill_occluded_gaps`` (contract ``PlayerDetection`` or ``PlayerState``): interpolated, no pose."""
    kps = p.keypoints
    return bool(p.interpolated) and kps is not None and len(kps) > 0 and all(float(k[2]) <= 0 for k in kps)


def without_bridged(tracks):
    """Copy of a ``PlayerTracks`` contract without the boxes bridged across occlusions, for stages that need
    observed players (shuttle court lock / contact tests, events)."""
    if tracks is None or not any(is_bridged(p) for f in tracks.frames for p in f.players):
        return tracks
    out = tracks.model_copy(deep=True)
    for f in out.frames:
        f.players = [p for p in f.players if not is_bridged(p)]
    return out
