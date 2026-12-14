"""Stage ``events``: rule-based rally segmentation and hit candidates.

Contract: ``run(ctx) -> EventsResult`` using ``ctx.players`` and ``ctx.shuttle``.
Rule thresholds can be overridden with ``ctx.config["events"] = {name: value}``
(field names of :class:`~rallyiq.events.config.EventsConfig`).
"""

from __future__ import annotations

from dataclasses import fields, replace

from ..contracts import EventsResult
from ..pipeline.context import StageContext, demo_mode
from .adapters import calibration_segments, events_to_contract, poses_from_contract, shuttle_from_contract
from .config import EventsConfig
from .pipeline import off_court_views, segment_events


def _config(ctx: StageContext) -> EventsConfig:
    overrides = ctx.config.get("events") or {}
    known = {f.name for f in fields(EventsConfig)}
    return replace(EventsConfig(), **{k: v for k, v in overrides.items() if k in known})


def events_from_artifacts(shuttle, players, calibration, meta, cfg: EventsConfig, **kw):
    """segment_events exactly as the stage runs it (off-court mask from the calibration, frame size from the probe).
    ``shuttle`` / ``players``: contracts (ShuttleTrack / PlayerTracks). Shared by the stage and the offline harnesses
    (scripts/events_tune.py, hits_ablation.py, amateur_hits.AmClip) so they cannot drift (audit 2026-11-29)."""
    off = off_court_views(calibration_segments(calibration), cfg.court_view_min_share) if cfg.mask_off_court_views else []
    return segment_events(shuttle_from_contract(shuttle), poses_from_contract(players), cfg,
                          video_end_ms=float(meta.duration_ms), off_court=off, frame_size=(meta.width, meta.height), **kw)


def run(ctx: StageContext) -> EventsResult:
    meta = ctx.require_meta()
    shuttle = ctx.shuttle
    players = ctx.players
    if shuttle is None or not shuttle.points:
        if demo_mode(ctx) and players is not None and players.frames:
            from ..pipeline.demo import demo_events

            return demo_events(meta, players)
        fmt = players.match_format if players is not None else "singles"
        return EventsResult(video_id=meta.video_id, match_format=fmt, rallies=[], shots=[])

    ctx.report(0.1)
    cfg = _config(ctx)
    rallies = events_from_artifacts(shuttle, players, ctx.calibration, meta, cfg)
    ctx.report(0.9)
    return events_to_contract(meta.video_id, rallies, players.match_format if players is not None else "singles")
