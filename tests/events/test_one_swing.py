"""train_v12 B2: two consecutive hits on the same side closer than one swing are one hit (keep the more confident)."""
from rallyiq.events.config import EventsConfig
from rallyiq.events.swing_merge import merge_same_swing
from rallyiq.events.types import HitEvent, PlayerPose, PoseFrame, RallySegment, ReviewStatus


def _hit(k, frame, conf, pid):
    return HitEvent(hit_id=f"r1_S{k:02d}", rally_id="r1", index_in_rally=k, frame=frame, t_ms=frame * 1000 / 30,
                    hitter_id=pid, shuttle_xy_px=None, shuttle_court_xy=None, confidence=conf, status=ReviewStatus.OK)


def _poses():
    return [PoseFrame(frame=f, t_ms=f * 1000 / 30, players=[PlayerPose("P1", [], side="near"), PlayerPose("P2", [], side="far")])
            for f in range(0, 200, 2)]


def _rally(hits):
    r = RallySegment.__new__(RallySegment)
    r.rally_id, r.hits = "r1", hits
    return r


def test_off_by_default():
    assert EventsConfig().one_swing_ms == 0.0


def test_same_side_within_one_swing_keeps_the_more_confident():
    r = _rally([_hit(0, 30, 0.9, "P2"), _hit(1, 60, 0.4, "P1"), _hit(2, 70, 0.8, "P1"), _hit(3, 120, 0.9, "P2")])
    merge_same_swing([r], _poses(), 450.0)
    assert [h.frame for h in r.hits] == [30, 70, 120]
    assert [h.index_in_rally for h in r.hits] == [0, 1, 2]
    assert [h.hit_id for h in r.hits] == ["r1_S00", "r1_S01", "r1_S02"]


def test_other_side_or_far_apart_untouched():
    hits = [_hit(0, 30, 0.9, "P2"), _hit(1, 40, 0.4, "P1"), _hit(2, 60, 0.8, "P1")]  # 60-40 = 667 ms > 450
    r = _rally(hits)
    merge_same_swing([r], _poses(), 450.0)
    assert [h.frame for h in r.hits] == [30, 40, 60]


def test_unknown_side_untouched():
    r = _rally([_hit(0, 60, 0.4, None), _hit(1, 70, 0.8, None)])
    merge_same_swing([r], _poses(), 450.0)
    assert len(r.hits) == 2
