"""FaceTracker: confirmation, ID stability, expiry, isolation."""
from backend.config import TRACK_MAX_MISS, TRACK_MIN_HITS, TRACK_REJOIN_S
from backend.tracker import FaceTracker, iou
from conftest import vec


def test_iou_basic():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0.0
    assert abs(iou((0, 0, 10, 10), (5, 0, 10, 10)) - 50 / 150) < 1e-9


def test_track_confirmed_after_min_hits_and_id_stable():
    t = FaceTracker()
    box = (100, 100, 120, 120)
    outs = [t.update([box], [vec("happiness")]) for _ in range(TRACK_MIN_HITS + 3)]
    assert all(o == [] for o in outs[:TRACK_MIN_HITS - 1])      # not shown yet
    ids = {o[0][0] for o in outs[TRACK_MIN_HITS - 1:]}
    assert ids == {1}                                             # one stable id


def test_small_motion_keeps_id_and_smooths_box():
    t = FaceTracker()
    for i in range(6):
        out = t.update([(100 + 2 * i, 100, 120, 120)], [vec("neutral")])
    tid, bbox, _ = out[0]
    assert tid == 1
    assert 100 < bbox[0] < 110          # EMA lags behind the raw x=110


def test_track_expires_after_max_miss_and_ids_not_reused():
    t = FaceTracker()
    for _ in range(TRACK_MIN_HITS):
        t.update([(100, 100, 120, 120)], [vec("neutral")])
    for _ in range(TRACK_MAX_MISS + 1):
        t.update([], [])
    for _ in range(TRACK_MIN_HITS):
        out = t.update([(100, 100, 120, 120)], [vec("neutral")])
    assert out[0][0] == 2


def test_two_trackers_are_independent():
    a, b = FaceTracker(), FaceTracker()
    for _ in range(TRACK_MIN_HITS):
        a.update([(0, 0, 100, 100), (300, 0, 100, 100)], [vec("neutral"), vec("fear")])
        out_b = b.update([(50, 50, 100, 100)], [vec("anger")])
    assert [x[0] for x in out_b] == [1]


def test_start_id_continues_numbering():
    t = FaceTracker(start_id=7)
    for _ in range(TRACK_MIN_HITS):
        out = t.update([(0, 0, 100, 100)], [vec("neutral")])
    assert out[0][0] == 7 and t.next_id == 8


BOX, ELSEWHERE = (100, 100, 120, 120), (400, 100, 120, 120)


def _run(tracker, start, seconds, boxes, emotion="neutral", fps=20):
    """Feed the same boxes for a while; returns (last output, next timestamp)."""
    out, n = [], round(seconds * fps)
    for i in range(n):
        out = tracker.update(list(boxes), [vec(emotion)] * len(boxes), now=start + i / fps)
    return out, start + n / fps


def test_face_back_in_the_same_place_keeps_its_id():
    t = FaceTracker()
    _, now = _run(t, 0.0, 1.0, [BOX])
    out, now = _run(t, now, 2.0, [])
    assert out == []                                    # gone meanwhile
    assert t.update([BOX], [vec("anger")], now=now) == []       # confirmed anew first
    out, _ = _run(t, now + 0.05, 0.5, [BOX], "anger")
    assert [o[0] for o in out] == [1]
    assert out[0][2].argmax() == vec("anger").argmax()


def test_face_back_too_late_or_elsewhere_gets_a_new_id():
    for gap, box in ((TRACK_REJOIN_S + 1.0, BOX), (1.0, ELSEWHERE)):
        t = FaceTracker()
        _, now = _run(t, 0.0, 1.0, [BOX])
        _, now = _run(t, now, gap, [])
        out, _ = _run(t, now, 0.5, [box])
        assert [o[0] for o in out] == [2], (gap, box)


def test_returning_reading_starts_fresh():
    """The expression from before the gap must not leak into the new one."""
    t = FaceTracker()
    _, now = _run(t, 0.0, 1.0, [BOX], "happiness")
    _, now = _run(t, now, 1.0, [])
    out, _ = _run(t, now, TRACK_MIN_HITS / 20, [BOX], "sadness")
    assert abs(out[0][2] - vec("sadness")).max() < 1e-6


def test_neighbour_who_stayed_visible_never_takes_over_an_id():
    t = FaceTracker()
    _, now = _run(t, 0.0, 1.0, [BOX, ELSEWHERE])
    x = ELSEWHERE[0]
    while x > BOX[0]:                                   # person 2 moves to the empty seat
        x -= 10
        out = t.update([(x, 100, 120, 120)], [vec("neutral")], now=now)
        now += 0.05
    assert 2 in [o[0] for o in out]
    out, _ = _run(t, now, 1.0, [BOX])
    assert [o[0] for o in out] == [2]


def test_flicker_that_was_never_confirmed_is_not_remembered():
    t = FaceTracker()
    t.update([BOX], [vec("neutral")], now=0.0)
    _, now = _run(t, 0.05, 1.0, [])
    out, _ = _run(t, now, 0.5, [BOX])
    assert [o[0] for o in out] == [2]
