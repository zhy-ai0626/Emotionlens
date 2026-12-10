"""FaceTracker: confirmation, ID stability, expiry, isolation."""
from backend.config import TRACK_MAX_MISS, TRACK_MIN_HITS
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
