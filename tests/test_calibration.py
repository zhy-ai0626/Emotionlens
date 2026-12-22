"""Neutral calibration through EngineFER.process_frame, with a stubbed detector."""
import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("torch")

from backend.config import (  # noqa: E402
    NEUTRAL_CALIB_REJOIN_S, NEUTRAL_CALIB_SECONDS, NEUTRAL_CALIB_TIMEOUT, TRACK_MAX_MISS,
)
from backend.engine_fer import EngineFER, FaceTracker, NeutralCalibrator  # noqa: E402

T0 = 1_000_000.0
FPS = 10
BIG, SMALL = (50, 50, 200, 200), (400, 100, 100, 100)
# a resting face the model reads as sadness
SAD_REST = np.array([1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0], dtype=np.float32)


class Scene:
    """Feeds frames of [(box, logits)] and keeps the frame clock."""

    def __init__(self):
        self.engine = EngineFER.__new__(EngineFER)          # no weights needed
        self.engine.detect_and_classify = lambda *a, **k: (
            [b for b, _ in self.faces], [z for _, z in self.faces])
        self.tracker, self.calib, self.now = FaceTracker(), NeutralCalibrator(), T0

    def run(self, faces, seconds):
        self.faces = faces
        for _ in range(round(seconds * FPS)):
            self.now += 1 / FPS
            out = self.engine.process_frame(None, self.tracker, "best", self.calib, ts=self.now)
        return {tuple(f["bbox"]): f for f in out}

    def start(self, track_id=None):
        self.calib.start(track_id)

    @property
    def status(self):
        s = self.calib.state_dict()
        return s["status"], s["error"]


def test_only_the_largest_face_is_corrected():
    sc = Scene()
    both = [(BIG, SAD_REST), (SMALL, SAD_REST)]
    assert {f["dominant"] for f in sc.run(both, 1).values()} == {"sadness"}
    sc.start()
    out = sc.run(both, NEUTRAL_CALIB_SECONDS + 0.2)
    assert sc.status == ("active", None)
    assert out[BIG]["dominant"] == "neutral"
    assert out[SMALL]["dominant"] == "sadness"               # bystander untouched
    assert abs(sum(out[BIG]["probs"].values()) - 1) < 1e-5


def test_the_followed_person_wins_over_the_largest_face():
    sc = Scene()
    both = [(BIG, SAD_REST), (SMALL, SAD_REST)]
    followed = sc.run(both, 1)[SMALL]["track_id"]
    sc.start(followed)
    out = sc.run(both, NEUTRAL_CALIB_SECONDS + 0.2)
    assert out[SMALL]["dominant"] == "neutral" and out[BIG]["dominant"] == "sadness"


def test_a_real_expression_still_shows_after_calibration():
    sc = Scene()
    sc.start()
    sc.run([(BIG, SAD_REST)], NEUTRAL_CALIB_SECONDS + 0.5)
    smile = np.array([1.0, 4.0, 0, 0, 0, 0, 0], dtype=np.float32)
    assert sc.run([(BIG, smile)], 1)[BIG]["dominant"] == "happiness"


def test_collecting_lasts_the_promised_time():
    sc = Scene()
    sc.start()
    sc.run([(BIG, SAD_REST)], NEUTRAL_CALIB_SECONDS - 0.5)
    assert sc.status[0] == "collecting" and 0 < sc.calib.state_dict()["progress"] < 1
    sc.run([(BIG, SAD_REST)], 1)
    assert sc.status[0] == "active"


def test_no_face_times_out_and_does_not_grab_the_next_person():
    sc = Scene()
    sc.start()
    sc.run([], NEUTRAL_CALIB_TIMEOUT - 1)
    assert sc.status == ("collecting", None) and sc.calib.state_dict()["progress"] == 0
    sc.run([], 1.5)
    assert sc.status == ("idle", "no_face")
    assert sc.run([(BIG, SAD_REST)], 5)[BIG]["dominant"] == "sadness"


def test_person_leaving_while_collecting_is_not_replaced():
    sc = Scene()
    sc.start()
    sc.run([(BIG, SAD_REST)], 1)
    sc.run([(SMALL, SAD_REST)], NEUTRAL_CALIB_TIMEOUT)
    assert sc.status == ("idle", "no_face")


@pytest.mark.parametrize("end", ["cancel", "timeout"])
def test_unfinished_recalibration_keeps_the_old_baseline(end):
    sc = Scene()
    sc.start()
    sc.run([(BIG, SAD_REST)], NEUTRAL_CALIB_SECONDS + 0.5)
    sc.start(track_id=999)                                   # someone not in view
    assert sc.run([(BIG, SAD_REST)], 1)[BIG]["dominant"] == "neutral"
    if end == "cancel":
        sc.calib.cancel()
    out = sc.run([(BIG, SAD_REST)], NEUTRAL_CALIB_TIMEOUT)
    assert sc.status[0] == "active" and out[BIG]["dominant"] == "neutral"
    sc.calib.clear()
    assert sc.run([(BIG, SAD_REST)], 0.2)[BIG]["dominant"] == "sadness"


def test_baseline_survives_a_short_detection_gap_but_not_a_long_one():
    sc = Scene()
    sc.start()
    old = sc.run([(BIG, SAD_REST)], NEUTRAL_CALIB_SECONDS + 0.5)[BIG]["track_id"]
    sc.run([], (TRACK_MAX_MISS + 3) / FPS)                    # track dropped
    back = sc.run([(BIG, SAD_REST)], 0.5)[BIG]
    assert back["track_id"] != old and back["dominant"] == "neutral"
    sc.run([], NEUTRAL_CALIB_REJOIN_S + 2)
    assert sc.status == ("idle", "left")
    assert sc.run([(BIG, SAD_REST)], 0.5)[BIG]["dominant"] == "sadness"


def test_a_bystander_never_inherits_the_baseline():
    """Someone seen next to the calibrated person moves into the free place."""
    sc = Scene()
    sc.start()
    sc.run([(BIG, SAD_REST), (SMALL, SAD_REST)], NEUTRAL_CALIB_SECONDS + 0.5)
    for step in range(1, 12):                                 # walks over, same track
        t = step / 11
        box = tuple(int(a + t * (b - a)) for a, b in zip(SMALL, BIG))
        out = sc.run([(box, SAD_REST)], 0.2)
    assert [f["dominant"] for f in out.values()] == ["sadness"]


def test_a_new_face_elsewhere_does_not_inherit_the_baseline():
    sc = Scene()
    sc.start()
    sc.run([(BIG, SAD_REST)], NEUTRAL_CALIB_SECONDS + 0.5)
    sc.run([], (TRACK_MAX_MISS + 3) / FPS)
    assert sc.run([(SMALL, SAD_REST)], 0.5)[SMALL]["dominant"] == "sadness"


def test_recalibrating_and_leaving_reports_the_lost_baseline():
    sc = Scene()
    sc.start()
    sc.run([(BIG, SAD_REST)], NEUTRAL_CALIB_SECONDS + 0.5)
    sc.start()
    sc.run([(BIG, SAD_REST)], 1)
    sc.run([], NEUTRAL_CALIB_REJOIN_S + 1)
    assert sc.status == ("idle", "left")


def test_a_face_that_just_left_is_not_chosen():
    sc = Scene()
    sc.run([(BIG, SAD_REST), (SMALL, SAD_REST)], 1)
    sc.run([(SMALL, SAD_REST)], 0.2)                          # BIG's track lingers
    sc.start()
    out = sc.run([(SMALL, SAD_REST)], NEUTRAL_CALIB_SECONDS + 0.5)
    assert sc.status == ("active", None) and out[SMALL]["dominant"] == "neutral"


def test_offset_comes_from_the_mean_of_all_readings():
    sc = Scene()
    sc.run([(BIG, SAD_REST)], 1)
    sc.start()
    lo, hi = SAD_REST.copy(), SAD_REST.copy()
    lo[3], hi[3] = 1.2, 2.2                                   # sadness wobbles, mean 1.7
    while sc.status[0] == "collecting":
        sc.run([(BIG, lo)], 0.1)
        sc.run([(BIG, hi)], 0.1)
    assert abs(sc.calib.offset[3] - (1.7 - 1.0 + 0.3)) < 0.05


def test_too_few_readings_keep_collecting(monkeypatch):
    sc = Scene()
    monkeypatch.setattr("test_calibration.FPS", 1)
    sc.run([(BIG, SAD_REST)], 3)
    sc.start()
    sc.run([(BIG, SAD_REST)], NEUTRAL_CALIB_SECONDS + 1)      # 4 readings
    assert sc.status[0] == "collecting"
    sc.run([(BIG, SAD_REST)], 1)
    assert sc.status[0] == "active"


def test_clock_starts_with_the_first_frame():
    sc = Scene()
    sc.start()
    sc.now += 60                                              # camera was off
    sc.run([(BIG, SAD_REST)], NEUTRAL_CALIB_SECONDS + 0.5)
    assert sc.status[0] == "active"


def test_leaving_is_timed_in_seconds_also_at_a_low_frame_rate(monkeypatch):
    """The tracker keeps a lost face for TRACK_MAX_MISS frames: 8 s at 1 fps."""
    sc = Scene()
    sc.start()
    sc.run([(BIG, SAD_REST)], NEUTRAL_CALIB_SECONDS + 0.5)
    monkeypatch.setattr("test_calibration.FPS", 1)
    sc.run([], NEUTRAL_CALIB_REJOIN_S + 1)
    assert sc.status == ("idle", "left")


def test_replay_clock_starting_at_zero():
    sc = Scene()
    sc.now = 0.0
    sc.start()
    sc.run([(BIG, SAD_REST)], 1)
    assert sc.status[0] == "collecting"                      # used to finish at once
    sc.run([(BIG, SAD_REST)], NEUTRAL_CALIB_SECONDS)
    assert sc.status[0] == "active"
