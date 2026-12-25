"""Lens behaviour on synthetic face streams (no camera, no model)."""
import asyncio

import pytest

from backend.config import EMO_CLASSES, L5_TARGETS
from backend.lenses.l1_cafeteria import CafeteriaMoodLens
from backend.lenses.l2_code_red import CodeRedLens
from backend.lenses.l3_audience import AudienceReactionsLens
from backend.lenses.l4_speech import SpeechCoachLens
from backend.lenses.l5_mimic import MimicGameLens
from backend.lenses.l6_dining_group import DiningGroupLens
from backend.lenses.l7_compare import FOCUS_GRACE_S, ModelCompareLens
from backend.tracker import FaceTracker
from conftest import make_face, one_hot, vec

T0 = 1_000_000.0      # realistic server timestamps (cooldowns compare against 0)


def test_history_window_drops_old_frames():
    lens = CodeRedLens()                     # history_window = 5 s
    for i in range(100):
        lens.add_frame(T0 + i * 0.1, [])
    assert len(lens._history) <= 51
    assert lens._history[-1]["ts"] - lens._history[0]["ts"] < lens.history_window


def test_code_red_spike_alarm_then_cooldown():
    lens = CodeRedLens()
    lens.add_frame(T0, [make_face(1, one_hot("neutral"))])
    lens.add_frame(T0 + 0.5, [make_face(1, one_hot("anger"))])
    out = lens.get_output(T0 + 0.5)
    assert out["alarm"] and out["trigger"] == "spike" and out["banner_text"]
    lens.add_frame(T0 + 1.0, [make_face(1, one_hot("anger"))])
    assert not lens.get_output(T0 + 1.0)["alarm"]          # within cooldown


def test_code_red_calm_face_no_alarm():
    lens = CodeRedLens()
    for i in range(10):
        lens.add_frame(T0 + i * 0.1, [make_face(1, one_hot("happiness"))])
    assert not lens.get_output(T0 + 0.9)["alarm"]


def _blend(a, b, t):
    return {e: (1 - t) * a[e] + t * b[e] for e in a}


@pytest.mark.parametrize("emotion", ["happiness", "surprise", "sadness", "neutral"])
def test_code_red_ignores_non_threat_expressions(emotion):
    """A calm person who suddenly smiles or looks surprised is no threat."""
    lens = CodeRedLens()
    calm, face = one_hot("neutral", 0.95), one_hot(emotion, 0.9)
    for i in range(45):                      # 1 s calm, 0.2 s change, then hold
        p = _blend(calm, face, min(1.0, max(0.0, (i - 15) / 3)))
        lens.add_frame(T0 + i / 15, [make_face(1, p)])
        assert not lens.get_output(T0 + i / 15)["alarm"], (emotion, i)


@pytest.mark.parametrize("emotion", ["anger", "disgust", "fear"])
def test_code_red_sustained_threat_alarms(emotion):
    lens = CodeRedLens()
    outs = []
    for i in range(5):
        lens.add_frame(T0 + i / 15, [make_face(1, one_hot(emotion, 0.7))])
        outs.append(lens.get_output(T0 + i / 15))
    assert [o["trigger"] for o in outs if o["alarm"]] == ["sustained"]


def test_code_red_needs_a_threat_as_the_main_emotion():
    lens = CodeRedLens()
    probs = {**{e: 0.0 for e in EMO_CLASSES}, "surprise": 0.52, "fear": 0.48}
    for i in range(20):
        lens.add_frame(T0 + i / 15, [make_face(1, probs)])
        assert not lens.get_output(T0 + i / 15)["alarm"]


@pytest.mark.parametrize("after", [
    {"anger": 0.38, "neutral": 0.37, "sadness": 0.25},        # rises, but risk < L2_R_HI
    {"surprise": 0.5, "fear": 0.5 - 1e-6},                    # main emotion is no threat
])
def test_code_red_spike_needs_a_high_threat(after):
    lens = CodeRedLens()
    lens.add_frame(T0, [make_face(1, one_hot("neutral"))])
    lens.add_frame(T0 + 0.5, [make_face(1, {**{e: 0.0 for e in EMO_CLASSES}, **after})])
    assert not lens.get_output(T0 + 0.5)["alarm"]


def test_code_red_never_alarms_on_uncertain_readings():
    lens = CodeRedLens()
    probs = {"neutral": 0.1, "happiness": 0.05, "surprise": 0.05, "sadness": 0.0,
             "anger": 0.4, "disgust": 0.2, "fear": 0.2}
    for i in range(20):
        lens.add_frame(T0 + i / 15, [{**make_face(1, probs), "uncertain": True}])
        assert not lens.get_output(T0 + i / 15)["alarm"]


def test_audience_markers_after_debounce():
    lens = AudienceReactionsLens()
    for i in range(4):
        lens.add_frame(T0 + i, [make_face(1, one_hot("neutral"))])
        lens.get_output(T0 + i)
    for i in range(4, 8):
        lens.add_frame(T0 + i, [make_face(1, one_hot("happiness"))])
        out = lens.get_output(T0 + i)
    assert [m["emotion"] for m in out["markers"]] == ["neutral", "happiness"]
    assert out["dominant"] == "happiness" and len(out["timeline"]) >= 1


def test_mimic_hit_scores_and_advances():
    lens = MimicGameLens()
    lens.handle_control("start")
    target = lens.get_output(T0)["target"]
    lens.add_frame(T0, [make_face(1, one_hot(target, 0.95))])
    out = lens.get_output(T0)
    assert out["score"] > 0 and out["combo"] == 1 and out["round"] == 2


def test_mimic_needs_the_target_as_the_main_emotion():
    lens = MimicGameLens()
    lens.handle_control("start")
    target = lens.get_output(T0)["target"]
    other = "surprise" if target != "surprise" else "fear"
    lens.add_frame(T0, [make_face(1, {**{e: 0.0 for e in EMO_CLASSES}, other: 0.52, target: 0.48})])
    assert lens.get_output(T0)["score"] == 0             # the screen says `other`
    lens.add_frame(T0, [make_face(1, {**{e: 0.0 for e in EMO_CLASSES}, other: 0.48, target: 0.52})])
    assert lens.get_output(T0)["score"] > 0


def test_mimic_only_asks_for_playable_emotions():
    lens = MimicGameLens()
    seen = set()
    for _ in range(40):
        lens.handle_control("start")
        first = lens._target
        lens._pick_new_target(T0)
        assert lens._target != first             # never the same twice in a row
        seen |= {first, lens._target}
    assert seen == set(L5_TARGETS)
    assert not seen & {"neutral", "sadness", "disgust"}


def test_dining_single_start_stop_verdict():
    lens = CafeteriaMoodLens()
    lens.handle_control("start")
    for i in range(20):
        lens.add_frame(T0 + i * 0.1, [make_face(1, one_hot("happiness"))])
    assert lens.get_output(T0)["state"] == "running"
    lens.handle_control("stop")
    out = lens.get_output(T0 + 2)
    assert out["state"] == "done"
    assert out["result"]["n_samples"] == 20
    assert out["result"]["main_emotion"] == "happiness"
    assert out["result"]["satisfaction"] >= 75


def test_dining_single_pauses_when_focus_lost():
    lens = CafeteriaMoodLens()
    lens.handle_control("start")
    lens.add_frame(T0, [make_face(1)])
    lens.add_frame(T0 + 0.1, [])              # focused person gone
    assert lens.get_output(T0 + 0.1)["paused"]


def test_dining_group_votes_per_track():
    lens = DiningGroupLens()
    lens.handle_control("start")
    for i in range(5):
        lens.add_frame(T0 + i * 0.01, [make_face(1, one_hot("happiness")),
                                       make_face(2, one_hot("happiness"), bbox=(300, 100, 150, 150))])
    lens.handle_control("stop")
    res = lens.get_output(T0)["result"]
    assert res["unique_people"] == 2 and res["dominant"] == "happiness"


def test_speech_coach_finalize_once_rule_based(monkeypatch):
    import backend.advice as advice
    monkeypatch.setattr(advice, "_load_llm_config", lambda: {})
    monkeypatch.delenv("EMO_LLM_API_KEY", raising=False)

    lens = SpeechCoachLens()
    lens.handle_control("start", 1)
    for i in range(10):
        lens.add_frame(T0 + i * 0.1, [make_face(1, one_hot("happiness"))])
    lens.start_ts -= 5                        # pretend the 1 s timer ran out
    assert lens.get_output(T0)["state"] == "generating"
    assert lens.claim_finalize() is True
    assert lens.claim_finalize() is False     # never schedules twice
    asyncio.run(lens.finalize())
    out = lens.get_output(T0)
    assert out["state"] == "done"
    assert out["result"]["advice_source"] == "rule"
    assert out["result"]["positivity"] == 1.0


def test_model_compare_states():
    lens = ModelCompareLens()
    f = make_face(3)
    assert lens.due(T0, [f], None) is None
    assert lens.get_output(T0)["status"] == "no_focus"

    assert lens.due(T0, [f], 3) is f                       # first comparison due
    lens.set_results(T0, 3, {"best": {"dominant": "neutral"}})
    assert lens.get_output(T0)["status"] == "active"
    assert lens.due(T0 + 0.5, [f], 3) is None              # throttled to 1 Hz
    assert lens.get_output(T0 + 0.5)["status"] == "active"

    assert lens.due(T0 + 2, [], 3) is None                 # face gone
    assert lens.get_output(T0 + 2)["status"] == "focus_lost"
    lens.due(T0 + 1 + FOCUS_GRACE_S + 0.1, [], 3)
    assert lens.focus_expired and lens.get_output(T0)["status"] == "no_focus"


@pytest.mark.parametrize("key", ["user2", "user6"])
def test_model_compare_personalized_key(key):
    lens = ModelCompareLens()
    lens.set_personalized(key)
    assert lens.compare_keys() == ["best", key]


def test_compare_switches_people_without_showing_the_previous_result():
    lens = ModelCompareLens()
    faces = [make_face(1), make_face(2)]
    assert lens.due(T0, faces, 1) is faces[0]
    lens.set_results(T0, 1, {"best": {"dominant": "neutral"}})
    assert lens.due(T0 + 0.1, faces, 2) is faces[1]


# ── Session record: people who look away for a moment ─────────────
SEAT, OTHER_SEAT = (100, 100, 120, 120), (400, 100, 120, 120)


def _session(lens, scene, seconds, fps=20):
    """Run a recording through the real tracker. scene(t) → {box: emotion}."""
    tracker, out = FaceTracker(), None
    lens.handle_control("start", ts=T0)
    if lens.id == "m1":
        lens.follow(1)
    for i in range(round(seconds * fps)):
        ts = T0 + i / fps
        people = scene(i / fps)
        tracks = tracker.update(list(people), [vec(e) for e in people.values()], now=ts)
        faces = [make_face(tid, {e: float(p) for e, p in zip(EMO_CLASSES, probs)}, bbox=box)
                 for tid, box, probs in tracks]
        lens.add_frame(ts, lens.pick(ts, faces) if lens.id == "m1" else faces)
        out = lens.get_output(ts)
    return out


def test_one_person_session_survives_a_short_look_away():
    out = _session(CafeteriaMoodLens(), lambda t: {} if 2 <= t < 2.6 else {SEAT: "neutral"}, 20)
    assert out["state"] == "running" and not out["paused"]
    assert out["n_samples"] > 300 and out["elapsed"] > 18


def test_one_person_session_resumes_within_the_shown_countdown():
    out = _session(CafeteriaMoodLens(), lambda t: {} if 2 <= t < 9 else {SEAT: "neutral"}, 20)
    assert out["state"] == "running" and not out["paused"]
    assert 12 < out["elapsed"] < 14                     # the 7 s away do not count


def test_one_person_session_never_continues_with_somebody_else():
    def scene(t):
        return {**({SEAT: "happiness"} if t < 3 else {}), OTHER_SEAT: "anger"}
    out = _session(CafeteriaMoodLens(), scene, 20)
    assert out["state"] == "done" and out["track_id"] == 1
    assert out["result"]["distribution"]["happiness"] > 0.85     # nothing from the other one


@pytest.mark.parametrize("back_at", [6.8, 10.0])           # tracker still knows them / does not
def test_one_person_session_ignores_a_passer_by_in_the_empty_seat(back_at):
    def scene(t):
        people = {SEAT: "happiness"} if t < 4 or t >= back_at else {}
        x = round(640 - 300 * (t - 4.7))
        if t >= 4.7 and x > -130:
            people[(x, 95, 130, 130)] = "anger"
        return people
    lens = CafeteriaMoodLens()
    out = _session(lens, scene, 20, fps=15)
    assert out["state"] == "running" and not out["paused"] and out["elapsed"] > 13
    lens.handle_control("stop", ts=T0 + 20)
    happy = lens.get_output(T0 + 20)["result"]["distribution"]["happiness"]
    assert happy == pytest.approx(vec("happiness").max(), abs=1e-3)      # nothing of the other one


def test_one_person_session_ignores_a_neighbour_who_takes_the_seat():
    def scene(t):
        people = {SEAT: "happiness"} if t < 5 else {}
        if not 4 <= t < 6:                                  # looks away and comes back
            people[(max(100, round(400 - 200 * max(0, t - 7))), 100, 120, 120)] = "anger"
        return people
    out = _session(CafeteriaMoodLens(), scene, 20, fps=15)
    assert out["state"] == "done" and out["track_id"] == 1
    assert out["result"]["distribution"]["happiness"] == pytest.approx(vec("happiness").max(), abs=1e-3)


def test_paused_one_person_session_can_be_handed_a_face():
    lens = CafeteriaMoodLens()
    lens.handle_control("start", ts=T0)
    lens.follow(1)
    lens.add_frame(T0, lens.pick(T0, [make_face(1)]))
    far = make_face(5, bbox=OTHER_SEAT)
    lens.add_frame(T0 + 1, lens.pick(T0 + 1, [far]))
    assert lens.paused and lens.get_output(T0 + 1)["n_samples"] == 1
    lens.follow(5)
    lens.add_frame(T0 + 2, lens.pick(T0 + 2, [far]))
    out = lens.get_output(T0 + 2)
    assert not lens.paused and out["track_id"] == 5 and out["n_samples"] == 2


def test_group_session_counts_a_restless_person_once():
    out = _session(DiningGroupLens(), lambda t: {} if t % 4 > 3.4 else {SEAT: "neutral"}, 20)
    assert out["unique_people"] == 1


@pytest.mark.parametrize("cls", [CafeteriaMoodLens, DiningGroupLens])
def test_session_length_is_frozen_once_it_is_done(cls):
    lens = cls()
    lens.handle_control("start", ts=T0)
    for i in range(20):
        lens.add_frame(T0 + i / 10, [make_face(1)])
    lens.handle_control("stop", ts=T0 + 2)
    assert lens.get_output(T0 + 2)["elapsed"] == 2.0
    lens.add_frame(T0 + 9, [make_face(1)])
    assert lens.get_output(T0 + 9)["elapsed"] == 2.0
    lens.handle_control("start", ts=T0 + 20)             # a new session has its own clock
    lens.add_frame(T0 + 21, [make_face(1)])
    assert lens.get_output(T0 + 21)["elapsed"] == 1.0
