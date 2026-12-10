"""Lens behaviour on synthetic face streams (no camera, no model)."""
import asyncio

import pytest

from backend.lenses.l1_cafeteria import CafeteriaMoodLens
from backend.lenses.l2_code_red import CodeRedLens
from backend.lenses.l3_audience import AudienceReactionsLens
from backend.lenses.l4_speech import SpeechCoachLens
from backend.lenses.l5_mimic import MimicGameLens
from backend.lenses.l6_dining_group import DiningGroupLens
from backend.lenses.l7_compare import FOCUS_GRACE_S, ModelCompareLens
from conftest import make_face, one_hot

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
