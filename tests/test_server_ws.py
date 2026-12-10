"""Integration: HTTP endpoints + WebSocket protocol against the real app.

Loads the real models and MTCNN, so it is skipped when either is missing.
"""
import json
import struct
import time

import numpy as np
import pytest

from conftest import ROOT

pytest.importorskip("facenet_pytorch")
cv2 = pytest.importorskip("cv2")
if not (ROOT / "final_outputs" / "v2" / "best.pt").exists():
    pytest.skip("model weights not present (final_outputs/*.pt)", allow_module_level=True)

from fastapi.testclient import TestClient  # noqa: E402

from backend.config import EMO_CLASSES, LENS_DEFS  # noqa: E402
from backend.config import CROP_RULE_FACENET as CROP_RULE, CROP_RULE_LEGACY  # noqa: E402
from backend.server import LENS_CLASSES, app, engine  # noqa: E402

client = TestClient(app)


def _jpeg(color=200):
    frame = np.full((480, 640, 3), color, np.uint8)
    return cv2.imencode(".jpg", frame)[1].tobytes()


def _frame_msg(jpeg):
    return struct.pack("<d", time.time()) + jpeg


def test_config_endpoint():
    cfg = client.get("/config").json()
    assert cfg["emotions"] == EMO_CLASSES
    assert set(LENS_CLASSES) | {"m0"} <= set(cfg["lenses"]) == set(LENS_DEFS)


def test_frontend_is_served_with_no_cache():
    r = client.get("/frontend/index.html")
    assert r.status_code == 200 and r.headers["cache-control"] == "no-cache"
    assert '<script type="module" src="main.js">' in r.text
    assert client.get("/frontend/main.js").headers["cache-control"] == "no-cache"


def test_models_endpoint():
    data = client.get("/models").json()
    assert data["active"] == "best"
    assert all(m["available"] for m in data["models"])


def test_registry_serves_v2_and_keeps_v1_for_comparison():
    keys = {m["key"]: m for m in client.get("/models").json()["models"]}
    assert all(keys[k]["available"] for k in keys)
    # v2 checkpoints carry their own crop rule and fitted calibration
    for k in ["best"] + [f"user{i}" for i in range(1, 7)]:
        assert engine._meta[k]["crop_rule"] == CROP_RULE, k
        assert engine._meta[k]["calibration"]["temperature"] != 1.5, k
    # the old model keeps its legacy crop and hand-set bias
    assert engine._meta["best_v1"]["crop_rule"] == CROP_RULE_LEGACY


def test_set_model_rejects_paths_and_accepts_registry_keys():
    with client.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "set_model", "key": "../final_outputs/best.pt"}))
        assert ws.receive_json()["type"] == "model_error"
        ws.send_text(json.dumps({"type": "set_model", "key": "user2"}))
        msg = ws.receive_json()
        assert msg == {"type": "model_changed", "key": "user2", "label": "Personalized · user2"}


def test_every_frame_gets_exactly_one_reply():
    with client.websocket_connect("/ws") as ws:
        n = 8
        for _ in range(n):
            ws.send_bytes(_frame_msg(_jpeg()))
        ws.send_bytes(struct.pack("<d", 1.0) + b"not a jpeg")
        replies = [ws.receive_json() for _ in range(n + 1)]
        kinds = [r["type"] for r in replies]
        assert set(kinds) <= {"result", "dropped"} and "result" in kinds
        res = next(r for r in replies if r["type"] == "result")
        assert res["faces"] == [] and res["model_key"] == "best" and res["frame_width"] == 640


def test_legacy_text_frame_still_works():
    import base64
    with client.websocket_connect("/ws") as ws:
        url = "data:image/jpeg;base64," + base64.b64encode(_jpeg()).decode()
        ws.send_text(json.dumps({"type": "frame", "ts": 123.0, "data": url}))
        msg = ws.receive_json()
        assert msg["type"] == "result" and msg["ts"] == 123.0


def test_m3_timeline_is_delta_encoded():
    with client.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "set_mode", "mode": "m3"}))
        ws.send_bytes(_frame_msg(_jpeg()))
        out = ws.receive_json()["mode_output"]
        assert out["timeline"].get("$delta") == 1
