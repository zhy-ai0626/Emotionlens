"""Delta encoding of timelines: what the client rebuilds must equal the full list."""
import json
import random

import pytest

from backend.delta import DeltaState


def client_apply(cache, key, d):
    """Python port of frontend/js/delta.js (DeltaDecoder._apply)."""
    arr = list(d["items"]) if d["reset"] else cache.get(key, []) + d["items"]
    if len(arr) > d["len"]:
        arr = arr[len(arr) - d["len"]:]
    cache[key] = arr
    return arr, len(arr) == d["len"]


@pytest.mark.parametrize("seed", range(3))
def test_random_roundtrip(seed):
    rng = random.Random(seed)
    st, cache = DeltaState(), {}
    tl, markers, t = [], [], 0.0
    full_bytes = delta_bytes = 0
    for _ in range(5000):
        r = rng.random()
        if r < 0.003:
            tl, markers, t = [], [], 0.0                       # lens reset
        elif r < 0.006:
            st.clear(); cache.clear()                          # set_mode
        else:
            if rng.random() < 0.5:
                t = round(t + 0.5, 1)
                tl.append({"t": t, "probs": {"a": rng.random()}})
                tl = tl[-600:]                                 # m3 truncation
            if rng.random() < 0.05:
                markers.append({"t": t, "emotion": "x"})       # may share t
        out = {"timeline": list(tl), "markers": list(markers), "elapsed": t}
        enc = st.encode("m3", out)
        full_bytes += len(json.dumps(out)); delta_bytes += len(json.dumps(enc))
        for k in ("timeline", "markers"):
            arr, ok = client_apply(cache, k, enc[k])
            assert ok and arr == out[k]
    assert delta_bytes < full_bytes / 10


def test_nested_result_not_mutated():
    st = DeltaState()
    result = {"advice": "x", "timeline": [{"t": 0.1}, {"t": 0.2}]}
    enc = st.encode("m4", {"state": "done", "result": result})
    assert isinstance(result["timeline"], list)                  # lens object intact
    assert enc["result"]["timeline"]["reset"] and enc["result"]["timeline"]["len"] == 2
    enc2 = st.encode("m4", {"state": "done", "result": result})
    assert enc2["result"]["timeline"] == {"$delta": 1, "reset": False, "items": [], "len": 2}


def test_modes_without_series_untouched():
    st = DeltaState()
    out = {"risk_level": 0.3}
    assert st.encode("m2", out) is out
