"""Incremental (delta) encoding of the growing time series in mode_output.

Lenses return their whole timeline on every frame (m3 keeps up to 600
points ≈ 105 KB of JSON). Re-sending it at 10-30 FPS wastes bandwidth and
JSON work on both ends, so server.py replaces each listed field with

    {"$delta": 1, "reset": bool, "items": [new points], "len": N}

and frontend/js/delta.js (DeltaDecoder) rebuilds the full list before the
rendering code sees it. Lens code is unchanged.

Rules
  * Lenses keep their points as dicts and return shallow copies of the list,
    so the same point is the same object across frames. We remember the
    last point object we sent; everything after it in the current list is
    new. (Comparing "t" values is not enough: two points can share a t.)
  * If that object is no longer in the list (the lens was reset) or nothing
    was sent yet, the full list is sent with reset=True.
  * "len" is the authoritative length: the client trims old points from the
    front to match it (m3 drops points beyond 600), and if its rebuilt list
    still has the wrong length it sends {"type": "resync"} and the server
    answers with full lists on the next frame.
  * The per-connection state must be cleared (DeltaState.clear) on every
    set_mode and resync.
"""
from __future__ import annotations

# mode -> paths of list fields to delta-encode
DELTA_FIELDS: dict[str, list[tuple[str, ...]]] = {
    "m1": [("timeline",)],
    "m3": [("timeline",), ("markers",)],
    "m4": [("result", "timeline")],
    "m6": [("timeline",)],
}


class DeltaState:
    """What has been sent on one connection: (mode, path) -> last point sent.

    Holding a reference (not id()) keeps the object alive, so its identity
    can't be reused by a new point.
    """

    def __init__(self):
        self._last: dict[tuple, object] = {}

    def clear(self):
        self._last.clear()

    def encode(self, mode: str, out: dict) -> dict:
        paths = DELTA_FIELDS.get(mode)
        if not paths or not isinstance(out, dict):
            return out
        for path in paths:
            out = self._encode_path(mode, out, path)
        return out

    def _encode_path(self, mode, out, path):
        key = (mode, path)
        # Walk to the parent, copying dicts on the way so lens-owned objects
        # (e.g. a cached self._result) are never mutated.
        parent = out = dict(out)
        for name in path[:-1]:
            child = parent.get(name)
            if not isinstance(child, dict):
                self._last.pop(key, None)   # field absent → next send is full
                return out
            child = dict(child)
            parent[name] = child
            parent = child
        field = path[-1]
        series = parent.get(field)
        if not isinstance(series, list):
            self._last.pop(key, None)
            return out

        last = self._last.get(key)
        start = None                      # index of the first unsent point
        if last is not None:
            for i in range(len(series) - 1, -1, -1):   # new points are at the end
                if series[i] is last:
                    start = i + 1
                    break
        if start is None:
            enc = {"$delta": 1, "reset": True, "items": series, "len": len(series)}
        else:
            enc = {"$delta": 1, "reset": False, "items": series[start:], "len": len(series)}
        if series:
            self._last[key] = series[-1]
        else:
            self._last.pop(key, None)
        parent[field] = enc
        return out
