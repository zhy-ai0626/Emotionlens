"""L7 · Model Compare — the generic model vs one personalized model on the
focused face, refreshed once per second.

The lens decides *when* to compare; server.py runs the actual inference
(engine.compare_face on the worker thread) and hands the results back:

    face = lens.due(ts, faces, focus_track_id)   # face to compare, or None
    if face is not None:
        lens.set_results(ts, focus_track_id, await compare(face["bbox"]))
    if lens.focus_expired: focus_track_id = None
    out = lens.get_output(ts)

Output shapes (read by frontend/js/lenses/model-compare.js):
    {"status": "no_focus"}
    {"status": "focus_lost", "focus_track_id", "lost_seconds"}
    {"status": "active", "results", "focus_track_id", "compare_keys", "personalized_key"}
"""
from backend.lenses import BaseLens

GENERIC_KEY = "best"
REFRESH_S = 1.0        # at most one comparison per second
FOCUS_GRACE_S = 5.0    # keep the last result this long after the face vanishes


class ModelCompareLens(BaseLens):
    id = "m7"
    title = "Model Compare"
    history_window = 0.0   # does not use frame history

    def __init__(self):
        super().__init__()
        self.personalized_key = "user1"
        self._emit_ts = 0.0
        self._focus_seen = 0.0
        self._out = {"status": "no_focus"}
        self.focus_expired = False

    def set_personalized(self, key: str):
        self.personalized_key = key
        self._emit_ts = 0.0        # recompute on the next frame

    def compare_keys(self) -> list[str]:
        return [GENERIC_KEY, self.personalized_key]

    def due(self, ts: float, faces: list, focus_track_id):
        """Return the focused face if a fresh comparison should run now."""
        self.focus_expired = False
        focus = None
        if focus_track_id is not None:
            focus = next((f for f in faces if f["track_id"] == focus_track_id), None)

        if focus is not None:
            self._focus_seen = ts
            if self._out.get("focus_track_id") != focus_track_id or ts - self._emit_ts >= REFRESH_S:
                return focus
            return None                       # keep showing the last result

        if focus_track_id is None:
            self._out = {"status": "no_focus"}
        elif ts - self._focus_seen > FOCUS_GRACE_S:
            self._out = {"status": "no_focus"}
            self.focus_expired = True          # server clears the connection's focus
        else:
            self._out = {
                "status": "focus_lost",
                "focus_track_id": focus_track_id,
                "lost_seconds": round(ts - self._focus_seen, 1),
            }
        return None

    def set_results(self, ts: float, focus_track_id, results: dict):
        self._out = {
            "status": "active",
            "results": results,
            "focus_track_id": focus_track_id,
            "compare_keys": self.compare_keys(),
            "personalized_key": self.personalized_key,
        }
        self._emit_ts = ts

    def get_output(self, ts: float) -> dict:
        return self._out
