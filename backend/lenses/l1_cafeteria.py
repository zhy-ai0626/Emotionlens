"""L1 · Dining Single — single-person timeline + verdict.

Focus is chosen at Start time (frontend auto-picks largest bbox if user
hasn't clicked a face). During a running session the lens receives only
frames matching the focused track_id (filtered by server.py). When that
track disappears the lens pauses its timer; if it stays lost past
_FOCUS_LOST_TIMEOUT the session auto-completes with whatever samples were
accumulated.

The output shape is documented at the bottom of get_output.
"""
import time
from backend.lenses import BaseLens
from backend.config import (
    EMO_CLASSES,
    L1_MIN_FACES, L1_VERDICT_HI, L1_VERDICT_MD, L1_VERDICT_LO,
)


class CafeteriaMoodLens(BaseLens):
    id = "m1"
    title = "Dining Single"

    _FOCUS_LOST_TIMEOUT = 10.0  # seconds — after this the session force-ends

    def __init__(self):
        super().__init__()
        self._timeline = []                       # [{t, probs, dominant}]
        self._cum_probs = {e: 0.0 for e in EMO_CLASSES}
        self._cum_v = 0.0
        self._cum_n = 0
        self._dom_counts = {e: 0 for e in EMO_CLASSES}
        self._pos_cnt = 0
        self._neu_cnt = 0
        self._neg_cnt = 0
        self._last_snapshot_t = -1.0
        self._focus_lost_since = None             # None or absolute ts
        self._pause_accum = 0.0                   # total paused seconds
        self._result = None
        self._current_probs = None
        self._current_dominant = None
        self._current_conf = 0.0

    # ── Reset helpers ─────────────────────────────────────────
    def _reset_state(self):
        self._timeline = []
        self._cum_probs = {e: 0.0 for e in EMO_CLASSES}
        self._cum_v = 0.0
        self._cum_n = 0
        self._dom_counts = {e: 0 for e in EMO_CLASSES}
        self._pos_cnt = self._neu_cnt = self._neg_cnt = 0
        self._last_snapshot_t = -1.0
        self._focus_lost_since = None
        self._pause_accum = 0.0
        self._result = None
        self._current_probs = None
        self._current_dominant = None
        self._current_conf = 0.0

    def _on_start(self):
        self._reset_state()

    def _on_stop(self):
        # Q8: Stop = clear everything back to idle
        self._reset_state()

    def _on_reset(self):
        self._reset_state()

    def handle_control(self, action: str, duration: int | None = None, ts: float | None = None):
        # Manual-only session: Stop = finalize with a verdict, not wipe.
        # User picks the session length; the timer no longer auto-ends.
        if action == "stop" and self.state == "running":
            self._result = self._make_result()
            self.state = "done"
            return
        super().handle_control(action, duration, ts=ts)

    # ── Timing overrides (pause-aware) ────────────────────────
    def _snapshot_interval(self) -> float:
        return 2.0 if self.duration >= 600 else 1.0

    @property
    def elapsed(self) -> float:
        if self.state not in ("running", "done"):
            return 0.0
        now = self._last_ts if self._clock_mode == "external" else time.time()
        base = now - self.start_ts - self._pause_accum
        if self._focus_lost_since is not None:
            base -= (now - self._focus_lost_since)
        return max(0.0, base)

    # ── Frame ingest (server has already filtered to focus track) ──
    def add_frame(self, ts: float, faces: list):
        if self.state != "running":
            return

        now = self._now(ts)
        if not faces:
            # Focus is gone this frame
            if self._focus_lost_since is None:
                self._focus_lost_since = now
            return

        # Focus present — regained if we were paused
        if self._focus_lost_since is not None:
            self._pause_accum += now - self._focus_lost_since
            self._focus_lost_since = None

        f = faces[0]                               # server filter → 1 face max
        probs = f.get("probs", {}) or {}
        self._current_probs = probs
        self._current_dominant = f.get("dominant", "neutral")
        self._current_conf = float(f.get("conf", probs.get(self._current_dominant, 0.0) or 0.0))

        for e in EMO_CLASSES:
            self._cum_probs[e] += float(probs.get(e, 0.0) or 0.0)
        v, _ = self._calc_va(probs)
        self._cum_v += v
        self._cum_n += 1

        dom = self._current_dominant
        self._dom_counts[dom] = self._dom_counts.get(dom, 0) + 1
        if dom in ("happiness", "surprise"):
            self._pos_cnt += 1
        elif dom == "neutral":
            self._neu_cnt += 1
        else:
            self._neg_cnt += 1

        # Timeline snapshot (adaptive interval, aligned to running elapsed)
        elapsed = self.elapsed
        interval = self._snapshot_interval()
        if self._last_snapshot_t < 0.0 or elapsed - self._last_snapshot_t >= interval:
            self._last_snapshot_t = elapsed
            self._timeline.append({
                "t": round(elapsed, 2),
                "probs": {e: round(float(probs.get(e, 0.0) or 0.0), 4) for e in EMO_CLASSES},
                "dominant": dom,
            })

    # ── Result builder ────────────────────────────────────────
    def _make_result(self) -> dict:
        n = self._cum_n
        if n < L1_MIN_FACES:
            return {
                "distribution": {e: 0.0 for e in EMO_CLASSES},
                "main_emotion": "neutral",
                "satisfaction": 0,
                "positive_ratio": 0,
                "neutral_ratio": 0,
                "negative_ratio": 0,
                "verdict": "Not enough samples",
                "n_samples": n,
            }
        total_p = sum(self._cum_probs.values()) or 1.0
        dist = {e: round(v / total_p, 4) for e, v in self._cum_probs.items()}
        mean_v = self._cum_v / n
        satisfaction = int(max(0, min(100, round((mean_v + 1) / 2 * 100))))

        if satisfaction >= L1_VERDICT_HI:
            verdict = "Very satisfied \U0001f44d"
        elif satisfaction >= L1_VERDICT_MD:
            verdict = "Satisfied"
        elif satisfaction >= L1_VERDICT_LO:
            verdict = "Mixed"
        else:
            verdict = "Unsatisfied"

        return {
            "distribution": dist,
            "main_emotion": max(self._dom_counts, key=self._dom_counts.get) if self._dom_counts else "neutral",
            "satisfaction": satisfaction,
            "positive_ratio": round(self._pos_cnt / n, 4),
            "neutral_ratio": round(self._neu_cnt / n, 4),
            "negative_ratio": round(self._neg_cnt / n, 4),
            "verdict": verdict,
            "n_samples": n,
        }

    # ── Frame-driven output ───────────────────────────────────
    def get_output(self, ts: float) -> dict:
        # Focus-loss timeout → force done
        now = self._now(ts)
        if self.state == "running" and self._focus_lost_since is not None:
            lost_dur = now - self._focus_lost_since
            if lost_dur > self._FOCUS_LOST_TIMEOUT:
                self.state = "done"
                self._result = self._make_result()

        # Manual mode: no timer auto-end; user calls Stop to finalize.
        # Focus-loss timeout above still applies as a safety net.

        # Live satisfaction from cumulative valence (Q7 · live = cumulative)
        live_sat = 0
        if self._cum_n > 0:
            mean_v = self._cum_v / self._cum_n
            live_sat = int(max(0, min(100, round((mean_v + 1) / 2 * 100))))

        # Live cumulative distribution for pie chart
        total_p = sum(self._cum_probs.values()) or 1.0
        live_dist = {e: round(v / total_p, 4) for e, v in self._cum_probs.items()}

        paused = self._focus_lost_since is not None and self.state == "running"
        pause_sec = round(now - self._focus_lost_since, 1) if paused else 0.0

        out = {
            "state": self.state,
            "duration": self.duration,
            "elapsed": round(self.elapsed, 1),
            "remaining": round(self.remaining, 1),
            "n_samples": self._cum_n,
            "timeline": list(self._timeline),
            "current_probs": self._current_probs or {e: 0.0 for e in EMO_CLASSES},
            "current_dominant": self._current_dominant or "neutral",
            "current_conf": round(self._current_conf, 4),
            "live_satisfaction": live_sat,
            "live_distribution": live_dist,
            "paused": paused,
            "pause_seconds": pause_sec,
            "focus_timeout": self._FOCUS_LOST_TIMEOUT,
        }
        if self.state == "done":
            out["result"] = self._result
        return out
