"""L6 · Dining Group — bucketized per-track voting + live pie + timeline + verdict.

Semantics:
    Every _BUCKET_MAP[duration] seconds we close a bucket. Inside a bucket
    each track_id contributes AT MOST ONE vote (Q9: 每 track_id 每桶一票),
    determined by argmax over the mean of that track's per-frame prob vectors
    in the bucket. Tracks with fewer than _MIN_FRAMES samples in the bucket
    are skipped (matches tracker._MIN_HITS=3). Empty buckets are not emitted
    to the timeline (Q10). Cumulative counters accumulate across buckets and
    drive both the running pie chart and the final verdict.
"""
import time
import numpy as np
from backend.lenses import BaseLens
from backend.config import (
    EMOTION_VA, EMO_CLASSES,
    L1_VERDICT_HI, L1_VERDICT_MD, L1_VERDICT_LO,
)


class DiningGroupLens(BaseLens):
    id = "m6"
    title = "Dining Group"

    # duration (s) → bucket size (s)
    _BUCKET_MAP = {30: 1.0, 60: 2.0, 180: 5.0, 600: 10.0}
    # per-track per-bucket vote threshold — aligned with tracker._MIN_HITS (Q9)
    _MIN_FRAMES = 3

    def __init__(self):
        super().__init__()
        self._current_bucket = {}          # {track_id: {"probs_sum": np.array(7), "n": int}}
        self._bucket_start_t = 0.0         # elapsed(s) at bucket open
        self._timeline = []                # [{t, counts:{emo:int}, total:int}]
        self._cum_counts = {e: 0 for e in EMO_CLASSES}
        self._cum_v = 0.0
        self._cum_person_windows = 0
        self._unique_track_ids = set()
        self._current_dominant = None
        self._result = None

    def _reset_state(self):
        self._current_bucket = {}
        self._bucket_start_t = 0.0
        self._timeline = []
        self._cum_counts = {e: 0 for e in EMO_CLASSES}
        self._cum_v = 0.0
        self._cum_person_windows = 0
        self._unique_track_ids = set()
        self._current_dominant = None
        self._result = None

    def _on_start(self):
        self._reset_state()

    def _on_stop(self):
        # Q8 (mirrors m1): Stop = wipe everything back to idle
        self._reset_state()

    def _on_reset(self):
        self._reset_state()

    def _bucket_size(self) -> float:
        # Session is unbounded (user controls Start/Stop), so bucket is fixed
        # at the finest granularity we support.
        return 1.0

    def handle_control(self, action: str, duration: int | None = None, ts: float | None = None):
        # Stop = finalize session with a verdict (not wipe back to idle).
        # User picks the session length manually now.
        if action == "stop" and self.state == "running":
            elapsed_now = self._now(ts) - self.start_ts
            self._close_current_bucket(elapsed_now)
            self._result = self._make_result()
            self.state = "done"
            return
        super().handle_control(action, duration, ts=ts)

    def _close_current_bucket(self, close_elapsed: float):
        # Accumulate this bucket into the cumulative counters.
        for tid, data in self._current_bucket.items():
            if data["n"] < self._MIN_FRAMES:
                continue
            mean_probs = data["probs_sum"] / data["n"]
            dom_idx = int(np.argmax(mean_probs))
            dom = EMO_CLASSES[dom_idx]
            self._cum_counts[dom] += 1
            v = 0.0
            for i, e in enumerate(EMO_CLASSES):
                v += EMOTION_VA[e]["valence"] * float(mean_probs[i])
            self._cum_v += v
            self._cum_person_windows += 1
            self._unique_track_ids.add(tid)
        # Always emit a bucket point so the timeline x-axis is uniform and
        # each emotion line stays flat through gaps ("没变就是平的").
        cum_snapshot = dict(self._cum_counts)
        cum_total = sum(cum_snapshot.values())
        self._timeline.append({
            "t": round(close_elapsed, 2),
            "counts": cum_snapshot,       # cumulative — same key the frontend reads
            "total": cum_total,
        })
        if cum_total > 0:
            self._current_dominant = max(cum_snapshot, key=cum_snapshot.get)
        self._current_bucket = {}

    def add_frame(self, ts: float, faces: list):
        if self.state != "running":
            return
        elapsed = self._now(ts) - self.start_ts
        bs = self._bucket_size()
        # Close every bucket whose window has fully passed
        while elapsed - self._bucket_start_t >= bs:
            self._close_current_bucket(self._bucket_start_t + bs)
            self._bucket_start_t += bs
        # Accumulate this frame into the (still-open) bucket
        for f in faces:
            tid = f.get("track_id")
            if tid is None:
                continue
            probs = f.get("probs", {}) or {}
            probs_vec = np.array(
                [float(probs.get(e, 0.0) or 0.0) for e in EMO_CLASSES],
                dtype=np.float32,
            )
            if tid not in self._current_bucket:
                self._current_bucket[tid] = {
                    "probs_sum": np.zeros(7, dtype=np.float32),
                    "n": 0,
                }
            self._current_bucket[tid]["probs_sum"] += probs_vec
            self._current_bucket[tid]["n"] += 1

    def _make_result(self) -> dict:
        total = sum(self._cum_counts.values())
        if total == 0:
            return {
                "distribution": {e: 0.0 for e in EMO_CLASSES},
                "dominant": "neutral",
                "satisfaction": 0,
                "positive_ratio": 0,
                "neutral_ratio": 0,
                "negative_ratio": 0,
                "verdict": "Not enough samples",
                "total_person_windows": 0,
                "unique_people": 0,
            }
        dist = {e: round(c / total, 4) for e, c in self._cum_counts.items()}
        pos = self._cum_counts.get("happiness", 0) + self._cum_counts.get("surprise", 0)
        neu = self._cum_counts.get("neutral", 0)
        neg = total - pos - neu
        mean_v = self._cum_v / max(self._cum_person_windows, 1)
        satisfaction = int(max(0, min(100, round((mean_v + 1) / 2 * 100))))

        # Q12: room-flavored verdict, thresholds reuse L1 constants
        if satisfaction >= L1_VERDICT_HI:
            verdict = "Cheerful room \U0001f44d"
        elif satisfaction >= L1_VERDICT_MD:
            verdict = "Positive vibe"
        elif satisfaction >= L1_VERDICT_LO:
            verdict = "Mixed mood"
        else:
            verdict = "Somber room"

        return {
            "distribution": dist,
            "dominant": max(self._cum_counts, key=self._cum_counts.get),
            "satisfaction": satisfaction,
            "positive_ratio": round(pos / total, 4),
            "neutral_ratio": round(neu / total, 4),
            "negative_ratio": round(neg / total, 4),
            "verdict": verdict,
            "total_person_windows": self._cum_person_windows,
            "unique_people": len(self._unique_track_ids),
        }

    def get_output(self, ts: float) -> dict:
        # Manual mode: no timer auto-end; session ends when handle_control("stop")
        # fires or the connection resets.
        total_cum = sum(self._cum_counts.values()) or 1
        live_dist = {e: round(c / total_cum, 4) for e, c in self._cum_counts.items()}

        bs = self._bucket_size()
        elapsed = self.elapsed
        bucket_pos = 0.0
        if self.state == "running" and elapsed > 0:
            bucket_pos = min(1.0, max(0.0, (elapsed - self._bucket_start_t) / bs))

        # People currently confirmed inside the still-open bucket
        live_confirmed = sum(
            1 for d in self._current_bucket.values() if d["n"] >= self._MIN_FRAMES
        )

        out = {
            "state": self.state,
            "duration": self.duration,
            "elapsed": round(elapsed, 1),
            "remaining": round(self.remaining, 1),
            "bucket_size": bs,
            "bucket_progress": round(bucket_pos, 3),
            "current_confirmed_people": live_confirmed,
            "timeline": list(self._timeline),
            "cumulative_counts": dict(self._cum_counts),
            "live_distribution": live_dist,
            "total_person_windows": self._cum_person_windows,
            "unique_people": len(self._unique_track_ids),
            "current_dominant": self._current_dominant or "neutral",
        }
        if self.state == "done":
            out["result"] = self._result
        return out
