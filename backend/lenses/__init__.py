"""EmotionLens · Lens base class.

Each lens = one "application" consuming the shared emotion stream.
To add a new application: subclass BaseLens, implement get_output(), register
it in server.LENS_CLASSES and add its title/icon to config.LENS_DEFS.
"""
import time
from collections import deque


class BaseLens:
    """Base class for all emotion-analysis lenses."""

    id: str = ""
    title: str = ""
    # Seconds of frame history to keep. Lenses that only look at the last
    # frame or two override this with a small value, which also keeps their
    # per-frame scans short.
    history_window: float = 600.0

    def __init__(self):
        self.state = "idle"        # idle | running | done | generating
        self.duration = 0          # selected duration in seconds
        self.start_ts = 0.0        # absolute time when "running" began
        self.end_ts = None         # … and when the session ended (stops `elapsed`)
        self._clock_mode = "wall"  # "wall" | "external" (for deterministic replay)
        self._last_ts = 0.0
        self._history = deque()    # [{ts, faces}], oldest on the left

    def _now(self, ts: float | None = None) -> float:
        if self._clock_mode == "external" and ts is not None:
            self._last_ts = float(ts)
            return self._last_ts
        return time.time()

    # ── Control protocol ──────────────────────────────────────

    def handle_control(self, action: str, duration: int | None = None, ts: float | None = None):
        """Handle start/stop/reset control messages from frontend."""
        if action == "start":
            self.state = "running"
            self.end_ts = None
            if ts is not None:
                self._clock_mode = "external"
                self.start_ts = float(ts)
                self._last_ts = float(ts)
            else:
                self._clock_mode = "wall"
                self.start_ts = time.time()
            if duration is not None:
                self.duration = duration
            self._history.clear()
            self._on_start()
        elif action == "stop":
            self.state = "idle"
            self._on_stop()
        elif action == "reset":
            self.state = "idle"
            self.duration = 0
            self.start_ts = 0.0
            self.end_ts = None
            self._clock_mode = "wall"
            self._last_ts = 0.0
            self._history.clear()
            self._on_reset()

    def _on_start(self): pass
    def _on_stop(self): pass
    def _on_reset(self): pass

    # ── Frame feeding ─────────────────────────────────────────

    def add_frame(self, ts: float, faces: list):
        """Store a frame for this lens's private buffer."""
        if self._clock_mode == "external":
            self._last_ts = float(ts)
        self._history.append({"ts": ts, "faces": faces})
        # Drop expired entries from the left: amortised O(1) per frame
        # (was a full list rebuild every frame).
        while self._history and ts - self._history[0]["ts"] >= self.history_window:
            self._history.popleft()

    # ── Async finalisation (override if the lens needs slow work) ──

    def claim_finalize(self) -> bool:
        """Return True exactly once when the lens needs finalize() to run.
        server.py polls this after every frame and schedules finalize()."""
        return False

    async def finalize(self):
        """Slow end-of-session work (e.g. an LLM call). Must not raise."""

    # ── Output (override in subclasses) ────────────────────────

    def get_output(self, ts: float) -> dict:
        """Return the lens-specific mode_output dict for the frontend."""
        raise NotImplementedError

    # ── Helpers ────────────────────────────────────────────────

    @staticmethod
    def _calc_va(probs: dict) -> tuple[float, float]:
        """Compute valence & arousal from emotion probabilities."""
        from backend.config import EMOTION_VA
        v = sum(EMOTION_VA[e]["valence"] * probs.get(e, 0) for e in EMOTION_VA)
        a = sum(EMOTION_VA[e]["arousal"] * probs.get(e, 0) for e in EMOTION_VA)
        return v, a

    @staticmethod
    def _dominant_from_probs(probs: dict) -> str:
        """Get the dominant emotion from a probability dict."""
        if not probs:
            return "neutral"
        return max(probs, key=probs.get)

    def _clock(self) -> float:
        """Now, or the end of the session once it is over."""
        if self.end_ts is not None:
            return self.end_ts
        return self._last_ts if self._clock_mode == "external" else time.time()

    @property
    def elapsed(self) -> float:
        """Seconds elapsed since start (0 if idle)."""
        if self.state not in ("running", "done", "generating"):
            return 0.0
        return max(0.0, self._clock() - self.start_ts)

    @property
    def remaining(self) -> float:
        """Seconds remaining in countdown."""
        if self.state not in ("running", "done", "generating"):
            return 0.0
        return max(0.0, self.duration - self.elapsed)
