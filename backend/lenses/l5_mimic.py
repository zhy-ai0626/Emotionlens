"""L5 · Mimic Game — emotion-mimicking score-attack game."""
import time
import random
from backend.lenses import BaseLens
from backend.config import (
    L5_HIT_THRESHOLD, L5_MAX_SCORE, L5_SCORE_MULTIPLIER, L5_TARGETS,
    L5_TIME_PER_TARGET, L5_TOTAL_ROUNDS, L5_TOTAL_TIME,
)


class MimicGameLens(BaseLens):
    history_window = 5.0   # only the latest frame is read
    id = "m5"
    title = "Mimic Game"

    def __init__(self):
        super().__init__()
        self._target = "happiness"
        self._target_ts = 0.0
        self._score = 0
        self._combo = 0
        self._round = 0
        self._best = 0
        self._game_over = False

    def _on_start(self):
        self._score = 0
        self._combo = 0
        self._round = 0
        self._best = 0
        self._game_over = False
        self._pick_new_target(self.start_ts if self._clock_mode == "external" else time.time())

    def _on_reset(self):
        self._on_start()

    def _pick_new_target(self, now: float):
        """Pick a random target from L5_TARGETS, different from the current one."""
        # Stop before overshooting: last displayed round == L5_TOTAL_ROUNDS.
        if self._round >= L5_TOTAL_ROUNDS or self.elapsed >= L5_TOTAL_TIME:
            self._game_over = True
            self.state = "done"
            return

        self._target = random.choice([e for e in L5_TARGETS if e != self._target])
        self._target_ts = now
        self._round += 1

    def get_output(self, ts: float) -> dict:
        now = self._now(ts)

        if self.state != "running":
            return {
                "target": self._target,
                "target_emoji": self._target,
                "p_target": 0,
                "score": self._score,
                "combo": self._combo,
                "time_left": L5_TIME_PER_TARGET,
                "round": self._round,
                "game_over": self._game_over,
                "best": self._best,
            }

        # Time since target was set
        elapsed_target = now - self._target_ts
        time_left = max(0, L5_TIME_PER_TARGET - elapsed_target)

        # Get current face probs
        faces = self._history[-1]["faces"] if self._history else []
        p_target, on_top = 0.0, False
        if faces:
            f = max(faces, key=lambda f2: f2["bbox"][2] * f2["bbox"][3])
            p_target = f.get("probs", {}).get(self._target, 0)
            on_top = f.get("dominant") == self._target

        # Check hit (score doubled, capped at L5_MAX_SCORE)
        if on_top and p_target > L5_HIT_THRESHOLD:
            gain = (10 + self._combo * 2) * L5_SCORE_MULTIPLIER
            self._score = min(L5_MAX_SCORE, self._score + gain)
            self._combo += 1
            if self._score > self._best:
                self._best = self._score
            if not self._game_over:
                self._pick_new_target(now)
            time_left = L5_TIME_PER_TARGET

        # Check timeout on current target
        if time_left <= 0:
            self._combo = 0  # FAILURE resets combo!
            if not self._game_over:
                self._pick_new_target(now)
            time_left = L5_TIME_PER_TARGET

        # Check total-time game over
        if self.elapsed >= L5_TOTAL_TIME:
            self._game_over = True
            self.state = "done"

        return {
            "target": self._target,
            "target_emoji": self._target,
            "p_target": round(p_target, 4),
            "score": self._score,
            "combo": self._combo,
            "time_left": round(time_left, 1),
            "round": self._round,
            "game_over": self._game_over,
            "best": self._best,
        }
