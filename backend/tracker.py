"""Per-connection IoU face tracker with EMA smoothing (probs or logits).

Pure Python + numpy (no torch), so it can be unit-tested on its own.
One FaceTracker belongs to one WebSocket connection (see server.py).
"""
import numpy as np

from backend.config import (
    EMA_GAMMA, TRACK_IOU_THRESH, TRACK_MAX_MISS, TRACK_MIN_HITS, TRACK_REJOIN_S,
)


def iou(a, b):
    """IoU of two (x, y, w, h) boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float32)
    z = z - np.max(z)
    e = np.exp(z)
    s = float(np.sum(e))
    return (e / s) if s > 0 else np.full_like(z, 1.0 / len(z))


class FaceTracker:
    """Greedy IoU matching of detections to tracks.

    * A track is reported only after TRACK_MIN_HITS consecutive matches.
    * Box and logits/probabilities are EMA-smoothed (weight EMA_GAMMA on newest).
    * A track survives TRACK_MAX_MISS unmatched frames, then is dropped.
    * A new face that appears where a confirmed one was last seen, at most
      TRACK_REJOIN_S ago, is the same person coming back and gets the old ID;
      its smoothing starts afresh. Needs the frame time (`now`).
    * Otherwise IDs are never reused within one tracker.
    """

    def __init__(self, start_id: int = 1):
        self._tracks = []
        self._lost = []            # dropped tracks that may still come back
        self._next_id = start_id

    @property
    def next_id(self) -> int:
        return self._next_id

    def reset(self):
        self._tracks = []
        self._lost = []

    def reading(self, track_id):
        """(smoothed logits, newest logits or None if unmatched this frame) of
        a track fed by update_logits; None when the track is gone."""
        for t in self._tracks:
            if t['id'] == track_id and t['logits'] is not None:
                return t['logits'], (t['raw'] if t['miss'] == 0 else None)
        return None

    def _returning_id(self, rect):
        """ID of the lost person who was last seen where `rect` appeared."""
        best_v, best = TRACK_IOU_THRESH, None
        for t in self._lost:
            v = iou(t['ri'], rect)
            if v > best_v:
                best_v, best = v, t
        if best is None:
            return None
        self._lost.remove(best)
        return best['id']

    def _step(self, raw_rects, raw_vecs, is_logits: bool, now=None):
        a = EMA_GAMMA
        used_det, used_trk = set(), set()

        for ti, t in enumerate(self._tracks):
            best_v, best_di = TRACK_IOU_THRESH, -1
            for di, r in enumerate(raw_rects):
                if di in used_det:
                    continue
                v = iou(t['ri'], r)
                if v > best_v:
                    best_v, best_di = v, di
            if best_di >= 0:
                used_det.add(best_di)
                used_trk.add(ti)
                nr = raw_rects[best_di]
                t['rf'] = [a * nr[i] + (1 - a) * t['rf'][i] for i in range(4)]
                t['ri'] = [int(v) for v in t['rf']]
                vec = np.asarray(raw_vecs[best_di], dtype=np.float32)
                if is_logits:
                    if t['logits'] is None:
                        t['logits'] = vec.copy()
                    else:
                        t['logits'] = a * vec + (1 - a) * t['logits']
                    t['raw'] = vec
                    t['probs'] = _softmax(t['logits'])
                else:
                    t['probs'] = a * vec + (1 - a) * t['probs']
                t['hits'] += 1
                t['miss'] = 0
                t['seen'] = now
                if t['hits'] >= TRACK_MIN_HITS:
                    t['ok'] = t['known'] = True

        surviving = []
        for ti, t in enumerate(self._tracks):
            if ti not in used_trk:
                t['hits'] = 0
                t['miss'] += 1
            if t['miss'] <= TRACK_MAX_MISS:
                surviving.append(t)
            elif t['known'] and t['seen'] is not None:
                self._lost.append(t)
        self._tracks = surviving
        self._lost = [t for t in self._lost
                      if now is not None and now - t['seen'] <= TRACK_REJOIN_S]

        for di, r in enumerate(raw_rects):
            if di not in used_det:
                vec = np.asarray(raw_vecs[di], dtype=np.float32).copy()
                old_id = self._returning_id(r)
                self._tracks.append({
                    'id': self._next_id if old_id is None else old_id,
                    'rf': [float(v) for v in r],
                    'ri': list(r),
                    'logits': vec if is_logits else None,
                    'raw': vec if is_logits else None,
                    'probs': _softmax(vec) if is_logits else vec,
                    'hits': 1, 'miss': 0, 'ok': False,
                    'known': old_id is not None,      # has been shown at some time
                    'seen': now,
                })
                if old_id is None:
                    self._next_id += 1

        return [(t['id'], t['ri'], t['probs'])
                for t in self._tracks if t['ok'] and t['miss'] <= TRACK_MAX_MISS]

    def update(self, raw_rects, raw_probs_list, now=None):
        """raw_rects: [(x, y, w, h)]; raw_probs_list: [np.ndarray(7)];
        now: the frame's time in seconds (without it nobody gets an ID back).
        Returns [(track_id, (x, y, w, h), probs)] for confirmed tracks."""
        return self._step(raw_rects, raw_probs_list, is_logits=False, now=now)

    def update_logits(self, raw_rects, raw_logits_list, now=None):
        """EMA-smooth calibrated logits, returning normalized softmax probs."""
        return self._step(raw_rects, raw_logits_list, is_logits=True, now=now)
