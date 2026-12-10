"""Per-connection IoU face tracker with EMA smoothing.

Pure Python + numpy (no torch), so it can be unit-tested on its own.
One FaceTracker belongs to one WebSocket connection (see server.py).
"""
from backend.config import EMA_GAMMA, TRACK_IOU_THRESH, TRACK_MAX_MISS, TRACK_MIN_HITS


def iou(a, b):
    """IoU of two (x, y, w, h) boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


class FaceTracker:
    """Greedy IoU matching of detections to tracks.

    * A track is reported only after TRACK_MIN_HITS consecutive matches.
    * Box and probabilities are EMA-smoothed (weight EMA_GAMMA on the newest).
    * A track survives TRACK_MAX_MISS unmatched frames, then is dropped.
    * IDs are never reused within one tracker.
    """

    def __init__(self, start_id: int = 1):
        self._tracks = []
        self._next_id = start_id

    @property
    def next_id(self) -> int:
        return self._next_id

    def reset(self):
        self._tracks = []

    def update(self, raw_rects, raw_probs_list):
        """raw_rects: [(x, y, w, h)]; raw_probs_list: [np.ndarray(7)].
        Returns [(track_id, (x, y, w, h), probs)] for confirmed tracks."""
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
                t['probs'] = a * raw_probs_list[best_di] + (1 - a) * t['probs']
                t['hits'] += 1
                t['miss'] = 0
                if t['hits'] >= TRACK_MIN_HITS:
                    t['ok'] = True

        surviving = []
        for ti, t in enumerate(self._tracks):
            if ti not in used_trk:
                t['hits'] = 0
                t['miss'] += 1
            if t['miss'] <= TRACK_MAX_MISS:
                surviving.append(t)
        self._tracks = surviving

        for di, r in enumerate(raw_rects):
            if di not in used_det:
                self._tracks.append({
                    'id': self._next_id,
                    'rf': [float(v) for v in r],
                    'ri': list(r),
                    'probs': raw_probs_list[di].copy(),
                    'hits': 1, 'miss': 0, 'ok': False,
                })
                self._next_id += 1

        return [(t['id'], t['ri'], t['probs'])
                for t in self._tracks if t['ok'] and t['miss'] <= TRACK_MAX_MISS]
