import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from backend.config import EMO_CLASSES  # noqa: E402


def make_face(track_id, probs=None, bbox=(100, 100, 150, 150), dominant=None):
    """A face dict shaped like EngineFER.process_frame output."""
    probs = probs or {e: (1.0 if e == "neutral" else 0.0) for e in EMO_CLASSES}
    dom = dominant or max(probs, key=probs.get)
    return {"track_id": track_id, "bbox": list(bbox), "conf": probs[dom],
            "dominant": dom, "probs": dict(probs)}


def one_hot(emotion, p=0.9):
    rest = (1 - p) / (len(EMO_CLASSES) - 1)
    return {e: (p if e == emotion else rest) for e in EMO_CLASSES}


@pytest.fixture
def face():
    return make_face


@pytest.fixture
def onehot():
    return one_hot


def vec(emotion, p=0.9):
    return np.array([one_hot(emotion, p)[e] for e in EMO_CLASSES], dtype=np.float32)
