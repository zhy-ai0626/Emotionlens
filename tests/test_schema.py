"""The same facts written in several places must agree."""
import importlib
import json
import re
import sys

from backend.config import EMO_CLASSES, LENS_DEFS, UNCERTAIN_CONF_THRESH
from conftest import ROOT

TRAIN_DIR = ROOT / "training"


def _js(path):
    return (ROOT / "frontend" / path).read_text(encoding="utf-8")


def test_training_class_order_matches_backend():
    sys.path.insert(0, str(TRAIN_DIR / "training"))
    try:
        dataset = importlib.import_module("dataset")
    finally:
        sys.path.pop(0)
    assert dataset.CLASSES == EMO_CLASSES


def test_engine_uses_config_class_order():
    from backend import engine_fer
    assert engine_fer.EMO is EMO_CLASSES


def test_frontend_fallback_emotions_match_backend():
    m = re.search(r"export const EMOTIONS = \[([^\]]*)\]", _js("js/config.js"))
    assert re.findall(r"'(\w+)'", m.group(1)) == EMO_CLASSES


def test_frontend_fallback_lens_defs_match_backend():
    src = _js("js/config.js")
    titles = dict(re.findall(r"(m\d): \{ title: '([^']+)'", src))
    durations = {k: [int(x) for x in re.findall(r"\d+", v)]
                 for k, v in re.findall(r"(m\d): \{.*?durations: \[([^\]]*)\]", src)}  # one line each
    assert titles == {k: v["title"] for k, v in LENS_DEFS.items()}
    assert durations == {k: v["durations"] for k, v in LENS_DEFS.items()}


def test_every_mode_tab_has_a_lens_def():
    html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    tabs = set(re.findall(r'class="mode-tab[^"]*"[^>]*data-mode="(m\d)"', html))
    assert tabs and tabs <= set(LENS_DEFS)


def test_subject_split_single_source():
    split = {k: v for k, v in json.loads((TRAIN_DIR / "self_subject_split.json")
                                         .read_text()).items() if not k.startswith("_")}
    sys.path.insert(0, str(TRAIN_DIR))
    sys.path.insert(0, str(TRAIN_DIR / "training"))
    try:
        merge = importlib.import_module("merge_ferplus")
        train = importlib.import_module("train")
    finally:
        sys.path.pop(0); sys.path.pop(0)
    assert merge.SELF_SUBJECT_SPLIT == split == train.SELF_SUBJECT_SPLIT
    assert set(split.values()) <= {"train", "val", "test"}


def test_frontend_uncertain_limit_matches_the_backend():
    m = re.search(r"uncertainBelow: ([\d.]+)", _js("js/config.js"))
    assert float(m.group(1)) == UNCERTAIN_CONF_THRESH
    assert "LIMITS.uncertainBelow" in _js("js/sidebar.js")
