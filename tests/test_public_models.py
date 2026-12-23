"""The public-model comparison: honest choices, and stored numbers that can be rebuilt."""
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import compare_public_models as cpm  # noqa: E402
from eval_loso import macro_f1  # noqa: E402

PEOPLE = [f"user{i}" for i in range(1, 7)]


@pytest.fixture(scope="module")
def stored():
    df = cpm.load_photos()
    pred, info = cpm.load_predictions(df)
    return df, pred, info, json.loads((cpm.OUT / "summary.json").read_text())


@pytest.fixture(scope="module")
def comparison(stored):
    return cpm.Comparison(*stored[:3], n_boot=2000)


def _toy(good_for_user1, good_for_others):
    """Two crops of one model; each is right only for the people named."""
    who = np.repeat(PEOPLE, 14)
    y = np.tile(np.arange(7), 12)
    df = pd.DataFrame({"y": y, "subject": who, "burst": np.arange(len(y))})
    right, wrong = np.eye(7)[y] + 0.01, np.eye(7)[(y + 1) % 7] + 0.01
    first = (who == "user1")[:, None]
    pred = {f"public/m/{good_for_user1}": np.where(first, right, wrong),
            f"public/m/{good_for_others}": np.where(first, wrong, right),
            "own/loso": right, "own/v7_kd": right, "own/personalized": right}
    return cpm.Comparison(df, pred, {"m": {}}, n_boot=10)


def test_scores_match_the_plain_definition():
    rng = np.random.default_rng(0)
    y, p, b = rng.integers(0, 6, 200), rng.integers(0, 7, 200), rng.integers(0, 30, 200)   # nobody shows class 6
    acc, f1 = cpm.scores(cpm.confusion(y, p, b).sum(0))
    assert acc == pytest.approx(np.mean(y == p))
    assert f1 == pytest.approx(macro_f1(y, p))


def test_crop_is_never_chosen_on_the_person_scored():
    c = _toy("gray", "align")
    # align suits the five others, so user1 has to live with it although gray is perfect for them
    assert c.view_used["m"]["user1"] == "align"
    assert c.f1(c.public["m"], "user1") == 0.0


def test_bias_correction_ignores_the_person_scored():
    pytest.importorskip("scipy")
    c = _toy("gray", "align")
    # Every answer leans to class 0, as our models lean to neutral.
    z = np.log(np.random.default_rng(1).dirichlet(np.ones(7), len(c.y)) + np.eye(7)[c.y]) + 3 * np.eye(7)[0]
    before, me = c.per_person(lambda s: z, debias=True), c.who == "user1"
    assert np.mean(before.argmax(1) == c.y) > np.mean(z.argmax(1) == c.y) + 0.3      # it does correct
    c.y = np.where(me, (c.y + 3) % 7, c.y)              # other labels for user1 ...
    np.testing.assert_allclose(c.per_person(lambda s: z, debias=True)[me], before[me])     # ... change nothing


def test_helpers_for_a_person_are_chosen_on_the_others():
    """With scrambled labels for one person, the vote for that person stays the same."""
    def vote_for_user1(labels):
        df, pred, info = labels, *cpm.load_predictions(cpm.load_photos())
        c = cpm.Comparison(df, pred, info, n_boot=2)
        return c.per_person(c.with_best_public(3))[c.who == "user1"], c
    df = cpm.load_photos()
    before, c = vote_for_user1(df)
    best = sorted(c.ranked, key=lambda n: -np.mean([c.f1(c.views[n][c.view_used[n]["user1"]], s) for s in PEOPLE[1:]]))[:3]
    me = c.who == "user1"
    mean = sum(cpm.logp(c.public[n][me]) for n in best) + 3 * cpm.logp(c.own["loso"][me])
    np.testing.assert_array_equal(before.argmax(1), mean.argmax(1))     # the three best, LOSO counting as much as they do
    np.testing.assert_allclose(np.exp(before).sum(1), 1)
    df.loc[df["subject"] == "user1", "y"] = np.random.default_rng(3).integers(0, 7, me.sum())
    np.testing.assert_allclose(vote_for_user1(df)[0], before)


def test_offsets_do_not_depend_on_storage_precision():
    """Predictions are stored as float32; numeric gradients on those once stopped the fit early."""
    pytest.importorskip("scipy")
    rng = np.random.default_rng(2)
    y, p = rng.integers(0, 7, 300), rng.dirichlet(np.ones(7), 300).astype(np.float32)
    w = np.full(300, 1 / 300)
    single, double = (cpm.fit_offsets(cpm.logp(q), y, w, 0.02, True)(cpm.logp(q)) for q in (p, p.astype(np.float64)))
    np.testing.assert_allclose(single, double, atol=1e-6)


def test_enrolled_photos_are_not_scored(monkeypatch):
    pytest.importorskip("scipy")
    c = _toy("gray", "align")
    fitted, real = [], cpm.fit_offsets
    monkeypatch.setattr(cpm, "fit_offsets", lambda z, *a, **k: fitted.append(len(z)) or real(z, *a, **k))
    scored, f1 = [], cpm.macro_f1
    monkeypatch.setattr(cpm, "macro_f1", lambda y, p: scored.append(len(y)) or f1(y, p))
    c.enrol(c.own["loso"], "user2", 1, 0.05, trials=3)
    assert fitted == [7] * 3 and set(scored) == {7}     # 14 photos, one per emotion shown first


def test_stored_predictions_hold_probabilities_only(stored):
    df, pred, info, _ = stored
    with np.load(cpm.OUT / "predictions.npz") as z:
        assert set(z.files) == set(pred) | {"photos", "info"}      # no photos, no image features
    for k, p in pred.items():
        assert p.shape == (len(df), 7), k
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-3, err_msg=k)
    assert {k.split("/")[1] for k in pred if k.startswith("public/")} == set(info)
    assert len(info) == 23


def _same(new, old, where=""):
    assert type(new) is type(old) or {type(new), type(old)} <= {int, float}, where
    if isinstance(old, dict):
        assert set(new) == set(old), where
        for k in old:
            _same(new[k], old[k], f"{where}/{k}")
    elif isinstance(old, list):
        assert len(new) == len(old), where
        for i, (a, b) in enumerate(zip(new, old)):
            _same(a, b, f"{where}[{i}]")
    elif isinstance(old, float):
        assert new == pytest.approx(old, abs=2e-3), where       # other scipy versions stop a little elsewhere
    else:
        assert new == old, where


def test_whole_summary_can_be_rebuilt(comparison, stored):
    pytest.importorskip("scipy")
    _same(json.loads(json.dumps(cpm.rounded(comparison.summary(stored[0])))), stored[3])


def test_changed_labels_are_refused(stored):
    df = stored[0].copy()
    df.loc[0, "final_label"] = "fear"
    with pytest.raises(SystemExit):
        cpm.load_predictions(df)


def test_summary_matches_the_stored_predictions(comparison, stored):
    summary = stored[3]
    for group, probs in (("own", comparison.own), ("public", comparison.public)):
        assert set(summary[group]) == set(probs) - set(cpm.NOT_RANKED)
        for n in summary[group]:
            assert cpm.rounded(comparison.row(probs[n])) == {
                k: summary[group][n][k] for k in ("user1", "acc_per_person", "macro_f1_per_person", "mean_acc", "mean_macro_f1")}, n
    assert set(summary["not_ranked"]) == set(cpm.NOT_RANKED)


def test_loso_agrees_with_its_own_report(stored):
    loso = json.loads((ROOT / "final_outputs" / "loso_v4" / "summary.json").read_text())["subjects"]
    for s in PEOPLE:
        assert stored[3]["own"]["loso"]["acc_per_person"][s] == pytest.approx(loso[s]["acc"], abs=1e-3)
        assert stored[3]["own"]["loso"]["macro_f1_per_person"][s] == pytest.approx(loso[s]["macro_f1"], abs=1e-3)


def test_benchmark_script_lists_the_stored_models(stored):
    """bench_public_models.py runs at import, so it is only parsed here."""
    tree = ast.parse((ROOT / "scripts" / "bench_public_models.py").read_text())
    models = next(n.value for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "MODELS")
    names = {ast.literal_eval(c.args[0] if c.args else next(k.value for k in c.keywords if k.arg == "name")) for c in models.elts}
    assert names - {"test_vlm"} == set(stored[2])
