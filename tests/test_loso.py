"""LOSO bookkeeping: nobody may be tested by a model that has seen them."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "training" / "training"), str(ROOT / "training")]

import eval_loso  # noqa: E402
import loso_folds  # noqa: E402
import merge_ferplus  # noqa: E402
from dataset import EmotionDataset  # noqa: E402
from train import atomic_save, load_resume_state, self_subjects_by_split  # noqa: E402

PEOPLE = [f"user{i}" for i in range(1, 7)]
SCRIPT = (ROOT / "training" / "colab_run.sh").read_text()


def _datasets(tmp_path, val, test):
    df = merge_ferplus.load_ours(val_subject=val, test_subject=test)
    for split in ("train", "val", "test"):
        df[df["split"] == split].to_csv(tmp_path / f"{split}.csv", index=False)
    return [EmotionDataset(tmp_path / f"{s}.csv") for s in ("train", "val", "test")]


def _val_of(subject):
    return loso_folds.val_subject(subject, PEOPLE)


@pytest.mark.parametrize("test", PEOPLE)
def test_every_fold_keeps_its_person_out(tmp_path, test):
    val = _val_of(test)
    split = self_subjects_by_split(*_datasets(tmp_path, val, test))
    assert split["test"] == [test] and split["val"] == [val]
    assert split["train"] == sorted(set(PEOPLE) - {test, val})


def test_everyone_validates_once_and_user5_matches_the_v4_split():
    assert sorted(map(_val_of, PEOPLE)) == PEOPLE
    assert _val_of("user5") == "user1"
    assert loso_folds.people(loso_folds.used_rows()) == PEOPLE


def test_rule_gives_the_folds_of_the_published_run():
    subjects = json.loads((ROOT / "final_outputs" / "loso_v4" / "summary.json").read_text())["subjects"]
    assert {s: r["val"] for s, r in subjects.items()} == {s: [_val_of(s)] for s in PEOPLE}


def test_training_stops_if_a_person_is_in_two_splits(tmp_path):
    train, val, test = _datasets(tmp_path, "user1", "user5")
    train.df = pd.concat([train.df, test.df.head(1)], ignore_index=True)
    with pytest.raises(ValueError, match="user5"):
        self_subjects_by_split(train, val, test)


def test_colab_script_refuses_teachers(tmp_path):
    env = {"PATH": "/usr/bin:/bin", "LOSO_ONLY": "1", "TEACHER_CKPTS": "v4.pt",
           "RESULTS": str(tmp_path / "r"), "ROOT": str(tmp_path)}
    r = subprocess.run(["bash", str(ROOT / "training" / "colab_run.sh")], env=env, capture_output=True, text=True)
    assert r.returncode == 1 and "TEACHER_CKPTS" in r.stderr and not (tmp_path / "r").exists()


@pytest.mark.parametrize("change, error", [
    ({}, None),
    ({"self_subjects": None}, "does not record"),
    ({"self_subjects": {"train": ["user2"], "val": ["user3"], "test": ["user4"]}}, "not a fold"),
    ({"self_subjects": {"train": ["user1"], "val": ["user3"], "test": ["user1"]}}, "not a fold"),
    ({"teachers": ["v4.pt"]}, "distilled"),
    ({"calibration": None}, "unfinished"),
])
def test_check_fold(tmp_path, change, error):
    ck = {"self_subjects": {"train": ["user2"], "val": ["user3"], "test": ["user1"]},
          "teachers": [], "calibration": {"temperature": 1.0}, **change}
    torch.save(ck, tmp_path / "best.pt")
    if error is None:
        eval_loso.check_fold(tmp_path / "best.pt", "user1")
    else:
        with pytest.raises(ValueError, match=error):
            eval_loso.check_fold(tmp_path / "best.pt", "user1")


def test_people_are_the_unit_of_the_mean():
    r = eval_loso.mean_sd_ci([0.2, 0.4, 0.6, 0.8, 0.4, 0.6])
    assert r["mean"] == pytest.approx(0.5) and r["sd"] == pytest.approx(np.std([.2, .4, .6, .8, .4, .6], ddof=1))
    assert r["ci95"][1] - r["mean"] == pytest.approx(2.571 * r["sd"] / 6 ** 0.5)


def _run_dir(tmp_path, best_epoch=2):
    history = [{"epoch": 1, "val_score": 0.5}, {"epoch": 2, "val_score": 0.6}, {"epoch": 3, "val_score": 0.6}]
    atomic_save({"epoch": 3, "history": history}, tmp_path / "last.pt")
    atomic_save({"epoch": best_epoch, "w": torch.zeros(1000)}, tmp_path / "best.pt")
    return tmp_path


def test_interrupted_run_resumes(tmp_path):
    assert load_resume_state(tmp_path, "cpu") is None
    assert load_resume_state(_run_dir(tmp_path), "cpu")["epoch"] == 3
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("damage", ["last.pt", "best.pt", "missing best", "older best"])
def test_damaged_run_starts_over_instead_of_crashing(tmp_path, damage):
    d = _run_dir(tmp_path, best_epoch=1 if damage == "older best" else 2)
    if damage.endswith(".pt"):
        data = (d / damage).read_bytes()
        (d / damage).write_bytes(data[:len(data) // 2])
    elif damage == "missing best":
        (d / "best.pt").unlink()
    assert load_resume_state(d, "cpu") is None


@pytest.mark.parametrize("best, done", [
    ({"calibration": {"temperature": 1.0}, "epoch": 2, "self_subjects": {"test": ["user1"]}}, True),
    ({"epoch": 2, "self_subjects": {"test": ["user1"]}}, False),
    ({"calibration": {"temperature": 1.0}, "epoch": 1, "self_subjects": {"test": ["user1"]}}, False),
    (None, False),
])
def test_fold_done_needs_a_matching_calibrated_model(tmp_path, best, done):
    (tmp_path / "history.json").write_text('{"best_epoch": 2, "self_subjects": {"test": ["user1"]}}')
    if best is not None:
        torch.save(best, tmp_path / "best.pt")
    body = SCRIPT[SCRIPT.index("fold_done() {"):]
    body = body[:body.index("\nPY\n}\n") + 6]
    env = {"PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin"}
    r = subprocess.run(["bash", "-c", f'{body}fold_done "{tmp_path}"'], env=env, capture_output=True, text=True)
    assert (r.returncode == 0) == done, r.stdout + r.stderr


def test_paired_difference_uses_each_person_once():
    rows = {"a": {"v": 0.1}, "b": {"v": 0.3}, "c": {"v": -0.1}}
    r = eval_loso.paired(rows, ["a", "b", "c"], lambda x: x["v"])
    assert r["mean"] == pytest.approx(0.1) and r["improved"] == 2 and r["n"] == 3


def test_burst_interval_is_wider_than_treating_frames_as_independent():
    rng = np.random.default_rng(0)
    y = np.zeros(120, int)
    pred = np.repeat(rng.integers(0, 2, 6), 20)          # 6 bursts, each all right or all wrong
    acc = lambda a, b: float(np.mean(a == b))            # noqa: E731
    by_burst = eval_loso.burst_ci(y, pred, np.repeat(np.arange(6), 20), acc)
    by_frame = eval_loso.burst_ci(y, pred, np.arange(120), acc)
    assert by_burst[1] - by_burst[0] > 2 * (by_frame[1] - by_frame[0])


def test_webcam_temperature_is_recovered_with_people_counting_once():
    rng = np.random.default_rng(3)
    true = eval_loso.soften(rng.dirichlet(np.ones(7) * 0.4, 9000), 1.0)      # honest probabilities
    y = np.array([rng.choice(7, p=p) for p in true])
    shown = eval_loso.soften(true, 0.5)                                      # twice too sharp
    who = np.repeat(["a", "b", "c"], [7000, 1000, 1000])
    assert eval_loso.fit_webcam_t(y, shown, who) == pytest.approx(2.0, abs=0.15)
    r = eval_loso.confidence_report(y, shown, who, 2.0)
    assert min(r["gap_raw"].values()) > 0.05
    for k in ("gap_app", "gap_fitted_on_the_others"):
        assert max(abs(v) for v in r[k].values()) < 0.04, k
    # one person's photos must not outvote the others
    shown[who == "a"] = true[who == "a"]
    assert eval_loso.fit_webcam_t(y, shown, who) > eval_loso.fit_webcam_t(y, shown, np.repeat("all", 9000))


def test_soften_matches_the_app():
    from backend.engine_fer import soften
    z = np.random.default_rng(0).normal(0, 2, (20, 7))
    p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    assert np.allclose(eval_loso.soften(p, 2.0), [soften(v, 2.0) for v in z], atol=1e-6)
