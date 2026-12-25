"""A synthetic user7 goes from the capture manifest to labels, splits, LOSO folds
and the model registry. The pictures are noise; no photo of anybody is used."""
import csv
import json
import shutil
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "training" / "training"), str(ROOT / "training")]

import capture  # noqa: E402
import compare_public_models as cpm  # noqa: E402
import eval_loso  # noqa: E402
import label_captures as lc  # noqa: E402
import loso_folds  # noqa: E402
import merge_ferplus  # noqa: E402
import train  # noqa: E402
from backend import config  # noqa: E402
from finetune import BURST_GAP_SECONDS, _stratified_split, burst_ids, generic_saw_target  # noqa: E402

CONSENT = "v1 2026-12-25T10:00:00"
OLD_PEOPLE = [f"user{i}" for i in range(1, 7)]
EMOTIONS = capture.CLASSES[:7]
BOX = (200, 100, 180, 220)


class Clock:
    """Replaces datetime in capture.py; time passes when the tool sleeps."""
    t = datetime(2026, 12, 25, 10)

    @classmethod
    def now(cls):
        return cls.t

    @classmethod
    def sleep(cls, seconds):
        cls.t += timedelta(seconds=seconds)


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    """training/ in a temporary folder, with today's prelabels.csv."""
    shutil.copy(ROOT / "training" / "prelabels.csv", tmp_path / "prelabels.csv")
    for mod in (capture, lc, merge_ferplus):
        monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(capture, "RAW_DIR", tmp_path / "raw")
    for mod in (capture, lc):
        monkeypatch.setattr(mod, "MANIFEST", tmp_path / "captures.csv")
    monkeypatch.setattr(lc, "PRELABELS", tmp_path / "prelabels.csv")
    monkeypatch.setattr(lc, "AGREEMENT", tmp_path / "label_agreement.json")
    monkeypatch.setattr(merge_ferplus, "PRELABELS", tmp_path / "prelabels.csv")
    monkeypatch.setattr(capture, "detect_largest_face", lambda frame: BOX)
    monkeypatch.setattr(capture.time, "sleep", Clock.sleep)
    monkeypatch.setattr(capture, "datetime", Clock)
    return tmp_path


class Camera:
    def __init__(self):
        self.rng = np.random.default_rng(0)

    def read(self):
        return True, self.rng.integers(0, 255, (720, 1280, 3), np.uint8)


def record(bursts_per_emotion=2, subject="user7", session="s1") -> capture.Recorder:
    capture.ensure_manifest()
    rec = capture.Recorder(subject, session, "posed", CONSENT)
    for label in EMOTIONS:
        for _ in range(bursts_per_emotion):
            capture._capture_burst(Camera(), rec, label, 3, blur_threshold=0)
            Clock.sleep(5)              # the person relaxes, see the protocol
    return rec


def manifest() -> list[dict]:
    with open(capture.MANIFEST, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(rows) -> None:
    with open(capture.MANIFEST, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, capture.MANIFEST_COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def annotate(first, second) -> None:
    rows = manifest()
    for i, r in enumerate(rows):
        r["annotator_1"], r["annotator_2"] = first(i, r), second(i, r)
    write(rows)


def told(_, r):
    return r["capture_label"]


# ── capture ────────────────────────────────────────────────────
def test_full_frame_box_burst_and_consent_are_recorded(workdir, monkeypatch):
    rec = record(1)
    rows = manifest()
    assert len(rows) == 21 and {r["consent"] for r in rows} == {CONSENT}
    assert capture.cv2.imread(str(workdir / rows[0]["filepath"])).shape == (720, 1280, 3)
    assert tuple(int(rows[0][k]) for k in ("face_x", "face_y", "face_w", "face_h")) == BOX
    assert [len({r["burst_id"] for r in rows[i:i + 3]}) for i in range(0, 21, 3)] == [1] * 7
    assert len({r["burst_id"] for r in rows}) == 7
    assert {r["annotator_1"] + r["annotator_2"] for r in rows} == {""}
    monkeypatch.setattr(capture, "detect_largest_face", lambda frame: None)
    kept = rec.save(Camera().read()[1], "fear")
    assert (workdir / kept["filepath"]).is_file() and kept["face_x"] == ""


def test_real_detector_runs_on_an_empty_frame():
    assert capture.detect_largest_face(np.zeros((480, 640, 3), np.uint8)) is None


def test_existing_session_and_old_manifest_are_refused(workdir):
    rec = record(1)
    before = (rec.out_dir / "frame_0001.jpg").read_bytes()
    with pytest.raises(SystemExit, match="already exists"):
        capture.Recorder("user7", "s1", "posed", CONSENT)
    with pytest.raises(SystemExit, match="may only contain"):
        capture.new_session_dir("user7", "../s2")
    assert (rec.out_dir / "frame_0001.jpg").read_bytes() == before
    capture.MANIFEST.write_text("filepath,subject,session,mode,capture_label,timestamp\n")
    with pytest.raises(SystemExit, match="other columns"):
        capture.ensure_manifest()


def test_undo_removes_one_burst_and_never_reuses_numbers(workdir):
    rec = record(1)
    gone = rec.undo()
    assert len(gone) == 3 and len(rec.rows) == 18
    assert not any((workdir / r["filepath"]).exists() for r in gone)
    rec.new_burst()
    new = rec.save(Camera().read()[1], "fear")
    assert new["filepath"].endswith("frame_0022.jpg") and new["burst_id"] != gone[0]["burst_id"]


@pytest.mark.parametrize("answer, ok", [("I AGREE", True), (" i agree ", True), ("yes", False), ("", False)])
def test_no_recording_without_consent(answer, ok):
    if ok:
        assert capture.ask_consent(lambda _: answer).startswith(capture.CONSENT_VERSION + " ")
    else:
        with pytest.raises(SystemExit, match="No consent"):
            capture.ask_consent(lambda _: answer)


class Webcam:
    """Stands in for cv2.VideoCapture; delivers `good` frames, then nothing."""
    good = 10 ** 6

    def __init__(self, _index):
        self.camera, self.n = Camera(), 0

    def isOpened(self):
        return True

    def get(self, _prop):
        return 480

    def release(self):
        pass

    def read(self):
        self.n += 1
        return self.camera.read() if self.n <= self.good else (False, None)


@pytest.fixture
def screen(workdir, monkeypatch):
    """Runs the recording loops without camera and screen; `keys` maps the
    number of the shown picture to a key."""
    keys, shown = {}, []

    def wait(_):
        shown.append(1)
        k = keys.get(len(shown), 255)
        return k() if callable(k) else k
    for name, fn in (("VideoCapture", Webcam), ("imshow", lambda *a: None), ("destroyAllWindows", lambda: None),
                     ("waitKey", wait)):
        monkeypatch.setattr(capture.cv2, name, fn)
    capture.ensure_manifest()
    return keys


def test_every_burst_is_in_the_manifest_before_the_next_key(screen, workdir):
    """A closed terminal must not leave photos without consent and burst entry."""
    seen = []
    screen.update({1: ord("1"), 2: lambda: seen.append((len(manifest()), len(list(workdir.rglob("*.jpg"))))) or 27})
    capture.posed_mode("user7", "s1", CONSENT, 3, 15, 0, 0, False)
    assert seen == [(3, 3)] and len(manifest()) == 3


def test_undo_also_removes_the_rows(screen, workdir):
    screen.update({1: ord("1"), 2: ord("5"), 3: ord("u"), 4: 27})
    capture.posed_mode("user7", "s1", CONSENT, 3, 15, 0, 0, False)
    assert [r["capture_label"] for r in manifest()] == ["neutral"] * 3 and len(list(workdir.rglob("*.jpg"))) == 3


def test_photo_is_dropped_if_it_cannot_be_registered(workdir, monkeypatch):
    rec = record(1)

    def locked(_rows):
        raise SystemExit("locked")
    monkeypatch.setattr(capture, "append_manifest", locked)
    with pytest.raises(SystemExit):
        rec.save(Camera().read()[1], "fear")
    assert len(list(workdir.rglob("*.jpg"))) == 21 == len(manifest())


@pytest.mark.parametrize("mode", ["posed", "candid"])
def test_lost_camera_ends_the_recording(screen, monkeypatch, mode):
    clock = iter(range(10 ** 6))
    monkeypatch.setattr(capture.time, "monotonic", lambda: float(next(clock)))
    monkeypatch.setattr(Webcam, "good", 5)
    reads = []
    real = Webcam.read
    monkeypatch.setattr(Webcam, "read", lambda self: (reads.append(1), real(self))[1] if len(reads) < 1000 else pytest.fail("endless loop"))
    screen[1] = ord("1")
    with pytest.raises(SystemExit, match="no picture"):
        if mode == "posed":
            capture.posed_mode("user7", "s1", CONSENT, 3, 15, 0, 0, False)
        else:
            capture.candid_mode("user7", "s1", CONSENT, 0.0, 600, 0, False)
    assert len(manifest()) >= 3


def test_candid_bursts_are_clips_and_the_first_space_starts_clip_one(screen, monkeypatch):
    now = [0.0]

    def tick():
        now[0] += 0.1
        return now[0]
    monkeypatch.setattr(capture.time, "time", tick)
    times = []
    real = capture.Recorder.save
    monkeypatch.setattr(capture.Recorder, "save", lambda self, *a: times.append(now[0]) or real(self, *a))
    screen.update({30: ord(" "), 200: ord(" ")})
    capture.candid_mode("user7", "s1", CONSENT, 1.0, 40, 0, False)
    clips = [r["burst_id"].split("/")[-1].split("-")[0] for r in manifest()]
    assert sorted(set(clips)) == ["c00", "c01", "c02"] and len({r["burst_id"] for r in manifest()}) == 3
    # finetune.burst_ids needs a pause to tell two clips apart
    pauses = [b - a for a, b, x, y in zip(times, times[1:], clips, clips[1:]) if x != y]
    assert len(pauses) == 2 and min(pauses) > BURST_GAP_SECONDS


# ── labels ─────────────────────────────────────────────────────
def test_labelling_hides_order_and_keeps_bursts_together(workdir):
    record()
    rows = manifest()
    order = lc.labelling_order(rows, 1)
    assert sorted(order) == list(range(len(rows))) and order != sorted(order)
    assert order != lc.labelling_order(rows, 2)
    ids = [rows[i]["burst_id"] for i in order]
    assert sum(a != b for a, b in zip(ids, ids[1:])) == len(set(ids)) - 1
    rows[order[0]]["annotator_1"] = "fear"
    assert len(lc.labelling_order(rows, 1)) == len(rows) - 1
    assert lc.face_view(rows[0]).shape[0] == 480


def test_only_agreed_photos_are_imported_once(workdir):
    record()
    old = lc.PRELABELS.read_bytes()
    # photo 0: different labels, 1: unusable for both, 2: not labelled twice
    annotate(lambda i, r: lc.UNUSABLE if i == 1 else told(i, r),
             lambda i, r: {0: "sadness", 1: lc.UNUSABLE, 2: ""}.get(i, told(i, r)))
    lc.import_reviewed(dry_run=True)
    assert lc.PRELABELS.read_bytes() == old
    lc.import_reviewed()
    assert lc.PRELABELS.read_bytes().startswith(old)          # old rows untouched
    df = pd.read_csv(lc.PRELABELS)
    mine = df[df["subject"] == "user7"]
    assert len(mine) == 39 and mine["reviewed"].all() and set(mine["session"]) == {"s1"}
    assert mine[["burst_id", "timestamp"]].notna().all().all()
    report = json.loads(lc.AGREEMENT.read_text())
    assert report["all"]["photos"] == 41 and report["all"]["agreed"] == 40
    assert report["different_labels"] == {"neutral / sadness": 1}
    once = lc.PRELABELS.read_bytes()
    lc.import_reviewed()
    assert lc.PRELABELS.read_bytes() == once


@pytest.mark.parametrize("field, value, error", [
    ("consent", "", "no consent"), ("burst_id", "", "burst_id"), ("timestamp", "noon", "bad timestamp"),
    ("annotator_2", "hapiness", "unknown label"), ("subject", "anna", "not userN"),
    ("filepath", "raw/user7/s1/gone.jpg", "not found"),
])
def test_incomplete_rows_stop_the_import(workdir, field, value, error):
    record(1)
    annotate(told, told)
    rows = manifest()
    rows[4][field] = value
    write(rows)
    old = lc.PRELABELS.read_bytes()
    with pytest.raises(SystemExit, match=error):
        lc.import_reviewed()
    assert lc.PRELABELS.read_bytes() == old


def test_kappa():
    a = lc.agreement([("fear", "fear")] * 4 + [("fear", "anger")] + [("anger", "anger")] * 5)
    assert a["share"] == 0.9 and a["cohen_kappa"] == pytest.approx(0.8)     # chance = .5*.4 + .5*.6
    assert lc.agreement([("fear", "fear")])["cohen_kappa"] is None


def labelling_keys(monkeypatch, keys, before_key=None) -> None:
    """Runs the labelling window without a screen."""
    it, count = iter(keys), iter(range(10 ** 6))

    def wait(_):
        if before_key:
            before_key(next(count))
        return ord(next(it, "\x1b"))
    for name, fn in (("imshow", lambda *a: None), ("destroyAllWindows", lambda: None), ("waitKey", wait)):
        monkeypatch.setattr(lc.cv2, name, fn)


def test_labelling_keeps_what_others_write_meanwhile(workdir, monkeypatch):
    record(1)

    def other_people(key):
        if key == 1:                                  # after the first answer
            rows = manifest()
            for r in rows[:10]:
                r["annotator_2"] = "fear"
            write(rows)
            record(1, session="s2")
    labelling_keys(monkeypatch, "120", other_people)
    lc.label_window(1, None)
    rows = manifest()
    assert len(rows) == 42 and {r["consent"] for r in rows} == {CONSENT}
    assert sum(r["annotator_2"] == "fear" for r in rows) == 10
    assert sorted(filter(None, (r["annotator_1"] for r in rows))) == sorted(["neutral", "happiness", lc.UNUSABLE])


def test_programs_wait_for_each_other(workdir):
    """Two processes change captures.csv as fast as they can; nothing gets lost."""
    record(1)
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); from pathlib import Path\n"
        "import capture, label_captures as lc\n"
        "capture.MANIFEST = lc.MANIFEST = Path(sys.argv[2]); col = sys.argv[3]\n"
        "for r in lc.read_rows(capture.MANIFEST, capture.MANIFEST_COLUMNS):\n"
        "    r[col] = 'fear'; lc.save_label(r, col)\n")
    jobs = [subprocess.Popen([sys.executable, "-c", code, str(ROOT / "training"), str(capture.MANIFEST), f"annotator_{i}"])
            for i in (1, 2)]
    assert [j.wait(60) for j in jobs] == [0, 0]
    rows = manifest()
    assert len(rows) == 21 and all(r["annotator_1"] == r["annotator_2"] == "fear" for r in rows)


def test_relabelling_reaches_prelabels(workdir):
    record()
    old = lc.PRELABELS.read_bytes()
    annotate(told, told)
    lc.import_reviewed()
    files = [r["filepath"] for r in manifest()]
    # photo 0: both now say sadness, 1: they differ, 2: unusable
    annotate(lambda i, r: {0: "sadness", 1: "sadness", 2: lc.UNUSABLE}.get(i, told(i, r)),
             lambda i, r: {0: "sadness", 2: lc.UNUSABLE}.get(i, told(i, r)))
    lc.import_reviewed()
    df = pd.read_csv(lc.PRELABELS).set_index("filepath")
    assert df.loc[files[0], "final_label"] == "sadness" == df.loc[files[0], "annotator_1"]
    assert files[1] not in df.index and files[2] not in df.index
    assert (df["subject"] == "user7").sum() == 40 and lc.PRELABELS.read_bytes().startswith(old)
    assert json.loads(lc.AGREEMENT.read_text())["all"]["agreed"] == 41


def test_unfinished_relabelling_stops_the_import(workdir):
    record(1)
    annotate(told, told)
    lc.import_reviewed()
    before = lc.PRELABELS.read_bytes()
    annotate(lambda i, r: "" if i == 5 else told(i, r), told)
    with pytest.raises(SystemExit, match="not finished"):
        lc.import_reviewed()
    assert lc.PRELABELS.read_bytes() == before


def test_label_again_asks_anew_and_keeps_a_backup(workdir, monkeypatch):
    record(1)
    record(1, subject="user8")
    annotate(told, told)
    before = capture.MANIFEST.read_bytes()
    labelling_keys(monkeypatch, "7")
    monkeypatch.setattr(sys, "argv", ["x", "label", "--annotator", "1", "--subject", "user7", "--again"])
    lc.main()
    rows = manifest()
    assert [sum(bool(r["annotator_1"]) for r in rows if r["subject"] == s) for s in ("user7", "user8")] == [1, 21]
    assert all(r["annotator_2"] for r in rows)
    assert [p.read_bytes() for p in workdir.glob("captures_before_*.csv")] == [before]


def test_failed_write_leaves_the_old_file_and_no_rest(workdir, monkeypatch):
    record(1)
    before = capture.MANIFEST.read_bytes()

    def locked(*_):
        raise PermissionError("open in Excel")
    monkeypatch.setattr(capture.os, "replace", locked)
    labelling_keys(monkeypatch, "1")
    with pytest.raises((SystemExit, PermissionError)):
        lc.label_window(1, None)
    assert capture.MANIFEST.read_bytes() == before and not list(workdir.glob("*.tmp"))


# ── bursts ─────────────────────────────────────────────────────
def frames(*rows, folder="raw/user9/s1"):
    """(frame number, instructed, reviewed, seconds, burst_id)"""
    return pd.DataFrame([{
        "filepath": f"{folder}/{n:04d}.jpg", "capture_label": told_, "final_label": final, "burst_id": b,
        "timestamp": None if t is None else f"2026-06-14T10:00:{t:02d}"} for n, told_, final, t, b in rows])


def groups(df):
    return burst_ids(df).tolist()


def test_recorded_burst_stays_together_and_quick_presses_are_joined():
    df = frames((1, "fear", "fear", 0, "x"), (2, "fear", "neutral", 30, "x"),    # one press, long pause
                (3, "fear", "fear", 31, "y"),                                    # pressed again at once
                (4, "fear", "fear", 40, "z"), (5, "anger", "anger", 41, "u"))
    assert groups(df) == [1, 1, 1, 2, 3]
    df["timestamp"] = None
    assert groups(df) == [1, 1, 2, 3, 4]


def test_quick_presses_do_not_leak_into_the_evaluation():
    """Five presses per emotion half a second apart, then a pause and five more."""
    rows, t, n, press = [], pd.Timestamp("2026-12-25T10:00:00"), 0, 0
    for emotion in EMOTIONS * 2:
        for _ in range(5):
            press += 1
            for _ in range(3):
                n += 1
                rows.append({"filepath": f"raw/user7/s1/frame_{n:04d}.jpg", "capture_label": emotion, "final_label": emotion,
                             "burst_id": f"user7/s1/b{press:03d}", "timestamp": t.isoformat(timespec="milliseconds")})
                t += pd.Timedelta("250ms")
            t += pd.Timedelta("250ms")
        t += pd.Timedelta("5s")
    tr, ev = _stratified_split(pd.DataFrame(rows), 0.2, 42)
    assert set(ev["final_label"]) == set(EMOTIONS)
    for emotion in EMOTIONS:
        a, b = (pd.to_datetime(d.loc[d["final_label"] == emotion, "timestamp"], format="ISO8601").to_numpy() for d in (ev, tr))
        assert np.abs(a[:, None] - b[None]).min() > np.timedelta64(2, "s")


def test_old_photos_are_grouped_by_instruction_and_pause():
    df = frames((1, "fear", "fear", 0, None), (2, "fear", "neutral", 1, None),   # reviewer changed one frame
                (5, "fear", "fear", 2, None),                                    # numbers missing in between
                (6, "fear", "fear", 6, None), (7, "anger", "fear", 7, None))
    assert groups(df) == [1, 1, 1, 2, 3]


def test_without_timestamps_frame_numbers_decide():
    df = frames((1, "fear", "fear", None, None), (2, "fear", "fear", None, None), (4, "fear", "fear", None, None))
    assert groups(df) == [1, 1, 2]
    assert groups(df.drop(columns=["timestamp", "burst_id", "capture_label"])) == [1, 1, 2]


@pytest.mark.parametrize("person", OLD_PEOPLE)
def test_no_burst_is_on_both_sides_of_the_personalization_split(person):
    df = cpm.reviewed_photos()
    mine = df[df["subject"] == person].reset_index(drop=True)
    b = burst_ids(mine)
    tr, ev = _stratified_split(mine, 0.2, 42)
    assert len(tr) + len(ev) == len(mine) and 0 < len(ev) < len(tr)
    side = mine["filepath"].isin(ev["filepath"])
    assert (side.groupby(b).nunique() == 1).all()
    t_tr, t_ev = (pd.to_datetime(d["timestamp"]).to_numpy() for d in (tr, ev))
    assert np.abs(t_ev[:, None] - t_tr[None]).min() > np.timedelta64(0, "s")


# ── splits, folds, registry ────────────────────────────────────
@pytest.fixture
def with_user7(workdir):
    record()
    annotate(told, told)
    lc.import_reviewed()
    return workdir


def test_user7_reaches_splits_and_folds(with_user7, capsys):
    csv_path = with_user7 / "prelabels.csv"
    rows = loso_folds.used_rows(csv_path)
    everybody = loso_folds.people(rows)
    assert everybody == OLD_PEOPLE + ["user7"]
    locked = merge_ferplus.load_ours()
    assert set(locked.loc[locked["subject"] == "user7", "split"]) == {"train"}
    assert "user7" in capsys.readouterr().out                      # the default is announced
    val = loso_folds.val_subject("user7", everybody)
    assert val == "user2" and loso_folds.val_subject("user5", everybody) == "user7"
    for df, path in ((merge_ferplus.load_ours(val_subject=val, test_subject="user7"), "path"),
                     (train.split_self_only(csv_path, val_subject=val, test_subject="user7"), "filepath")):
        who = {s: set(df.loc[df["split"] == s, "subject"]) for s in ("train", "val", "test")}
        assert who == {"train": set(everybody) - {"user7", val}, "val": {val}, "test": {"user7"}}
        test = df[df["split"] == "test"]
        assert len(test) == 42 and all((with_user7 / p).is_file() for p in test[path])
    mine = pd.read_csv(csv_path).query("subject == 'user7'").reset_index(drop=True)
    tr, ev = _stratified_split(mine, 0.2, 42)
    assert not set(tr["burst_id"]) & set(ev["burst_id"]) and set(ev["final_label"]) == set(EMOTIONS)


def test_new_photos_do_not_touch_the_stored_comparison(with_user7, monkeypatch):
    """The first new photo used to break compare_public_models.py."""
    real, new = pd.read_csv, with_user7 / "prelabels.csv"
    monkeypatch.setattr(cpm.pd, "read_csv", lambda p, *a, **k: real(new if Path(p).name == "prelabels.csv" else p, *a, **k))
    assert len(cpm.reviewed_photos()) == 1112 + 42
    df = cpm.load_photos()
    assert len(df) == 1112 and set(df["subject"]) == set(OLD_PEOPLE)
    cpm.load_predictions(df)


def test_new_comparison_takes_the_new_person_with_the_recorded_split(with_user7, monkeypatch):
    real, new = pd.read_csv, with_user7 / "prelabels.csv"
    monkeypatch.setattr(cpm.pd, "read_csv", lambda p, *a, **k: real(new if Path(p).name == "prelabels.csv" else p, *a, **k))
    files = [r["filepath"] for r in loso_folds.used_rows(new) if r["subject"] == "user7"][:3]
    monkeypatch.setattr(cpm.torch, "load", lambda p, **k: {"ft_eval_files": files} if "user7" in p.name else {})
    df, old = cpm.new_snapshot(), cpm.load_photos()
    assert df.loc[(df["subject"] == "user7") & df["held_out"], "filepath"].tolist() == files
    assert set(df.loc[df["held_out"], "filepath"]) - set(files) == set(old.loc[old["held_out"], "filepath"])
    monkeypatch.setattr(cpm.torch, "load", lambda p, **k: {})
    with pytest.raises(SystemExit, match="user7"):
        cpm.new_snapshot()


def test_people_are_sorted_by_number_and_everybody_validates_once():
    rows = [{"subject": f"user{i}"} for i in (10, 2, 1, 9, 15, 3)]
    who = loso_folds.people(rows)
    assert who == ["user1", "user2", "user3", "user9", "user10", "user15"]
    assert sorted(loso_folds.val_subject(s, who) for s in who) == sorted(who)
    assert all(loso_folds.val_subject(s, who) != s for s in who)
    with pytest.raises(ValueError, match="at least 3"):
        loso_folds.val_subject("user1", ["user1", "user2"])
    with pytest.raises(ValueError, match="no reviewed photos"):
        loso_folds.val_subject("user8", who)


def test_plan_is_locked_before_training(with_user7, tmp_path):
    six = loso_folds.make_plan(loso_folds.used_rows())
    seven = loso_folds.make_plan(loso_folds.used_rows(with_user7 / "prelabels.csv"))
    d = tmp_path / "loso"
    loso_folds.lock_plan(d, six)
    loso_folds.lock_plan(d, six)                                    # an interrupted run goes on
    with pytest.raises(SystemExit, match="new RUN_TAG"):
        loso_folds.lock_plan(d, seven)
    assert json.loads((d / "plan.json").read_text()) == six


def test_plan_accepts_the_finished_six_person_run_only(tmp_path):
    """Folds from before plan.json: the real split of loso_v4 must match the rule."""
    six = loso_folds.make_plan(loso_folds.used_rows())
    for s in OLD_PEOPLE:
        (tmp_path / f"fold_{s}").mkdir()
        shutil.copy(ROOT / "final_outputs" / "loso_v4" / f"fold_{s}_history.json", tmp_path / f"fold_{s}" / "history.json")
    loso_folds.lock_plan(tmp_path, six)
    (tmp_path / "plan.json").unlink()
    relabelled = [dict(r) for r in loso_folds.used_rows()]
    relabelled[0]["final_label"] = "fear"                          # same people, another label
    with pytest.raises(SystemExit, match="other photos or labels"):
        loso_folds.lock_plan(tmp_path, loso_folds.make_plan(relabelled))
    six["folds"]["user5"]["val"] = "user7"
    with pytest.raises(SystemExit, match="fold_user5"):
        loso_folds.lock_plan(tmp_path, six)
    (tmp_path / "fold_user1" / "history.json").unlink()
    with pytest.raises(SystemExit, match="without a plan"):
        loso_folds.lock_plan(tmp_path, six)


def test_published_photos_are_the_ones_of_the_stored_predictions():
    with np.load(cpm.OUT / "predictions.npz") as z:
        assert str(z["photos"]) == loso_folds.PUBLISHED_PHOTOS


@pytest.mark.parametrize("ckpt, saw", [
    ({"self_subjects": {"train": ["user2", "user7"], "val": ["user1"], "test": ["user5"]}}, True),
    ({"self_subjects": {"train": ["user2"], "val": ["user7"], "test": ["user5"]}}, True),
    ({"self_subjects": {"train": ["user2"], "val": ["user1"], "test": ["user7"]}, "teachers": []}, False),
    ({"self_subjects": {"train": ["user2"], "val": ["user1"], "test": ["user7"]}, "teachers": ["v4.pt"]}, None),
    ({}, None),
])
def test_report_tells_if_the_generic_model_knew_the_person(ckpt, saw):
    assert generic_saw_target(ckpt, "user7") is saw


def test_finetune_writes_it_into_report_and_checkpoint(tmp_path, monkeypatch):
    """A whole run of finetune.py on noise, with a tiny model."""
    import finetune
    rows = pd.DataFrame([{
        "filepath": f"raw/user7/s1/frame_{i:04d}.jpg", "subject": "user7", "capture_label": EMOTIONS[i % 7],
        "final_label": EMOTIONS[i % 7], "reviewed": True, "burst_id": f"b{i}",
        "timestamp": f"2026-12-25T10:{i:02d}:00.000"} for i in range(14)])
    (tmp_path / "raw/user7/s1").mkdir(parents=True)
    for f in rows["filepath"]:
        capture.cv2.imwrite(str(tmp_path / f), np.random.default_rng(0).integers(0, 255, (32, 32, 3), np.uint8))
    rows.to_csv(tmp_path / "prelabels.csv", index=False)

    def tiny(**_):
        return torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(3, 7))
    monkeypatch.setattr(finetune, "build_model", tiny)
    monkeypatch.setattr(finetune, "freeze_backbone_keep_top", lambda *a, **k: (28, 28))
    monkeypatch.setattr(finetune, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr("dataset.PROJECT_ROOT", tmp_path)
    torch.save({"model_state": tiny().state_dict(), "img_size": 32, "backbone": "resnet18",
                "self_subjects": {"train": ["user7"], "val": ["user1"], "test": ["user5"]}}, tmp_path / "best.pt")
    monkeypatch.setattr(sys, "argv", ["finetune.py", "--ckpt", str(tmp_path / "best.pt"), "--out", str(tmp_path), "--target",
                                      "user7", "--epochs", "1", "--num-workers", "0", "--device", "cpu"])
    finetune.main()
    assert json.loads((tmp_path / "personalized_report.json").read_text())["generic_saw_target"] is True
    ck = torch.load(tmp_path / "personalized.pt", weights_only=True)
    assert ck["generic_saw_target"] is True and len(ck["ft_eval_files"]) == 7


def test_colab_script_asks_for_everybody(with_user7):
    """The people and folds in colab_run.sh come from the bundled prelabels.csv."""
    shutil.copy(ROOT / "training" / "loso_folds.py", with_user7)
    script = (ROOT / "training" / "colab_run.sh").read_text()
    part = script[script.index("PEOPLE=$("):script.index('FACE_DIR="raw_face_align"')]
    env = {"PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin", "RUN_LOSO": "1", "RESULTS": str(with_user7 / "r")}
    r = subprocess.run(["bash", "-euc", part + 'echo "$PEOPLE|$LOSO_SUBJECTS"; python loso_folds.py val user7'],
                       cwd=with_user7, env=env, capture_output=True, text=True)
    names = " ".join(OLD_PEOPLE + ["user7"])
    assert r.stdout.split("\n")[:2] == [f"{names}|{names}", "user2"], r.stderr
    assert (with_user7 / "r" / "loso" / "plan.json").is_file()
    assert 'for u in $PEOPLE; do' in script and "user1 user2 user3 user4 user5" not in script.replace("# LOSO", "")


@pytest.mark.parametrize("backbone, init", [
    (None, "enet_b0_8_best_vgaf"), ("convnext_tiny", ""), ("timm:tf_efficientnet_b2.ns_jft_in1k", "")])
def test_start_weights_fit_the_backbone(backbone, init):
    script = (ROOT / "training" / "colab_run.sh").read_text()
    part = script[script.index("BACKBONE=${"):script.index("IMG_SIZE=${")]
    env = {"PATH": "/usr/bin:/bin", **({"BACKBONE": backbone} if backbone else {})}
    r = subprocess.run(["bash", "-euc", part + 'echo "$INIT_EMOTIEFF"'], env=env, capture_output=True, text=True)
    assert r.stdout.strip() == init, r.stderr


def test_registry_offers_every_personalized_model(tmp_path):
    for f in ("v2/personalized_user1.pt", "v2/personalized_user2.pt", "v7_kd/personalized_user2.pt",
              "v7_kd/personalized_user10.pt", "v7_kd/personalized_user7.pt", "v7_kd/personalized_user7_report.json"):
        (tmp_path / f).parent.mkdir(exist_ok=True)
        (tmp_path / f).touch()
    reg = config._personalized_entries(str(tmp_path), True)
    assert list(reg) == ["user1", "user2", "user7", "user10"]
    assert reg["user1"]["architecture"] == "resnet18" and "v7_kd" in reg["user2"]["path"]
    assert reg["user7"] == config._v7_entry("v7_kd/personalized_user7.pt", "Personalized · user7")
    assert list(config._personalized_entries(str(tmp_path), False)) == ["user1", "user2"]
    assert config._personalized_entries(str(tmp_path / "nothing"), True) == {}


# ── evaluation of full frames ──────────────────────────────────
def test_full_frames_are_scaled_like_in_the_app(tmp_path):
    img = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), np.uint8)
    for name in ("frame_0001.jpg", "0001.jpg"):
        capture.cv2.imwrite(str(tmp_path / name), img)
    assert eval_loso.webcam_frame(tmp_path / "frame_0001.jpg").shape == (480, 853, 3)
    old = eval_loso.webcam_frame(tmp_path / "0001.jpg")              # old photos: a crop in an empty frame
    assert old.shape == (480, 640, 3) and (old[:80] == 200).all()
    small, big = ({"bbox": (0, 0, s, s), "score": 1 - s / 100} for s in (10, 50))
    assert eval_loso.largest_face([small, big]) is big and eval_loso.largest_face([]) is None


def test_mtcnn_takes_the_largest_face_of_a_full_frame():
    boxes, probs = np.array([[10, 10, 50, 50], [100, 100, 300, 340]], float), np.array([0.999, 0.98])
    assert eval_loso.mtcnn_face(boxes, probs, "raw/user7/s1/frame_0001.jpg") == [100, 100, 300, 340]
    assert eval_loso.mtcnn_face(boxes, probs, "raw/user1/s1/0001.jpg") == [10, 10, 50, 50]      # published numbers


def test_new_people_are_unseen_by_an_old_reference():
    locked = json.loads((ROOT / "training" / "self_subject_split.json").read_text())
    who = ["user1", "user2", "user5", "user7"]
    assert list(eval_loso.reference_roles({}, who, locked).values()) == ["val", "train", "test", "unseen"]
    own = {"self_subjects": {"train": ["user7"], "val": ["user2"], "test": ["user1"]}}
    assert list(eval_loso.reference_roles(own, who, locked).values()) == ["test", "val", "unseen", "train"]


def test_captures_never_reach_git():
    private = ["captures.csv", "captures.csv.tmp", "captures.lock", "captures_before_20261225_100000.csv",
               "prelabels.csv.tmp", "raw/user7/s1/frame_0001.jpg"]
    r = subprocess.run(["git", "check-ignore", *(f"training/{f}" for f in private)],
                       cwd=ROOT, capture_output=True, text=True)
    if r.returncode == 128:
        pytest.skip("not a git checkout")
    assert len(r.stdout.split()) == len(private)


def test_prelabels_header_matches_the_import_script():
    with open(ROOT / "training" / "prelabels.csv", newline="", encoding="utf-8") as f:
        assert next(csv.reader(f)) == lc.PRELABEL_COLUMNS
