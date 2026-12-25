"""Label new captures twice and move the agreed ones to prelabels.csv.

    python label_captures.py label --annotator 1     # first person, in a window
    python label_captures.py label --annotator 2     # another person, on their own
    python label_captures.py import                  # agreement report + prelabels.csv
    python label_captures.py label --annotator 1 --again [--subject user7]   # start over

`label` never shows the instructed emotion or the other person's answer, so the
two labels stay independent. It stops at any time (ESC) and continues later.
Answers go to the annotator_1 / annotator_2 columns of captures.csv. Both people
may label at the same time, also while somebody records. --again removes this
person's answers (after a backup) so that the photos are asked again.

`import` brings prelabels.csv in line with captures.csv: photos both people gave
the same label are added, with session, burst_id and timestamp; after relabelling
they are updated, or removed if the two no longer agree. Rows that do not come
from captures.csv are never touched. It also writes label_agreement.json. Photos
with two different labels are left out and counted: they are the hard ones, so
always report that number next to an accuracy.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from datetime import datetime

import cv2

from capture import (
    CLASSES,
    MANIFEST,
    MANIFEST_COLUMNS,
    ROOT,
    SUBJECT_PATTERN,
    csv_text,
    manifest_lock,
    read_rows,
    replace_file,
    update_manifest,
)

PRELABELS = ROOT / "prelabels.csv"
AGREEMENT = ROOT / "label_agreement.json"
PRELABEL_COLUMNS = [
    "filepath", "subject", "mode", "capture_label", "predicted_label", "final_label", "reviewed",
    "session", "burst_id", "timestamp", "annotator_1", "annotator_2",
]
UNUSABLE = "unusable"       # no face, eyes closed, impossible to tell
LABELS = [*CLASSES, UNUSABLE]


def save_label(row: dict, col: str) -> None:
    """Write this one answer and nothing else: the other annotator or a recording
    may have changed captures.csv since the window was opened."""
    def change(rows):
        mine = [r for r in rows if r["filepath"] == row["filepath"]]
        if not mine:
            raise SystemExit(f"ERROR: {row['filepath']} was deleted from {MANIFEST.name} meanwhile. Start again.")
        for r in mine:
            r[col] = row[col]
        return rows
    update_manifest(change)


def forget_labels(annotator: int, subject: str | None) -> None:
    col = f"annotator_{annotator}"

    def change(rows):
        mine = [r for r in rows if r[col] and subject in (None, r["subject"])]
        if mine:
            backup = MANIFEST.with_name(f"captures_before_{datetime.now():%Y%m%d_%H%M%S_%f}.csv")
            shutil.copy2(MANIFEST, backup)
            print(f"removed {len(mine)} answers of annotator {annotator}, the old ones are in {backup.name}")
        for r in mine:
            r[col] = ""
        return rows
    update_manifest(change)


# ── labelling window ───────────────────────────────────────────
def labelling_order(rows: list[dict], annotator: int) -> list[int]:
    """Rows this person still has to label: bursts shuffled, so that the order
    does not give the instructed emotion away, frames of a burst together."""
    bursts: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        if not r[f"annotator_{annotator}"]:
            bursts.setdefault(r["burst_id"], []).append(i)
    groups = list(bursts.values())
    random.Random(annotator).shuffle(groups)
    return [i for g in groups for i in g]


def face_view(row: dict, height: int = 480):
    img = cv2.imread(str(ROOT / row["filepath"]))
    if img is None:
        raise SystemExit(f"ERROR: cannot read {row['filepath']}")
    if row["face_w"]:
        x, y, w, h = (int(row[k]) for k in ("face_x", "face_y", "face_w", "face_h"))
        img = img[max(0, y - h // 2): y + h + h // 2, max(0, x - w // 2): x + w + w // 2]
    return cv2.resize(img, (max(1, round(img.shape[1] * height / img.shape[0])), height))


def label_window(annotator: int, subject: str | None) -> None:
    with manifest_lock():
        rows = read_rows(MANIFEST, MANIFEST_COLUMNS)
    col = f"annotator_{annotator}"
    todo = [i for i in labelling_order(rows, annotator) if subject in (None, rows[i]["subject"])]
    print(f"annotator {annotator}: {len(todo)} photos to label. Judge only the face you see.")
    for i, c in enumerate(CLASSES, 1):
        print(f"  {i}: {c}")
    print(f"  0: {UNUSABLE}\n  SPACE: same as the previous photo   b: back   ESC: stop")
    pos = 0
    while pos < len(todo):
        view = face_view(rows[todo[pos]])
        cv2.putText(view, f"{pos + 1}/{len(todo)}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("Label", view)
        key = cv2.waitKey(0) & 0xFF
        if key == 27:
            break
        if key == ord("b") and pos:
            pos -= 1
            rows[todo[pos]][col] = ""
            save_label(rows[todo[pos]], col)
        elif ord("0") <= key <= ord("8"):
            rows[todo[pos]][col] = UNUSABLE if key == ord("0") else CLASSES[key - ord("1")]
            save_label(rows[todo[pos]], col)
            pos += 1
        elif key == ord(" ") and pos:
            rows[todo[pos]][col] = rows[todo[pos - 1]][col]
            save_label(rows[todo[pos]], col)
            pos += 1
    cv2.destroyAllWindows()
    print(f"labelled {pos} photos, {len(todo) - pos} left")


# ── agreement and import ───────────────────────────────────────
def agreement(pairs: list[tuple[str, str]]) -> dict:
    """Share of equal labels, and Cohen's kappa (0 = no better than chance)."""
    n = len(pairs)
    if n == 0:
        return {"photos": 0, "agreed": 0, "share": None, "cohen_kappa": None}
    agreed = sum(a == b for a, b in pairs)
    first, second = (Counter(p[i] for p in pairs) for i in (0, 1))
    chance = sum(first[c] * second[c] for c in LABELS) / n ** 2
    kappa = None if chance == 1 else round((agreed / n - chance) / (1 - chance), 4)
    return {"photos": n, "agreed": agreed, "share": round(agreed / n, 4), "cohen_kappa": kappa}


def agreement_report(rows: list[dict]) -> dict:
    def pairs(rs):
        return [(r["annotator_1"], r["annotator_2"]) for r in rs]
    different = Counter(" / ".join(sorted(p)) for p in pairs(rows) if p[0] != p[1])
    return {
        "all": agreement(pairs(rows)),
        **{f"per_{k}": {v: agreement(pairs([r for r in rows if r[k] == v])) for v in sorted({r[k] for r in rows})}
           for k in ("subject", "mode")},
        "different_labels": dict(different.most_common()),
    }


def problems(rows: list[dict]) -> list[str]:
    out = []
    for r in rows:
        name = r["filepath"]
        if not r["consent"]:
            out.append(f"{name}: no consent recorded")
        if not SUBJECT_PATTERN.match(r["subject"]):
            out.append(f"{name}: subject '{r['subject']}' is not userN")
        if not r["session"] or not r["burst_id"]:
            out.append(f"{name}: session or burst_id is empty")
        for k in ("annotator_1", "annotator_2"):
            if r[k] not in LABELS:
                out.append(f"{name}: unknown label '{r[k]}' in {k}")
        try:
            datetime.fromisoformat(r["timestamp"])
        except ValueError:
            out.append(f"{name}: bad timestamp '{r['timestamp']}'")
        if not (ROOT / name).is_file():
            out.append(f"{name}: file not found")
    twice = [f for f, n in Counter(r["filepath"] for r in rows).items() if n > 1]
    return out + [f"{f}: listed more than once" for f in twice]


def import_reviewed(dry_run: bool = False) -> dict[str, list[str]]:
    """Bring prelabels.csv in line; returns the added, updated and removed files."""
    with manifest_lock():
        captures = read_rows(MANIFEST, MANIFEST_COLUMNS)
    done = [r for r in captures if r["annotator_1"] and r["annotator_2"]]
    read_rows(PRELABELS, PRELABEL_COLUMNS)              # stops if the columns are not the expected ones
    # Kept as text, so that every row that is not concerned stays byte for byte.
    header, *lines = PRELABELS.read_text(encoding="utf-8").splitlines()
    present = {line.split(",", 1)[0] for line in lines}

    bad = problems(done)
    bad += [f"{r['filepath']}: is in {PRELABELS.name}, but its new labels are not finished"
            for r in captures if r["filepath"] in present and not (r["annotator_1"] and r["annotator_2"])]
    if bad:
        raise SystemExit("ERROR: nothing imported\n  " + "\n  ".join(bad[:20])
                         + (f"\n  ... and {len(bad) - 20} more" if len(bad) > 20 else ""))

    want = {
        r["filepath"]: csv_text([{**{k: r.get(k, "") for k in PRELABEL_COLUMNS},
                                  "final_label": r["annotator_1"], "reviewed": "True"}],
                                PRELABEL_COLUMNS, header=False).rstrip("\n")
        for r in done if r["annotator_1"] == r["annotator_2"] != UNUSABLE
    }
    captured = {r["filepath"] for r in captures}
    changes: dict[str, list[str]] = {"added": [f for f in want if f not in present], "updated": [], "removed": []}
    out = []
    for line in lines:
        name = line.split(",", 1)[0]
        if name in captured and name not in want:
            changes["removed"].append(name)
            continue
        if want.get(name, line) != line:
            changes["updated"].append(name)
        out.append(want.get(name, line))
    out += [want[f] for f in changes["added"]]

    report = agreement_report(done)
    print(f"{len(captures)} captures, {len(done)} labelled by both people")
    print(json.dumps(report, indent=2))
    print(f"left out: {report['all']['photos'] - report['all']['agreed']} with two different labels, "
          f"{sum(r['annotator_1'] == r['annotator_2'] == UNUSABLE for r in done)} unusable")
    print(f"{'dry run, would be' if dry_run else PRELABELS.name + ':'} "
          + ", ".join(f"{len(v)} {k}" for k, v in changes.items()))
    if not dry_run:
        if any(changes.values()):
            replace_file(PRELABELS, "\n".join([header, *out]) + "\n")
        replace_file(AGREEMENT, json.dumps(report, indent=2) + "\n")
    return changes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    lab = sub.add_parser("label", help="label photos in a window")
    lab.add_argument("--annotator", type=int, choices=(1, 2), required=True)
    lab.add_argument("--subject", default=None, help="only this person's photos")
    lab.add_argument("--again", action="store_true",
                     help="remove this annotator's answers first (a backup is kept)")
    imp = sub.add_parser("import", help="bring prelabels.csv in line with the labels")
    imp.add_argument("--dry-run", action="store_true", help="show the report, write nothing")
    args = ap.parse_args()
    if args.command == "label":
        if args.again:
            forget_labels(args.annotator, args.subject)
        label_window(args.annotator, args.subject)
    else:
        import_reviewed(args.dry_run)


if __name__ == "__main__":
    main()
