"""Label new captures twice and move the agreed ones to prelabels.csv.

    python label_captures.py label --annotator 1     # first person, in a window
    python label_captures.py label --annotator 2     # another person, on their own
    python label_captures.py import                  # agreement report + prelabels.csv

`label` never shows the instructed emotion or the other person's answer, so the
two labels stay independent. It stops at any time (ESC) and continues later.
Answers go to the annotator_1 / annotator_2 columns of captures.csv.

`import` appends the photos both people gave the same label to prelabels.csv,
with session, burst_id and timestamp, and writes label_agreement.json. Photos
with two different labels are left out and counted: they are the hard ones, so
always report that number next to an accuracy. Run it as often as you like,
photos already in prelabels.csv are skipped.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
from collections import Counter
from datetime import datetime

import cv2

from capture import CLASSES, MANIFEST, MANIFEST_COLUMNS, ROOT, SUBJECT_PATTERN

PRELABELS = ROOT / "prelabels.csv"
AGREEMENT = ROOT / "label_agreement.json"
PRELABEL_COLUMNS = [
    "filepath", "subject", "mode", "capture_label", "predicted_label", "final_label", "reviewed",
    "session", "burst_id", "timestamp", "annotator_1", "annotator_2",
]
UNUSABLE = "unusable"       # no face, eyes closed, impossible to tell
LABELS = [*CLASSES, UNUSABLE]


def read_rows(path, columns) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"ERROR: {path} not found")
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != columns:
            raise SystemExit(f"ERROR: {path} has columns {reader.fieldnames}, expected {columns}")
        return list(reader)


def write_manifest(rows: list[dict]) -> None:
    tmp = MANIFEST.with_name(MANIFEST.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, MANIFEST_COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, MANIFEST)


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
        elif ord("0") <= key <= ord("8"):
            rows[todo[pos]][col] = UNUSABLE if key == ord("0") else CLASSES[key - ord("1")]
            pos += 1
        elif key == ord(" ") and pos:
            rows[todo[pos]][col] = rows[todo[pos - 1]][col]
            pos += 1
        else:
            continue
        write_manifest(rows)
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


def import_reviewed(dry_run: bool = False) -> list[dict]:
    """Append the agreed photos to prelabels.csv; returns the added rows."""
    captures = read_rows(MANIFEST, MANIFEST_COLUMNS)
    done = [r for r in captures if r["annotator_1"] and r["annotator_2"]]
    bad = problems(done)
    if bad:
        raise SystemExit("ERROR: nothing imported\n  " + "\n  ".join(bad[:20])
                         + (f"\n  ... and {len(bad) - 20} more" if len(bad) > 20 else ""))
    known = {r["filepath"].replace("\\", "/") for r in read_rows(PRELABELS, PRELABEL_COLUMNS)}
    new = [
        {**{k: r.get(k, "") for k in PRELABEL_COLUMNS}, "final_label": r["annotator_1"], "reviewed": "True"}
        for r in done
        if r["annotator_1"] == r["annotator_2"] != UNUSABLE and r["filepath"] not in known
    ]
    report = agreement_report(done)
    print(f"{len(captures)} captures, {len(done)} labelled by both people")
    print(json.dumps(report, indent=2))
    print(f"left out: {report['all']['photos'] - report['all']['agreed']} with two different labels, "
          f"{sum(r['annotator_1'] == r['annotator_2'] == UNUSABLE for r in done)} unusable")
    if dry_run:
        print(f"dry run: {len(new)} photos would be added")
        return new
    if new:
        text = PRELABELS.read_text(encoding="utf-8")
        with PRELABELS.open("a", newline="", encoding="utf-8") as f:
            if not text.endswith("\n"):
                f.write("\n")
            csv.DictWriter(f, PRELABEL_COLUMNS, lineterminator="\n").writerows(new)
    AGREEMENT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"added {len(new)} photos to {PRELABELS.name}: {dict(Counter(r['subject'] for r in new))}")
    return new


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    lab = sub.add_parser("label", help="label photos in a window")
    lab.add_argument("--annotator", type=int, choices=(1, 2), required=True)
    lab.add_argument("--subject", default=None, help="only this person's photos")
    imp = sub.add_parser("import", help="append the agreed photos to prelabels.csv")
    imp.add_argument("--dry-run", action="store_true", help="show the report, write nothing")
    args = ap.parse_args()
    if args.command == "label":
        label_window(args.annotator, args.subject)
    else:
        import_reviewed(args.dry_run)


if __name__ == "__main__":
    main()
