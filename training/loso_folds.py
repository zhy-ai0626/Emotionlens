"""Who is tested and who validates in each leave-one-subject-out fold.

    python loso_folds.py people                 # everybody with reviewed photos
    python loso_folds.py val user7              # validation person of user7's fold
    python loso_folds.py plan RESULTS/loso      # write or check the locked plan

The rule, fixed on 2026-12-25 before anybody after user6 was recorded: people
are sorted by number, and the validation person (model selection and
temperature) is two places after the tested one, counting on from the first
after the last. Everybody validates once. It looks at names only, never at
photos or scores. For user1 to user6 it gives the folds of final_outputs/loso_v4.

`plan` stores the folds and a hash of the photo list next to the results before
training starts, and stops a later run whose people or labels differ: finished
folds would otherwise be mixed with folds trained on other data.

Standard library only; the Colab bundle calls it from colab_run.sh.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from pathlib import Path

PRELABELS = Path(__file__).resolve().parent / "prelabels.csv"
CLASSES_7 = {"neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear"}
VAL_OFFSET = 2
# photos_sha256 of the 1112 photos behind final_outputs/loso_v4, which ran before plan.json existed.
PUBLISHED_PHOTOS = "5b9517ba61be032517042ba7626f13ee6e8edfad77eb2df784b369c5df44e7ab"


def used_rows(prelabels: Path = PRELABELS) -> list[dict]:
    """The rows merge_ferplus.py trains on."""
    with open(prelabels, newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f)
                if r["reviewed"].strip().lower() == "true" and r["final_label"] in CLASSES_7]


def people(rows: list[dict]) -> list[str]:
    """Sorted by number: user9 comes before user10."""
    return sorted({r["subject"] for r in rows},
                  key=lambda s: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", s)])


def val_subject(test: str, everybody: list[str]) -> str:
    if len(everybody) <= VAL_OFFSET:
        raise ValueError(f"LOSO needs at least {VAL_OFFSET + 1} people, got {everybody}")
    if test not in everybody:
        raise ValueError(f"{test} has no reviewed photos (known: {everybody})")
    return everybody[(everybody.index(test) + VAL_OFFSET) % len(everybody)]


def make_plan(rows: list[dict]) -> dict:
    who = people(rows)
    photos = "\n".join(f"{r['filepath']},{r['final_label']}" for r in rows)
    return {
        "photos": {s: sum(r["subject"] == s for r in rows) for s in who},
        "photos_sha256": hashlib.sha256(photos.encode()).hexdigest(),
        "folds": {s: {"val": val_subject(s, who),
                      "train": sorted(set(who) - {s, val_subject(s, who)})} for s in who},
    }


def lock_plan(loso_dir: Path, plan: dict) -> None:
    """Write plan.json, or stop if the folder belongs to another plan."""
    path = loso_dir / "plan.json"
    advice = "Use a new RUN_TAG."
    if path.is_file():
        if json.loads(path.read_text()) != plan:
            raise SystemExit(f"{path} was made for other people, photos or labels. {advice}")
        return
    folds = sorted(loso_dir.glob("fold_*"))             # a run from before plan.json existed
    if folds and plan["photos_sha256"] != PUBLISHED_PHOTOS:
        raise SystemExit(f"{loso_dir} has folds but no plan.json: they were trained on other photos or labels. {advice}")
    for fold in folds:
        history, test = fold / "history.json", fold.name.removeprefix("fold_")
        if not history.is_file():
            raise SystemExit(f"{fold} was started without a plan, its people are unknown. {advice}")
        split, want = json.loads(history.read_text()).get("self_subjects"), plan["folds"].get(test)
        if want is None or split != {"train": want["train"], "val": [want["val"]], "test": [test]}:
            raise SystemExit(f"{fold} was trained with another split ({split}). {advice}")
    loso_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, indent=2) + "\n")


def main(argv: list[str]) -> None:
    rows = used_rows()
    if argv == ["people"]:
        print(" ".join(people(rows)))
    elif len(argv) == 2 and argv[0] == "val":
        print(val_subject(argv[1], people(rows)))
    elif len(argv) == 2 and argv[0] == "plan":
        lock_plan(Path(argv[1]), make_plan(rows))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
