"""Download FER+, RAF-DB, and AffectNet, audit them, and lay them out for merge_ferplus.py.

Sources (public, no token):
  * FER2013 images: HF `Aaryan333/fer2013_train_publicTest_privateTest`
  * FER+ labels:    microsoft/FERPlus `fer2013new.csv`
  * RAF-DB basic:   HF `elipaluma/RAF-DB_Kaggle`
  * AffectNet-7:    HF `Mauregato/affectnet_short` (contempt dropped; val split 50/50 -> val/test)

Audit (written to <out>/audit_report.json, aborts on hard failures):
  1. per-class counts vs the official numbers (FER+ / RAF-DB)
  2. FER2013 <-> FER+ row alignment
  3. near-duplicates across splits (perceptual hash + lazy pixel check); train
     copies of val/test images are deleted
  4. shortcut check: can trivial image statistics predict the class?
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

FERPLUS_CSV = "https://raw.githubusercontent.com/microsoft/FERPlus/master/fer2013new.csv"
FER_HF = "Aaryan333/fer2013_train_publicTest_privateTest"
RAF_HF = "elipaluma/RAF-DB_Kaggle"
AFFECTNET_HF = "Mauregato/affectnet_short"

FER_HF_NAMES = ["anger", "disgust", "fear", "happiness", "sadness", "surprise", "neutral"]
FERPLUS_VOTE_COLS = ["neutral", "happiness", "surprise", "sadness", "anger",
                     "disgust", "fear", "contempt", "unknown", "NF"]
FER_SPLITS = {"train": ("Training", "FER2013Train"),
              "publicTest": ("PublicTest", "FER2013Valid"),
              "privateTest": ("PrivateTest", "FER2013Test")}
FER_OFFICIAL_TRAIN = {"anger": 3995, "disgust": 436, "fear": 4097, "happiness": 7215,
                      "sadness": 4830, "surprise": 3171, "neutral": 4965}

RAF_INDEX = {1: "surprise", 2: "fear", 3: "disgust", 4: "happiness",
             5: "sadness", 6: "anger", 7: "neutral"}
RAF_OFFICIAL = {"train": {1: 1290, 2: 281, 3: 717, 4: 4772, 5: 1982, 6: 705, 7: 2524},
                "test": {1: 329, 2: 74, 3: 160, 4: 1185, 5: 478, 6: 162, 7: 680}}

AFFECTNET_NAME_MAP = {
    "anger": "anger",
    "surprise": "surprise",
    "happy": "happiness",
    "happiness": "happiness",
    "neutral": "neutral",
    "fear": "fear",
    "sad": "sadness",
    "sadness": "sadness",
    "disgust": "disgust",
}


def _to_pil(img) -> Image.Image:
    return img if isinstance(img, Image.Image) else Image.open(io.BytesIO(img["bytes"]))


def _phash(img: Image.Image) -> int:
    import imagehash
    return int(str(imagehash.phash(img.convert("L"))), 16)


def _small(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("L").resize((48, 48)), dtype=np.float32)


def _stats(img: Image.Image) -> list[float]:
    g = np.asarray(img.convert("L"), dtype=np.float32)
    lap = np.abs(np.diff(g, 2, axis=0)).mean() + np.abs(np.diff(g, 2, axis=1)).mean()
    return [float(img.size[0]), float(img.size[1]), float(g.mean()), float(g.std()), float(lap)]


def _record(source: str, split: str, path: Path, label: str, img: Image.Image) -> dict:
    return {
        "source": source,
        "split": split,
        "path": str(path),
        "label": label,
        "h": _phash(img),
        "stats": _stats(img),
    }


# ── FER+ ───────────────────────────────────────────────────────
def prepare_ferplus(out: Path, report: dict, records: list) -> None:
    from datasets import load_dataset
    print("downloading FER+ labels …")
    rows = list(csv.DictReader(io.StringIO(
        urllib.request.urlopen(FERPLUS_CSV, timeout=60).read().decode())))
    by_usage = defaultdict(list)
    for r in rows:
        by_usage[r["Usage"]].append(r)

    print(f"downloading {FER_HF} …")
    ds = load_dataset(FER_HF)
    rep = report["ferplus"] = {"splits": {}}

    train_counts = Counter(FER_HF_NAMES[l] for l in ds["train"]["label"])
    rep["fer2013_train_counts_match_official"] = dict(train_counts) == FER_OFFICIAL_TRAIN
    if not rep["fer2013_train_counts_match_official"]:
        raise SystemExit(f"FER2013 train counts differ from official: {dict(train_counts)}")

    agree = total = 0
    for hf_split, (usage, folder) in FER_SPLITS.items():
        imgs, labels = ds[hf_split], by_usage[usage]
        if len(imgs) != len(labels):
            raise SystemExit(f"{hf_split}: {len(imgs)} images vs {len(labels)} FER+ rows")
        d = out / "FERPlus" / "data" / folder
        d.mkdir(parents=True, exist_ok=True)
        label_rows, kept = [], Counter()
        for ex, lab in zip(imgs, labels):
            name = lab["Image name"].strip()
            if not name:
                continue
            votes = [int(lab[c]) for c in FERPLUS_VOTE_COLS]
            emo_votes = votes[:7]
            if max(emo_votes) > 0:
                total += 1
                agree += FER_HF_NAMES[ex["label"]] == FERPLUS_VOTE_COLS[int(np.argmax(emo_votes))]
            img = _to_pil(ex["image"]).convert("RGB")
            p = d / name
            img.save(p)
            label_rows.append([name, 1, *votes])
            lbl = FERPLUS_VOTE_COLS[int(np.argmax(votes[:8]))]
            kept[lbl] += 1
            records.append(_record("ferplus", hf_split, p, lbl, img))
        with open(d / "label.csv", "w", newline="") as f:
            csv.writer(f).writerows(label_rows)
        rep["splits"][folder] = {"images": len(label_rows), "majority_label_counts": dict(kept)}
        print(f"  {folder}: {len(label_rows)} images")

    rep["fer2013_vs_ferplus_agreement"] = round(agree / max(total, 1), 4)
    print(f"  FER2013 label vs FER+ majority agreement: {rep['fer2013_vs_ferplus_agreement']:.1%}")
    if rep["fer2013_vs_ferplus_agreement"] < 0.55:
        raise SystemExit("FER2013 and FER+ rows look misaligned — aborting")


# ── RAF-DB ─────────────────────────────────────────────────────
def prepare_rafdb(out: Path, report: dict, records: list) -> None:
    from datasets import load_dataset
    print(f"downloading {RAF_HF} …")
    ds = load_dataset(RAF_HF)
    rep = report["rafdb"] = {}
    for split in ("train", "test"):
        counts = Counter(int(l) for l in ds[split]["label"])
        rep[f"{split}_counts"] = {RAF_INDEX[k]: v for k, v in sorted(counts.items())}
        rep[f"{split}_matches_official"] = dict(counts) == RAF_OFFICIAL[split]
        if sum(counts.values()) != sum(RAF_OFFICIAL[split].values()):
            raise SystemExit(f"RAF-DB {split} has {sum(counts.values())} images, "
                             f"official {sum(RAF_OFFICIAL[split].values())} — wrong mirror?")
        if not rep[f"{split}_matches_official"]:
            print(f"  ⚠ RAF-DB {split} per-class counts differ from official: {dict(counts)}")
        for idx in RAF_INDEX:
            (out / "DATASET" / split / str(idx)).mkdir(parents=True, exist_ok=True)
        for i, ex in enumerate(ds[split]):
            p = out / "DATASET" / split / str(int(ex["label"])) / f"raf_{split}_{i:05d}.jpg"
            img = _to_pil(ex["image"]).convert("RGB")
            img.save(p, quality=95)
            records.append(_record("rafdb", split, p, RAF_INDEX[int(ex["label"])], img))
        print(f"  {split}: {sum(counts.values())} images, per-class match official: "
              f"{rep[f'{split}_matches_official']}")


# ── AffectNet (7-class subset) ─────────────────────────────────
def prepare_affectnet(out: Path, report: dict, records: list, seed: int = 42) -> None:
    from datasets import load_dataset
    print(f"downloading {AFFECTNET_HF} …")
    ds = load_dataset(AFFECTNET_HF)
    rep = report["affectnet"] = {}
    names = ds["train"].features["label"].names

    def _save_split(rows_iter, split_name: str, indices: list[int] | None = None) -> Counter:
        counts = Counter()
        for cls in set(AFFECTNET_NAME_MAP.values()):
            (out / "AffectNet" / split_name / cls).mkdir(parents=True, exist_ok=True)
        seq = enumerate(rows_iter) if indices is None else ((idx, rows_iter[idx]) for idx in indices)
        for i, ex in seq:
            raw_lbl = names[int(ex["label"])].lower()
            lbl = AFFECTNET_NAME_MAP.get(raw_lbl)
            if lbl is None:  # contempt dropped
                continue
            p = out / "AffectNet" / split_name / lbl / f"aff_{split_name}_{i:05d}.jpg"
            img = _to_pil(ex["image"]).convert("RGB")
            img.save(p, quality=95)
            counts[lbl] += 1
            records.append(_record("affectnet", split_name, p, lbl, img))
        return counts

    tr_counts = _save_split(ds["train"], "train")
    rep["train_counts"] = dict(tr_counts)

    # Split HF val 50/50 stratified by class -> val / test
    rng = np.random.default_rng(seed)
    val_labels = np.array(ds["val"]["label"])
    val_idx, test_idx = [], []
    for cls_id in np.unique(val_labels):
        rows = np.where(val_labels == cls_id)[0].copy()
        rng.shuffle(rows)
        half = len(rows) // 2
        val_idx.extend(rows[:half].tolist())
        test_idx.extend(rows[half:].tolist())

    val_counts = _save_split(ds["val"], "val", sorted(val_idx))
    test_counts = _save_split(ds["val"], "test", sorted(test_idx))
    rep["val_counts"] = dict(val_counts)
    rep["test_counts"] = dict(test_counts)
    print(f"  AffectNet: train={sum(tr_counts.values())}  val={sum(val_counts.values())}  "
          f"test={sum(test_counts.values())}")


# ── audit ──────────────────────────────────────────────────────
def dedupe(records: list, report: dict) -> None:
    """Drop training images that are near-copies of any val/test image."""
    print("hashing for near-duplicates …")
    by_hash = defaultdict(list)
    for r in records:
        by_hash[r["h"]].append(r)

    removed = Counter()
    small_cache: dict[str, np.ndarray] = {}

    def _get_small(path: str) -> np.ndarray:
        if path not in small_cache:
            with Image.open(path) as im:
                small_cache[path] = _small(im)
        return small_cache[path]

    for group in by_hash.values():
        held = [r for r in group if r["split"] != "train"]
        if not held:
            continue
        trains = [r for r in group if r["split"] == "train"]
        if not trains:
            continue
        for r in trains:
            sr = _get_small(r["path"])
            if any(np.abs(sr - _get_small(h["path"])).mean() < 3 for h in held):
                Path(r["path"]).unlink(missing_ok=True)
                removed[r["source"]] += 1
                r["removed"] = True

    ferdir = {}
    for r in records:
        if r["source"] == "ferplus" and r.get("removed"):
            ferdir.setdefault(Path(r["path"]).parent, set()).add(Path(r["path"]).name)
    for d, names in ferdir.items():
        rows = [row for row in csv.reader(open(d / "label.csv")) if row[0] not in names]
        with open(d / "label.csv", "w", newline="") as f:
            csv.writer(f).writerows(rows)
    report["duplicates_removed_from_train"] = dict(removed)
    print(f"  removed train copies of val/test images: {dict(removed)}")


def shortcut_check(records: list, report: dict) -> None:
    """Within each source, predict the class from trivial image statistics."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    out = {}
    for src in ("ferplus", "rafdb", "affectnet"):
        rs = [r for r in records if r["source"] == src and not r.get("removed")]
        if not rs:
            continue
        X = np.array([r["stats"] for r in rs], dtype=np.float32)
        y = np.array([r["label"] for r in rs])
        majority = Counter(y).most_common(1)[0][1] / len(y)
        acc = cross_val_score(
            LogisticRegression(max_iter=2000),
            (X - X.mean(0)) / (X.std(0) + 1e-6),
            y,
            cv=3,
        ).mean()
        out[src] = {"stats_classifier_acc": round(float(acc), 4), "majority_baseline": round(majority, 4)}
        flag = "  ⚠ possible shortcut" if acc > majority + 0.05 else ""
        print(f"  {src}: trivial-stats classifier {acc:.3f} vs majority {majority:.3f}{flag}")
    report["shortcut_check"] = out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("/content"))
    ap.add_argument("--skip-ferplus", action="store_true")
    ap.add_argument("--skip-rafdb", action="store_true")
    ap.add_argument("--skip-affectnet", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    report, records = {}, []
    if not args.skip_ferplus:
        prepare_ferplus(args.out, report, records)
    if not args.skip_rafdb:
        prepare_rafdb(args.out, report, records)
    if not args.skip_affectnet:
        prepare_affectnet(args.out, report, records, seed=args.seed)
    dedupe(records, report)
    shortcut_check(records, report)
    (args.out / "audit_report.json").write_text(json.dumps(report, indent=2))
    print(f"\n✓ audit report: {args.out / 'audit_report.json'}")


if __name__ == "__main__":
    main()
