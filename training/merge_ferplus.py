"""Merge human-reviewed self-captured data + FERPlus + RAF-DB into train/val/test CSVs.

Each data source may be used on its own; at least one must be supplied
(self-captured data is auto-included if prelabels.csv exists).

Prerequisite - FERPlus
----------------------
Generate the PNG files with Microsoft FERPlus' helper script:

    https://github.com/microsoft/FERPlus
    python generate_training_data.py -d <out_dir> -fer fer2013.csv -ferplus fer2013new.csv

Pass <out_dir> to --ferplus-dir. Expected layout:

    <out_dir>/
        FER2013Train/   fer0000000.png ... label.csv
        FER2013Valid/   label.csv
        FER2013Test/    label.csv

label.csv has no header; the column order is fixed as:
    image, num_faces, neutral, happiness, surprise, sadness, anger,
    disgust, fear, contempt, unknown, NF

Prerequisite - RAF-DB
---------------------
Pull `shuvoalok/raf-db-dataset` (or any RAF-DB basic mirror) from Kaggle,
unzip, and expect:

    <rafdb_dir>/
        DATASET/
            train/  1/ 2/ ... 7/ *.jpg
            test/   1/ 2/ ... 7/ *.jpg

Subdirectory names are RAF-DB's official emotion indices (contempt does
not exist, which lines up with our 7 classes):
    1=surprise  2=fear  3=disgust  4=happiness  5=sadness  6=anger  7=neutral

RAF-DB has no official val split, so val is sampled class-stratified from
train via --rafdb-val-frac (default 0.1).

Split rules
-----------
- Self-captured: split BY SUBJECT (same person never appears in two splits)
  to prevent identity leakage
- FERPlus: keep its official splits
- RAF-DB: keep its official train/test, draw val stratified from train

Output: dataset/{train,val,test}.csv  columns: path, label, source, subject
where source ∈ {self, ferplus, rafdb}

Usage
-----
    # Three sources at once (recommended)
    python merge_ferplus.py --ferplus-dir /path/to/FERPlus/data --rafdb-dir /path/to/RAF-DB
    # RAF-DB only (+ self)
    python merge_ferplus.py --rafdb-dir /path/to/RAF-DB
    # FERPlus only (+ self, original behaviour)
    python merge_ferplus.py --ferplus-dir /path/to/FERPlus/data
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
PRELABELS = ROOT / "prelabels.csv"
OUT_DIR = ROOT / "dataset"

FERPLUS_CLASSES = [
    "neutral", "happiness", "surprise", "sadness",
    "anger", "disgust", "fear", "contempt",
]
SPLIT_MAP = {
    "FER2013Train": "train",
    "FER2013Valid": "val",
    "FER2013Test": "test",
}
LABEL_CSV_COLS = [
    "image", "num_faces",
    "neutral", "happiness", "surprise", "sadness",
    "anger", "disgust", "fear", "contempt",
    "unknown", "NF",
]

# RAF-DB basic official label index -> emotion name
RAFDB_INDEX_TO_LABEL = {
    1: "surprise",
    2: "fear",
    3: "disgust",
    4: "happiness",
    5: "sadness",
    6: "anger",
    7: "neutral",
}
RAFDB_IMG_EXTS = {".jpg", ".jpeg", ".png"}

# Locked self-captured subject -> split map, shared with training/train.py
# (val=user1 covers all 7 classes; test=user5 is held out; new members
# default to train). Single copy: self_subject_split.json.
def _load_subject_split() -> dict[str, str]:
    with open(ROOT / "self_subject_split.json", encoding="utf-8") as f:
        return {k: v for k, v in json.load(f).items() if not k.startswith("_")}


SELF_SUBJECT_SPLIT: dict[str, str] = _load_subject_split()


def load_ferplus(ferplus_dir: Path) -> pd.DataFrame:
    rows = []
    for sub, split in SPLIT_MAP.items():
        d = ferplus_dir / sub
        label_csv = d / "label.csv"
        if not label_csv.exists():
            print(f"  ! missing {label_csv} - skipping {split} split")
            continue
        df = pd.read_csv(label_csv, header=None, names=LABEL_CSV_COLS)

        votes = df[FERPLUS_CLASSES].to_numpy()
        unk = df[["unknown", "NF"]].to_numpy().sum(axis=1)
        keep = votes.sum(axis=1) > unk
        df = df[keep].copy()

        df["label"] = [FERPLUS_CLASSES[i]
                       for i in df[FERPLUS_CLASSES].to_numpy().argmax(axis=1)]
        df["path"] = df["image"].apply(lambda x: str((d / x).resolve()))
        df["split"] = split
        df["subject"] = f"ferplus_{split}"
        df["source"] = "ferplus"
        rows.append(df[["path", "label", "split", "subject", "source"]])
    if not rows:
        return pd.DataFrame(columns=["path", "label", "split", "subject", "source"])
    return pd.concat(rows, ignore_index=True)


def _find_rafdb_base(rafdb_dir: Path) -> Path:
    """The RAF-DB Kaggle mirror's train/test may live at the root or under DATASET/."""
    candidates = [
        rafdb_dir,
        rafdb_dir / "DATASET",
        rafdb_dir / "dataset",
        rafdb_dir / "RAF-DB" / "DATASET",
    ]
    for c in candidates:
        if (c / "train").is_dir() and (c / "test").is_dir():
            return c
    raise FileNotFoundError(
        f"could not find RAF-DB train/ and test/ under {rafdb_dir}. "
        f"Tried: {[str(c) for c in candidates]}"
    )


def load_rafdb(rafdb_dir: Path, val_frac: float = 0.1, seed: int = 42) -> pd.DataFrame:
    empty_cols = ["path", "label", "split", "subject", "source"]
    base = _find_rafdb_base(rafdb_dir)

    def _scan(split_dir: Path) -> list[dict]:
        rows = []
        for idx, label in RAFDB_INDEX_TO_LABEL.items():
            d = split_dir / str(idx)
            if not d.is_dir():
                continue
            for img in sorted(d.iterdir()):
                if img.suffix.lower() in RAFDB_IMG_EXTS:
                    rows.append({"path": str(img.resolve()), "label": label})
        return rows

    train_rows = _scan(base / "train")
    test_rows = _scan(base / "test")
    if not train_rows and not test_rows:
        print(f"NOTE: no RAF-DB images found under {base}, skipping.")
        return pd.DataFrame(columns=empty_cols)

    rng = np.random.default_rng(seed)
    df_tr = pd.DataFrame(train_rows)
    val_mask = pd.Series(False, index=df_tr.index)
    for _, grp in df_tr.groupby("label"):
        n = len(grp)
        n_val = max(1, int(round(n * val_frac))) if n > 1 else 0
        if n_val == 0:
            continue
        pick = rng.choice(grp.index.to_numpy(), size=n_val, replace=False)
        val_mask.loc[pick] = True

    out = []
    for i, r in df_tr.iterrows():
        split = "val" if val_mask.loc[i] else "train"
        out.append({**r, "split": split, "subject": f"rafdb_{split}", "source": "rafdb"})
    for r in test_rows:
        out.append({**r, "split": "test", "subject": "rafdb_test", "source": "rafdb"})

    df = pd.DataFrame(out, columns=empty_cols)
    print(f"RAF-DB scanned: train={int((df['split']=='train').sum())}  "
          f"val={int((df['split']=='val').sum())}  "
          f"test={int((df['split']=='test').sum())}  (val_frac={val_frac})")
    return df


def load_ours(seed: int = 42) -> pd.DataFrame:
    _ = seed  # split uses the explicit dict above; seed kept for API stability
    empty_cols = ["path", "label", "split", "subject", "source"]
    if not PRELABELS.exists():
        print("NOTE: prelabels.csv not found, self-captured data will not be included.")
        return pd.DataFrame(columns=empty_cols)
    df = pd.read_csv(PRELABELS)
    if "reviewed" in df.columns and df["reviewed"].dtype != bool:
        df["reviewed"] = df["reviewed"].astype(str).str.lower() == "true"
    df = df[df["reviewed"]]
    df = df[df["final_label"].isin(FERPLUS_CLASSES)]
    if df.empty:
        print("NOTE: prelabels.csv has no reviewed rows, self-captured data will not be included.")
        return pd.DataFrame(columns=empty_cols)

    unknown = sorted(set(df["subject"].unique()) - SELF_SUBJECT_SPLIT.keys())
    if unknown:
        print(f"WARNING: subjects not registered in SELF_SUBJECT_SPLIT: {unknown}, defaulting them to train.")

    df = df.copy()
    # Normalize Windows-style backslashes to forward slashes for cross-platform safety
    df["filepath"] = df["filepath"].str.replace("\\", "/", regex=False)
    df["split"] = df["subject"].map(lambda s: SELF_SUBJECT_SPLIT.get(s, "train"))
    df["path"] = df["filepath"].apply(lambda x: str((ROOT / x).resolve()))
    df["source"] = "self"
    df = df.rename(columns={"final_label": "label"})

    by_split = {sp: sorted(df[df["split"] == sp]["subject"].unique().tolist())
                for sp in ("train", "val", "test")}
    print(f"self-captured subject split (locked map): "
          f"train={by_split['train']}  val={by_split['val']}  test={by_split['test']}")
    return df[["path", "label", "split", "subject", "source"]]


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Merge self-captured data + FERPlus + RAF-DB into train/val/test CSVs"
    )
    ap.add_argument("--ferplus-dir", type=Path, default=None,
                    help="path to the data/ directory produced by FERPlus' "
                         "generate_training_data.py")
    ap.add_argument("--rafdb-dir", type=Path, default=None,
                    help="RAF-DB root (containing DATASET/train, DATASET/test or train/test)")
    ap.add_argument("--rafdb-val-frac", type=float, default=0.1,
                    help="fraction of RAF-DB train sampled (stratified) as val (default 0.1)")
    ap.add_argument("--seed", type=int, default=42,
                    help="random seed for the self subject split and RAF-DB val sampling (default 42)")
    args = ap.parse_args()

    if args.ferplus_dir is None and args.rafdb_dir is None:
        # Self-only is allowed but worth flagging
        print("NOTE: neither --ferplus-dir nor --rafdb-dir specified; merging self-captured only.")

    OUT_DIR.mkdir(exist_ok=True)
    parts = [load_ours(args.seed)]
    if args.ferplus_dir is not None:
        parts.append(load_ferplus(args.ferplus_dir))
    if args.rafdb_dir is not None:
        parts.append(load_rafdb(args.rafdb_dir, val_frac=args.rafdb_val_frac,
                                seed=args.seed))
    combined = pd.concat(parts, ignore_index=True)

    if combined.empty:
        raise RuntimeError("nothing to merge (self / FERPlus / RAF-DB are all empty).")

    print()
    for split in ["train", "val", "test"]:
        sub = combined[combined["split"] == split]
        path = OUT_DIR / f"{split}.csv"
        sub[["path", "label", "source", "subject"]].to_csv(path, index=False)
        n_self = int((sub["source"] == "self").sum())
        n_fer = int((sub["source"] == "ferplus").sum())
        n_raf = int((sub["source"] == "rafdb").sum())
        print(f"{split:>5}: total={len(sub):>6}  self={n_self:>4}  "
              f"FERPlus={n_fer:>6}  RAF-DB={n_raf:>6}  -> {path}")
    print("\nMerge complete. Next step: training/train.py will read dataset/{train,val,test}.csv.")


if __name__ == "__main__":
    main()
