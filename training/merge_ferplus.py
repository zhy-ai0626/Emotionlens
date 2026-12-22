"""Merge human-reviewed self-captured data + FERPlus + RAF-DB (+ optional extra)
into train/val/test CSVs with soft probability targets.

Output: dataset/{train,val,test}.csv
Columns: path, label, source, subject, p_neutral, p_happiness, p_surprise,
         p_sadness, p_anger, p_disgust, p_fear

For FERPlus, soft probabilities are normalized from the 10-annotator vote counts
over the 7 active emotion classes (contempt dropped). For RAF-DB / self / extra,
soft targets are one-hot.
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

CLASSES_7 = [
    "neutral", "happiness", "surprise", "sadness",
    "anger", "disgust", "fear",
]
PROB_COLS = [f"p_{c}" for c in CLASSES_7]

FERPLUS_CLASSES = CLASSES_7 + ["contempt"]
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

RAFDB_INDEX_TO_LABEL = {
    1: "surprise",
    2: "fear",
    3: "disgust",
    4: "happiness",
    5: "sadness",
    6: "anger",
    7: "neutral",
}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def _load_subject_split() -> dict[str, str]:
    with open(ROOT / "self_subject_split.json", encoding="utf-8") as f:
        return {k: v for k, v in json.load(f).items() if not k.startswith("_")}


SELF_SUBJECT_SPLIT: dict[str, str] = _load_subject_split()


def _one_hot_probs(labels: pd.Series) -> np.ndarray:
    idx = {c: i for i, c in enumerate(CLASSES_7)}
    arr = np.zeros((len(labels), len(CLASSES_7)), dtype=np.float32)
    for row_i, lbl in enumerate(labels):
        if lbl in idx:
            arr[row_i, idx[lbl]] = 1.0
    return arr


def _attach_one_hot(df: pd.DataFrame) -> pd.DataFrame:
    arr = _one_hot_probs(df["label"])
    for i, col in enumerate(PROB_COLS):
        df[col] = arr[:, i]
    return df


def load_ferplus(ferplus_dir: Path, min_votes: int = 1) -> pd.DataFrame:
    rows = []
    cols_out = ["path", "label", "split", "subject", "source", *PROB_COLS]
    for sub, split in SPLIT_MAP.items():
        d = ferplus_dir / sub
        label_csv = d / "label.csv"
        if not label_csv.exists():
            print(f"  ! missing {label_csv} - skipping {split} split")
            continue
        df = pd.read_csv(label_csv, header=None, names=LABEL_CSV_COLS)

        votes_8 = df[FERPLUS_CLASSES].to_numpy(dtype=np.float64)
        unk = df[["unknown", "NF"]].to_numpy(dtype=np.float64).sum(axis=1)
        votes_7 = df[CLASSES_7].to_numpy(dtype=np.float64)
        votes_7_sum = votes_7.sum(axis=1)

        # Keep valid non-contempt rows (matches previous filter: argmax(8) != contempt)
        keep = (votes_8.sum(axis=1) > unk) & (votes_8.argmax(axis=1) != 7) & (votes_7_sum >= min_votes)
        df = df[keep].copy()
        votes_7 = votes_7[keep]
        votes_7_sum = votes_7_sum[keep]

        probs = (votes_7 / votes_7_sum[:, None]).astype(np.float32)
        df["label"] = [CLASSES_7[i] for i in votes_7.argmax(axis=1)]
        df["path"] = df["image"].apply(lambda x: str((d / str(x)).resolve()))
        df["split"] = split
        df["subject"] = f"ferplus_{split}"
        df["source"] = "ferplus"
        for i, col in enumerate(PROB_COLS):
            df[col] = probs[:, i]
        rows.append(df[cols_out])
    if not rows:
        return pd.DataFrame(columns=cols_out)
    return pd.concat(rows, ignore_index=True)


def _find_rafdb_base(rafdb_dir: Path) -> Path:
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
    empty_cols = ["path", "label", "split", "subject", "source", *PROB_COLS]
    base = _find_rafdb_base(rafdb_dir)

    def _scan(split_dir: Path) -> list[dict]:
        rows = []
        for idx, label in RAFDB_INDEX_TO_LABEL.items():
            d = split_dir / str(idx)
            if not d.is_dir():
                continue
            for img in sorted(d.iterdir()):
                if img.suffix.lower() in IMG_EXTS:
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

    df = pd.DataFrame(out)
    df = _attach_one_hot(df)[empty_cols]
    print(f"RAF-DB scanned: train={int((df['split']=='train').sum())}  "
          f"val={int((df['split']=='val').sum())}  "
          f"test={int((df['split']=='test').sum())}  (val_frac={val_frac})")
    return df


def load_extra_dir(extra_dir: Path) -> pd.DataFrame:
    """Load optional extra folder-per-class dataset (e.g., AffectNet / ExpW).

    Expected layout: <extra_dir>/{train,val,test}/<emotion_name>/*.(jpg|png|...)
    or <extra_dir>/<emotion_name>/* (all treated as train).
    """
    cols = ["path", "label", "split", "subject", "source", *PROB_COLS]
    rows = []
    has_splits = any((extra_dir / sp).is_dir() for sp in ("train", "val", "test"))
    splits = ("train", "val", "test") if has_splits else ("train",)
    for sp in splits:
        base = extra_dir / sp if has_splits else extra_dir
        if not base.is_dir():
            continue
        for cls in CLASSES_7:
            d = base / cls
            if not d.is_dir():
                continue
            for img in sorted(d.iterdir()):
                if img.suffix.lower() in IMG_EXTS and not img.name.startswith("._"):
                    rows.append({
                        "path": str(img.resolve()),
                        "label": cls,
                        "split": sp,
                        "subject": f"extra_{sp}",
                        "source": "extra",
                    })
    if not rows:
        print(f"NOTE: no extra images found under {extra_dir}, skipping.")
        return pd.DataFrame(columns=cols)
    df = _attach_one_hot(pd.DataFrame(rows))[cols]
    print(f"Extra scanned ({extra_dir.name}): {len(df)} images")
    return df


def load_ours(
    seed: int = 42,
    val_subject: str | None = None,
    test_subject: str | None = None,
) -> pd.DataFrame:
    _ = seed
    empty_cols = ["path", "label", "split", "subject", "source", *PROB_COLS]
    if not PRELABELS.exists():
        print("NOTE: prelabels.csv not found, self-captured data will not be included.")
        return pd.DataFrame(columns=empty_cols)
    df = pd.read_csv(PRELABELS)
    if "reviewed" in df.columns and df["reviewed"].dtype != bool:
        df["reviewed"] = df["reviewed"].astype(str).str.lower() == "true"
    df = df[df["reviewed"]]
    df = df[df["final_label"].isin(CLASSES_7)]
    if df.empty:
        print("NOTE: prelabels.csv has no reviewed rows, self-captured data will not be included.")
        return pd.DataFrame(columns=empty_cols)

    if val_subject is not None or test_subject is not None:
        split_map = {}
        for s in sorted(df["subject"].unique()):
            if test_subject and s == test_subject:
                split_map[s] = "test"
            elif val_subject and s == val_subject:
                split_map[s] = "val"
            else:
                split_map[s] = "train"
        mode_desc = f"override(val={val_subject}, test={test_subject})"
    else:
        split_map = SELF_SUBJECT_SPLIT
        unknown = sorted(set(df["subject"].unique()) - split_map.keys())
        if unknown:
            print(f"WARNING: subjects not registered in SELF_SUBJECT_SPLIT: {unknown}, defaulting them to train.")
        mode_desc = "locked map"

    df = df.copy()
    df["filepath"] = df["filepath"].str.replace("\\", "/", regex=False)
    df["split"] = df["subject"].map(lambda s: split_map.get(s, "train"))
    df["path"] = df["filepath"].apply(lambda x: str((ROOT / x).resolve()))
    df["source"] = "self"
    df = df.rename(columns={"final_label": "label"})
    df = _attach_one_hot(df)

    by_split = {sp: sorted(df[df["split"] == sp]["subject"].unique().tolist())
                for sp in ("train", "val", "test")}
    print(f"self-captured subject split ({mode_desc}): "
          f"train={by_split['train']}  val={by_split['val']}  test={by_split['test']}")
    return df[empty_cols]


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Merge self-captured data + FERPlus + RAF-DB into train/val/test CSVs"
    )
    ap.add_argument("--ferplus-dir", type=Path, default=None)
    ap.add_argument("--rafdb-dir", type=Path, default=None)
    ap.add_argument("--extra-dir", type=Path, default=None,
                    help="optional folder-per-class extra dataset (e.g. AffectNet/ExpW)")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--rafdb-val-frac", type=float, default=0.1)
    ap.add_argument("--val-subject", default=None,
                    help="override self validation subject (for LOSO)")
    ap.add_argument("--test-subject", default=None,
                    help="override self test subject (for LOSO)")
    ap.add_argument("--min-ferplus-votes", type=int, default=1,
                    help="minimum sum of 7-class votes to keep a FER+ image (default 1)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.ferplus_dir is None and args.rafdb_dir is None and args.extra_dir is None:
        print("NOTE: no public dataset flags specified; merging self-captured only.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    parts = [load_ours(args.seed, val_subject=args.val_subject, test_subject=args.test_subject)]
    if args.ferplus_dir is not None:
        parts.append(load_ferplus(args.ferplus_dir, min_votes=args.min_ferplus_votes))
    if args.rafdb_dir is not None:
        parts.append(load_rafdb(args.rafdb_dir, val_frac=args.rafdb_val_frac, seed=args.seed))
    if args.extra_dir is not None:
        parts.append(load_extra_dir(args.extra_dir))
    combined = pd.concat(parts, ignore_index=True)

    if combined.empty:
        raise RuntimeError("nothing to merge (all sources empty).")

    cols = ["path", "label", "source", "subject", *PROB_COLS]
    print()
    for split in ["train", "val", "test"]:
        sub = combined[combined["split"] == split]
        path = args.out_dir / f"{split}.csv"
        sub[cols].to_csv(path, index=False)
        n_self = int((sub["source"] == "self").sum())
        n_fer = int((sub["source"] == "ferplus").sum())
        n_raf = int((sub["source"] == "rafdb").sum())
        n_ext = int((sub["source"] == "extra").sum())
        print(f"{split:>5}: total={len(sub):>6}  self={n_self:>4}  "
              f"FERPlus={n_fer:>6}  RAF-DB={n_raf:>6}  extra={n_ext:>6}  -> {path}")
    print(f"\nMerge complete -> {args.out_dir}/{{train,val,test}}.csv")


if __name__ == "__main__":
    main()
