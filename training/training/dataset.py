"""PyTorch Dataset for emotion classification (7 classes — contempt dropped).

Reads either:
  - dataset/{train,val,test}.csv (produced by merge_ferplus.py): columns
    path, label, source, subject — `path` is absolute, `source` ∈ {self, ferplus}.
  - prelabels.csv (root): fallback for self-only training (no FERPlus).
    Columns: filepath, subject, mode, capture_label, predicted_label,
    final_label, reviewed. Filepaths are relative to PROJECT_ROOT;
    `source` defaults to "self" since this CSV only holds self-captured data.

All images are loaded as RGB and passed through the provided transform.
Rows with label == "contempt" (or any label outside CLASSES) are dropped.

__getitem__ returns (img, label_idx, source_idx) so evaluate() can break
metrics down by source.

Pass face_dir="raw_face" to swap any "raw/" segment in the resolved path
to face_dir (typically the MTCNN-cropped mirror produced by face_crop.py).
Has no effect on FERPlus / RAF-DB paths (no "raw" segment), so face-crop is
self-only by design.

A missing face-crop file is an ERROR (raised when the dataset is built).
It used to fall back to the raw image silently, which let a whole training
run use uncropped self images without anyone noticing.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

CLASSES = [
    "neutral", "happiness", "surprise", "sadness",
    "anger", "disgust", "fear",
]  # contempt dropped — see improvement E in CLOUD.md / README
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

SOURCES = ["self", "ferplus", "rafdb", "unknown"]
SOURCE_TO_IDX = {s: i for i, s in enumerate(SOURCES)}

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class EmotionDataset(Dataset):
    """Loads (image_tensor, label_idx, source_idx) tuples."""

    def __init__(self, csv_path: Path, transform=None, face_dir: str | None = None):
        df = pd.read_csv(csv_path)
        if "path" in df.columns and "label" in df.columns:
            self.path_col, self.label_col = "path", "label"
            default_source = "unknown"
        elif "filepath" in df.columns and "final_label" in df.columns:
            self.path_col, self.label_col = "filepath", "final_label"
            default_source = "self"
            if "reviewed" in df.columns:
                df = df[df["reviewed"].astype(str).str.lower() == "true"]
        else:
            raise ValueError(
                f"{csv_path} must have either (path,label) or (filepath,final_label)"
            )

        df = df[df[self.label_col].isin(CLASSES)]

        if "source" in df.columns:
            src = df["source"].fillna(default_source)
        else:
            src = pd.Series([default_source] * len(df), index=df.index)
        df = df.assign(_src_idx=src.map(SOURCE_TO_IDX)
                                  .fillna(SOURCE_TO_IDX["unknown"])
                                  .astype(int))

        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.face_dir = face_dir
        self.subjects = sorted(self.df["subject"].unique().tolist()) \
            if "subject" in self.df.columns else []
        self.check_face_files()

    def check_face_files(self) -> None:
        """Raise if face_dir is set and any raw/ image has no face crop."""
        if not self.face_dir:
            return
        missing = [p for p in self.df[self.path_col]
                   if "raw" in Path(p).parts and not self._resolve(p).exists()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} images have no file under {self.face_dir}/ "
                f"(e.g. {missing[0]}). Run face_crop.py first.")

    def __len__(self) -> int:
        return len(self.df)

    def _resolve(self, p: str) -> Path:
        raw_path = Path(p) if Path(p).is_absolute() else PROJECT_ROOT / p
        if self.face_dir:
            parts = list(raw_path.parts)
            for i, part in enumerate(parts):
                if part == "raw":
                    parts[i] = self.face_dir
                    return Path(*parts)   # only swap first match; no fallback
        return raw_path

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, int]:
        row = self.df.iloc[idx]
        img = Image.open(self._resolve(row[self.path_col])).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, CLASS_TO_IDX[row[self.label_col]], int(row["_src_idx"])

    def class_counts(self) -> list[int]:
        counts = self.df[self.label_col].value_counts().to_dict()
        return [counts.get(c, 0) for c in CLASSES]

    def source_counts(self) -> dict[str, int]:
        counts = self.df["_src_idx"].value_counts().to_dict()
        return {SOURCES[i]: int(counts.get(i, 0)) for i in range(len(SOURCES))}

    def source_indices(self) -> list[int]:
        """Return source_idx per row, for building a WeightedRandomSampler."""
        return self.df["_src_idx"].tolist()
