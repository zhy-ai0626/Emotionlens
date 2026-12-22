"""PyTorch Dataset for emotion classification (7 classes — contempt dropped).

Reads either:
  - dataset/{train,val,test}.csv (produced by merge_ferplus.py): columns
    path, label, source, subject, and optional p_<class> soft probability columns.
  - prelabels.csv (root): fallback for self-only training.

__getitem__ returns (img, label_idx, soft_target, source_idx).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

CLASSES = [
    "neutral", "happiness", "surprise", "sadness",
    "anger", "disgust", "fear",
]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
PROB_COLS = [f"p_{c}" for c in CLASSES]

SOURCES = ["self", "ferplus", "rafdb", "extra", "unknown"]
SOURCE_TO_IDX = {s: i for i, s in enumerate(SOURCES)}

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class EmotionDataset(Dataset):
    """Loads (image_tensor, label_idx, soft_target_tensor, source_idx) tuples."""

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
        self._soft_targets = self._build_soft_targets()
        self.check_face_files()

    def _build_soft_targets(self) -> np.ndarray:
        n = len(self.df)
        if all(c in self.df.columns for c in PROB_COLS):
            arr = self.df[PROB_COLS].to_numpy(dtype=np.float32)
            row_sum = arr.sum(axis=1, keepdims=True)
            valid = row_sum[:, 0] > 0
            out = np.zeros((n, len(CLASSES)), dtype=np.float32)
            out[valid] = arr[valid] / row_sum[valid]
            for i in np.where(~valid)[0]:
                out[i, CLASS_TO_IDX[self.df.iloc[i][self.label_col]]] = 1.0
            return out
        out = np.zeros((n, len(CLASSES)), dtype=np.float32)
        for i, lbl in enumerate(self.df[self.label_col]):
            out[i, CLASS_TO_IDX[lbl]] = 1.0
        return out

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
                    return Path(*parts)
        return raw_path

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, torch.Tensor, int]:
        row = self.df.iloc[idx]
        img = Image.open(self._resolve(row[self.path_col])).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        label_idx = CLASS_TO_IDX[row[self.label_col]]
        soft_target = torch.from_numpy(self._soft_targets[idx])
        return img, label_idx, soft_target, int(row["_src_idx"])

    def class_counts(self) -> list[int]:
        counts = self.df[self.label_col].value_counts().to_dict()
        return [counts.get(c, 0) for c in CLASSES]

    def source_counts(self) -> dict[str, int]:
        counts = self.df["_src_idx"].value_counts().to_dict()
        return {SOURCES[i]: int(counts.get(i, 0)) for i in range(len(SOURCES))}

    def source_indices(self) -> list[int]:
        """Return source_idx per row, for building a WeightedRandomSampler."""
        return self.df["_src_idx"].tolist()
