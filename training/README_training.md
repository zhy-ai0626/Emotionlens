# training.py

CLI entry point for the model side of the project. It is a thin
dispatcher over the scripts in `training/`.

## Usage

```
python training.py <subcommand> [args...]
```

Pass `--help` after a subcommand to see its full argparse list, e.g.
`python training.py train --help`.

## Subcommands

| Subcommand  | Forwards to              | What it does                                                              |
|-------------|--------------------------|---------------------------------------------------------------------------|
| `train`     | `training/train.py`      | Train the generic 7-class classifier (ResNet-18 / VGG-16 / EfficientNet-B0). |
| `eval`      | `training/eval.py`       | Re-evaluate a saved checkpoint on val/test splits.                        |
| `finetune`  | `training/finetune.py`   | 5-epoch few-shot personalization on a target subject.                     |
| `face_crop` | `training/face_crop.py`  | One-shot MTCNN face cropper, writes `raw_face/` mirror of `raw/`.         |
| `predict`   | `training/inference.py`  | Single-image prediction (sanity check).                                   |

## Prerequisites

```
pip install -r training/requirements.txt
```

For multi-source training (FER+ + RAF-DB + self) you also need
`merge_ferplus.py` (in the same folder as `training.py`) plus the
FER+ / RAF-DB downloads (see "Where to get data" below).

## What gets auto-downloaded

`training.py` does NOT download datasets. On first run it WILL download:

- torchvision ImageNet pretrained weights (~45 MB for ResNet-18) for `train`
- facenet-pytorch MTCNN weights (~few MB) for `face_crop`

Both cache to `~/.cache/torch/hub/` and only download once.

## Where to get data

- Self-captured: bundled in `raw/`; reviewed labels in `prelabels.csv`.
- FER+: https://github.com/microsoft/FERPlus
- RAF-DB: https://www.kaggle.com/datasets/shuvoalok/raf-db-dataset

After downloading FER+ / RAF-DB, generate the merged CSVs:

```
python merge_ferplus.py --ferplus-dir /path/to/FERPlus/data \
                        --rafdb-dir   /path/to/RAF-DB
```

This produces `dataset/{train,val,test}.csv` which `training.py train`
reads when run without `--self-only`.

## Common commands

```
# Self-only training (no FER+ / RAF-DB downloads needed)
python training.py train --self-only --epochs 30 --face-crop --tta

# Full multi-source training (after running merge_ferplus.py).
# These are the flags used for final_outputs/v2/best.pt (see its history.json "args"):
python training.py train --epochs 30 --face-crop --self-oversample 20 \
                          --mixup-alpha 0.2 --label-smoothing 0.1 \
                          --class-weights sqrt --webcam-aug \
                          --select-metric macro_f1 --tta --resume

# Personalize for one subject
python training.py finetune --target user5 --lr 1e-4 \
    --ckpt training/checkpoints/best.pt

# Re-evaluate a checkpoint
python training.py eval --self-only \
    --ckpt training/checkpoints/best.pt
```

## Colab notebooks

The notebooks under `training/training/` reproduce the full pipeline on
Colab T4 with HuggingFace dataset mirrors (no Kaggle token needed).
They do download FER+ / RAF-DB themselves.

- `training/training/colab_train.ipynb` — generic-model training (50-70 min).
- `training/training/colab_loso.ipynb` — 6-fold leave-one-subject-out with the v4 recipe
  (about 4 h on an L4, 9 h on a T4; resumes after a disconnect). First run
  `prepare_bundle.sh <path>/bundle_loso_v4.tar.gz` and put the file in
  `emotionlens_train/` on Drive. Summarize with
  `scripts/eval_loso.py --loso-dir`; results in `final_outputs/loso_v4/`.
- `training/training/colab_bench_public.ipynb` — 23 public models on the self-captured photos
  (about 7 h on an L4; finished models are skipped after a disconnect). Uses the
  same bundle. Summarize with `scripts/compare_public_models.py`; results in
  `final_outputs/public_models/`.
- `training/training/colab_personalization.ipynb` — architecture ablation,
  leave-one-out personalization, lr ablation (1.5-2 h).
