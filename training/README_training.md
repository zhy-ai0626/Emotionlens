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

- Self-captured: photos in `raw/` (real people, never in git); reviewed labels in
  `prelabels.csv`. New people: see `README_capture.md` and "Adding people" below.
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

## Adding people

After `label_captures.py import` (see `README_capture.md`) nothing has to be
edited; everything below reads the people from `prelabels.csv`:

1. **Splits.** A person missing from `self_subject_split.json` counts as `train`
   (a warning is printed). LOSO tests every person once whatever that file says.
2. **LOSO.** `loso_folds.py` fixes who validates whom: people sorted by number, the
   validation person two places after the tested one, wrapping around. The rule was
   fixed on 2026-12-25, before anybody after user6 was recorded; do not change it
   after seeing results. More people change some folds (with user7, user5 is
   validated by user7 instead of user1), so rerun **all** folds under a new
   `RUN_TAG`. `loso/plan.json` locks the folds and a hash of the photo list;
   `colab_run.sh` stops if a results folder belongs to other data. A folder from
   before `plan.json` is only accepted for the 1112 photos of `loso_v4`.
3. **Personalization.** `colab_run.sh` fine-tunes everybody. The held-out photos are
   whole capture bursts and are recorded in the checkpoint (`ft_eval_files`).
   **Its scores are not those of a new person**: the generic model it starts from
   was trained on the same people (everybody but `val` and `test` in
   `self_subject_split.json`), including the photos held out here. The report says
   so in `generic_saw_target` (true; null if the checkpoint does not record its
   people, as all models before 2026-12-25 and distilled ones). For an honest
   before / after start from the fold that never saw the person:
   `python training.py finetune --target user7 --ckpt <results>/loso/fold_user7/best.pt`.
4. **App.** Put `personalized_userN.pt` in `final_outputs/v7_kd/`; it appears in the
   model list by itself.

**Bursts.** In `finetune.burst_ids()` a burst ends with another instructed emotion or
a pause of more than 2 s; frames with the same recorded `burst_id` always stay
together. Two quick key presses for one emotion are therefore one burst. The first
1203 photos have no `burst_id`. Until 2026-12-25 bursts were guessed from file numbers and the
*reviewed* label, which left 28 of 288 evaluation photos within 1 s of a training
photo (13 in the same second). With the new rule it is 6 of 252 (0 in the same
second); those 6 show another instructed emotion. So the personalization scores
and the burst intervals already in `final_outputs/` follow the old rule and are
slightly optimistic; they were not recomputed. `eval_loso.py` now prints other
burst counts and intervals for them, the scores themselves do not change.

## Colab notebooks

The notebooks under `training/training/` reproduce the full pipeline on
Colab T4 with HuggingFace dataset mirrors (no Kaggle token needed).
They do download FER+ / RAF-DB themselves.

- `training/training/colab_train.ipynb` — generic model plus one personalized model
  per person, with `colab_run.sh` (EfficientNet-B0, EmotiEffLib start weights).
- `training/training/colab_loso.ipynb` — leave-one-subject-out with the v4 recipe, one
  fold per person (six people: about 4 h on an L4, 9 h on a T4; resumes after a disconnect). First run
  `prepare_bundle.sh <path>/bundle_loso_v4.tar.gz` and put the file in
  `emotionlens_train/` on Drive. Summarize with
  `scripts/eval_loso.py --loso-dir`; results in `final_outputs/loso_v4/`.
- `training/training/colab_bench_public.ipynb` — 23 public models on the self-captured photos
  (about 7 h on an L4; finished models are skipped after a disconnect). Uses the
  same bundle. Summarize with `scripts/compare_public_models.py`; results in
  `final_outputs/public_models/`.
- `training/training/archive/colab_personalization.ipynb` — archived, does not run:
  it used a contaminated RAF-DB mirror.
