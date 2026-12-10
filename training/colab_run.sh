#!/bin/bash
# Full retraining pipeline for Colab. Run from the unpacked bundle root:
#     bash /content/colab_run.sh
# Steps: deps → download + audit public data → crop self faces → merge →
# train generic model → fine-tune per user → copy results to Drive.
# Logs go to $RESULTS/logs so progress can be followed from Drive.
# Re-runnable: training checkpoints live on Drive ($CKPT) and train.py
# --resume continues from the last finished epoch; finished fine-tunes are
# skipped. After a disconnect just mount Drive, unpack the bundle, run again.
set -euo pipefail

export TQDM_DISABLE=1 PYTHONUNBUFFERED=1   # clean, live logs
ROOT=/content
RESULTS=${RESULTS:-/content/drive/MyDrive/emotionlens_train/results}
CKPT="$RESULTS/ckpt"
mkdir -p "$RESULTS/logs" "$CKPT"
cd "$ROOT"

step() { echo; echo "=== $(date +%H:%M:%S) $1 ==="; }

step "install"
pip -q install datasets imagehash 2>&1 | tail -2
# --no-deps: facenet-pytorch pins an old torch; Colab's torch works fine.
pip -q install --no-deps facenet-pytorch 2>&1 | tail -2
nvidia-smi --query-gpu=name,memory.total --format=csv | tee "$RESULTS/logs/gpu.txt"

step "prepare + audit public data"
python training/prepare_data.py --out "$ROOT" 2>&1 | tee "$RESULTS/logs/prepare.log"
cp "$ROOT/audit_report.json" "$RESULTS/"

step "crop self-captured faces"
(cd training && python face_crop.py) 2>&1 | tee "$RESULTS/logs/face_crop.log"
cp "$ROOT/raw_face/crop_manifest.json" "$RESULTS/"

step "merge"
python merge_ferplus.py --ferplus-dir "$ROOT/FERPlus/data" --rafdb-dir "$ROOT" \
    2>&1 | tee "$RESULTS/logs/merge.log"

step "train generic model"
if [ -f "$CKPT/history.json" ]; then
    echo "already trained ($CKPT/history.json exists) — skipping"
else
    (cd training && python train.py \
        --epochs 30 --batch-size 256 --num-workers "$(nproc)" \
        --face-crop --self-oversample 20 --mixup-alpha 0.2 --tta \
        --webcam-aug --class-weights sqrt --select-metric macro_f1 \
        --out-dir "$CKPT" --resume) 2>&1 | tee -a "$RESULTS/logs/train.log"
fi
cp "$CKPT/best.pt" "$CKPT/history.json" "$RESULTS/"

step "fine-tune per user"
for u in user1 user2 user3 user4 user5 user6; do
    if [ -f "$RESULTS/personalized_${u}_report.json" ]; then echo "$u done — skipping"; continue; fi
    (cd training && python finetune.py --target "$u" --epochs 5 --lr 1e-4 \
        --ckpt "$CKPT/best.pt" \
        --out "$ROOT/training/checkpoints/ft_$u") 2>&1 | tee "$RESULTS/logs/finetune_$u.log" | tail -6
    cp "training/checkpoints/ft_$u/personalized.pt" "$RESULTS/personalized_$u.pt"
    cp "training/checkpoints/ft_$u/personalized_report.json" "$RESULTS/personalized_${u}_report.json"
done

step "done"
ls -la "$RESULTS" | tee "$RESULTS/logs/done.txt"
