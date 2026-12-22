#!/bin/bash
# Full v4/v5 training & optional 6-fold LOSO pipeline for Google Colab.
# Run from the unpacked bundle root (/content):
#     bash /content/colab_run.sh
set -euo pipefail

export TQDM_DISABLE=1 PYTHONUNBUFFERED=1
ROOT=/content
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

RUN_TAG=${RUN_TAG:-v5_b0}
BACKBONE=${BACKBONE:-timm:tf_efficientnet_b0.ns_jft_in1k}
INIT_EMOTIEFF=${INIT_EMOTIEFF-enet_b0_8_best_vgaf}
IMG_SIZE=${IMG_SIZE:-224}
DETECTOR=${DETECTOR:-yunet}
USE_AFFECTNET=${USE_AFFECTNET:-1}
RUN_LOSO=${RUN_LOSO:-0}
BATCH_SIZE=${BATCH_SIZE:-64}
EPOCHS=${EPOCHS:-15}
LR=${LR:-1e-4}
BACKBONE_LR_MULT=${BACKBONE_LR_MULT:-0.15}
WARMUP_EPOCHS=${WARMUP_EPOCHS:-1}
LOGIT_ADJUST_TAU=${LOGIT_ADJUST_TAU:-0.3}
CALIB_MODE=${CALIB_MODE:-temp}
SELF_SELECT_WEIGHT=${SELF_SELECT_WEIGHT:-0.2}
PATIENCE=${PATIENCE:-5}
WEIGHT_DECAY=${WEIGHT_DECAY:-1e-4}
DROP_PATH_RATE=${DROP_PATH_RATE:-0.0}
GRAD_CLIP=${GRAD_CLIP:-1.0}
EMA_DECAY=${EMA_DECAY:-0.999}
TEACHER_CKPTS=${TEACHER_CKPTS:-}
TEACHER_WEIGHTS=${TEACHER_WEIGHTS:-}
KD_ALPHA=${KD_ALPHA:-0.5}
KD_TEMP=${KD_TEMP:-2.5}
EXTRA_DIR=${EXTRA_DIR:-}

if [ "$USE_AFFECTNET" = "1" ] && [ -z "$EXTRA_DIR" ]; then
    EXTRA_DIR="$ROOT/AffectNet"
fi

RESULTS=${RESULTS:-/content/drive/MyDrive/emotionlens_train/results_${RUN_TAG}}
CKPT="$RESULTS/ckpt"
mkdir -p "$RESULTS/logs" "$CKPT"
cd "$ROOT"

FACE_DIR="raw_face_align"
if [ "$DETECTOR" = "mtcnn" ]; then
    FACE_DIR="raw_face"
fi

step() { echo; echo "=== $(date +%H:%M:%S) $1 ==="; }

step "install"
pip -q install datasets imagehash timm 2>&1 | tail -2
python -c "import cv2; assert hasattr(cv2, 'FaceDetectorYN')" 2>/dev/null || pip -q install opencv-python-headless 2>&1 | tail -2
if [ "$DETECTOR" = "mtcnn" ]; then
    pip -q install --no-deps facenet-pytorch 2>&1 | tail -2
fi
nvidia-smi --query-gpu=name,memory.total --format=csv | tee "$RESULTS/logs/gpu.txt"

step "prepare + audit public data"
NEED_PREPARE=0
if [ ! -f "$ROOT/audit_report.json" ] || [ ! -d "$ROOT/FERPlus/data" ] || [ ! -d "$ROOT/DATASET" ]; then
    NEED_PREPARE=1
fi
if [ "$USE_AFFECTNET" = "1" ] && [ ! -d "$ROOT/AffectNet/train" ]; then
    NEED_PREPARE=1
fi
if [ "$NEED_PREPARE" = "0" ]; then
    echo "public data already prepared — skipping download"
else
    PREP_ARGS=(--out "$ROOT")
    if [ "$USE_AFFECTNET" != "1" ]; then
        PREP_ARGS+=(--skip-affectnet)
    fi
    python training/prepare_data.py "${PREP_ARGS[@]}" 2>&1 | tee "$RESULTS/logs/prepare.log"
fi
cp "$ROOT/audit_report.json" "$RESULTS/"

step "align/crop self-captured faces ($DETECTOR -> $FACE_DIR)"
(cd training && python face_crop.py --detector "$DETECTOR") 2>&1 | tee "$RESULTS/logs/face_crop.log"
cp "$ROOT/$FACE_DIR/crop_manifest.json" "$RESULTS/"

step "merge (soft labels)"
MERGE_ARGS=(--ferplus-dir "$ROOT/FERPlus/data" --rafdb-dir "$ROOT")
if [ -n "$EXTRA_DIR" ] && [ -d "$EXTRA_DIR" ]; then
    MERGE_ARGS+=(--extra-dir "$EXTRA_DIR")
fi
python merge_ferplus.py "${MERGE_ARGS[@]}" 2>&1 | tee "$RESULTS/logs/merge.log"

EXTRA_TRAIN_ARGS=()
if [ -n "$INIT_EMOTIEFF" ]; then
    EXTRA_TRAIN_ARGS+=(--init-emotieff "$INIT_EMOTIEFF")
fi
if [ -n "$TEACHER_CKPTS" ]; then
    read -ra _TEACHER_ARR <<< "$TEACHER_CKPTS"
    EXTRA_TRAIN_ARGS+=(--teacher-ckpts "${_TEACHER_ARR[@]}" --kd-alpha "$KD_ALPHA" --kd-temp "$KD_TEMP")
    if [ -n "$TEACHER_WEIGHTS" ]; then
        EXTRA_TRAIN_ARGS+=(--teacher-weights "$TEACHER_WEIGHTS")
    fi
fi

step "train generic $RUN_TAG model ($BACKBONE @ ${IMG_SIZE}px)"
if [ -f "$CKPT/history.json" ]; then
    echo "already trained ($CKPT/history.json exists) — skipping"
else
    (cd training && python train.py \
        --backbone "$BACKBONE" --img-size "$IMG_SIZE" \
        --epochs "$EPOCHS" --batch-size "$BATCH_SIZE" --num-workers "$(nproc)" \
        --lr "$LR" --backbone-lr-mult "$BACKBONE_LR_MULT" --warmup-epochs "$WARMUP_EPOCHS" \
        --weight-decay "$WEIGHT_DECAY" --drop-path-rate "$DROP_PATH_RATE" \
        --grad-clip "$GRAD_CLIP" --patience "$PATIENCE" --face-dir "$FACE_DIR" \
        --self-oversample 4 --mixup-alpha 0.2 --label-smoothing 0.05 \
        --logit-adjust-tau "$LOGIT_ADJUST_TAU" --class-weights none --eac-weight 0.5 \
        --ema-decay "$EMA_DECAY" --calib-mode "$CALIB_MODE" \
        --self-select-weight "$SELF_SELECT_WEIGHT" \
        --webcam-aug --select-metric macro_f1 --tta \
        "${EXTRA_TRAIN_ARGS[@]}" \
        --out-dir "$CKPT" --resume) 2>&1 | tee -a "$RESULTS/logs/train.log"
fi
cp "$CKPT/best.pt" "$CKPT/history.json" "$RESULTS/"

step "fine-tune per user"
for u in user1 user2 user3 user4 user5 user6; do
    if [ -f "$RESULTS/personalized_${u}_report.json" ]; then echo "$u done — skipping"; continue; fi
    (cd training && python finetune.py --target "$u" --epochs 5 --lr 1e-4 \
        --l2sp 0.01 --face-dir "$FACE_DIR" \
        --ckpt "$CKPT/best.pt" \
        --out "$ROOT/training/checkpoints/ft_$u") 2>&1 | tee "$RESULTS/logs/finetune_$u.log" | tail -6
    cp "training/checkpoints/ft_$u/personalized.pt" "$RESULTS/personalized_$u.pt"
    cp "training/checkpoints/ft_$u/personalized_report.json" "$RESULTS/personalized_${u}_report.json"
done

if [ "$RUN_LOSO" = "1" ]; then
    step "6-fold LOSO cross-validation"
    SUBJECTS=(user1 user2 user3 user4 user5 user6)
    mkdir -p "$RESULTS/loso"
    for i in "${!SUBJECTS[@]}"; do
        TEST_U="${SUBJECTS[$i]}"
        VAL_U="${SUBJECTS[$(((i + 1) % ${#SUBJECTS[@]}))]}"
        FOLD_DIR="$RESULTS/loso/fold_${TEST_U}"
        if [ -f "$FOLD_DIR/history.json" ]; then
            echo "LOSO fold $TEST_U done — skipping"
            continue
        fi
        DS_DIR="$ROOT/dataset_loso_${TEST_U}"
        python merge_ferplus.py "${MERGE_ARGS[@]}" \
            --val-subject "$VAL_U" --test-subject "$TEST_U" --out-dir "$DS_DIR" \
            > "$RESULTS/logs/merge_loso_${TEST_U}.log" 2>&1
        (cd training && python train.py \
            --data-dir "$DS_DIR" --backbone "$BACKBONE" --img-size "$IMG_SIZE" \
            --epochs "$EPOCHS" --batch-size "$BATCH_SIZE" --num-workers "$(nproc)" \
            --lr "$LR" --backbone-lr-mult "$BACKBONE_LR_MULT" --warmup-epochs "$WARMUP_EPOCHS" \
            --weight-decay "$WEIGHT_DECAY" --drop-path-rate "$DROP_PATH_RATE" \
            --grad-clip "$GRAD_CLIP" --patience "$PATIENCE" --face-dir "$FACE_DIR" \
            --self-oversample 4 --mixup-alpha 0.2 --label-smoothing 0.05 \
            --logit-adjust-tau "$LOGIT_ADJUST_TAU" --class-weights none --eac-weight 0.5 \
            --ema-decay "$EMA_DECAY" --calib-mode "$CALIB_MODE" \
            --self-select-weight "$SELF_SELECT_WEIGHT" \
            --webcam-aug --select-metric macro_f1 --tta \
            "${EXTRA_TRAIN_ARGS[@]}" \
            --out-dir "$FOLD_DIR" --resume) 2>&1 | tee -a "$RESULTS/logs/loso_${TEST_U}.log" | tail -10
    done
fi

step "done"
ls -la "$RESULTS" | tee "$RESULTS/logs/done.txt"
