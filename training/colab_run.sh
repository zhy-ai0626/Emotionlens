#!/bin/bash
# Full v4/v5 training & optional leave-one-subject-out (LOSO) pipeline for Google Colab.
# Run from the unpacked bundle root (/content):
#     bash /content/colab_run.sh
#
# LOSO only, with the v4 recipe (about 1.5 h per fold on a T4; finished folds
# are skipped and an interrupted one resumes, so just run it again):
#     LOSO_ONLY=1 RUN_TAG=loso_v4 USE_AFFECTNET=0 EPOCHS=18 PATIENCE=6 GRAD_CLIP=0 \
#         bash /content/colab_run.sh
# With new people or labels use a new RUN_TAG; loso_v4 is the run with six people.
# The people come from prelabels.csv and the validation person of each fold from
# the fixed rule in loso_folds.py. To split the work over two sessions give BOTH
# a list, without overlap:
# LOSO_SUBJECTS="user1 user2 user3" and LOSO_SUBJECTS="user4 user5 user6".
set -euo pipefail

export TQDM_DISABLE=1 PYTHONUNBUFFERED=1
ROOT=${ROOT:-/content}
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

RUN_TAG=${RUN_TAG:-v5_b0}
BACKBONE=${BACKBONE:-timm:tf_efficientnet_b0.ns_jft_in1k}
# These weights only fit this B0; other backbones start from ImageNet unless
# INIT_EMOTIEFF names a checkpoint of the same architecture.
if [ "$BACKBONE" = "timm:tf_efficientnet_b0.ns_jft_in1k" ]; then
    INIT_EMOTIEFF=${INIT_EMOTIEFF-enet_b0_8_best_vgaf}
else
    INIT_EMOTIEFF=${INIT_EMOTIEFF-}
fi
IMG_SIZE=${IMG_SIZE:-224}
DETECTOR=${DETECTOR:-yunet}
USE_AFFECTNET=${USE_AFFECTNET:-1}
LOSO_ONLY=${LOSO_ONLY:-0}          # 1 = skip the generic and personalized models
RUN_LOSO=${RUN_LOSO:-$LOSO_ONLY}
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
if [ "$RUN_LOSO" = "1" ] && [ -n "$TEACHER_CKPTS" ]; then
    echo "LOSO cannot use TEACHER_CKPTS: the teachers were trained on the people a fold tests." >&2
    exit 1
fi
mkdir -p "$RESULTS/logs"
cd "$ROOT"
PEOPLE=$(python loso_folds.py people)
LOSO_SUBJECTS=${LOSO_SUBJECTS:-$PEOPLE}
if [ "$RUN_LOSO" = "1" ]; then
    # Locks who validates whom before anything is trained.
    python loso_folds.py plan "$RESULTS/loso"
fi

FACE_DIR="raw_face_align"
if [ "$DETECTOR" = "mtcnn" ]; then
    FACE_DIR="raw_face"
fi

step() { echo; echo "=== $(date +%H:%M:%S) $1 ==="; }

step "install"
WORKERS=$(nproc 2>/dev/null || echo 2)
if [ "${SKIP_INSTALL:-0}" != "1" ]; then
pip -q install datasets imagehash timm 2>&1 | tail -2
python -c "import cv2; assert hasattr(cv2, 'FaceDetectorYN')" 2>/dev/null || pip -q install opencv-python-headless 2>&1 | tail -2
if [ "$DETECTOR" = "mtcnn" ]; then
    pip -q install --no-deps facenet-pytorch 2>&1 | tail -2
fi
fi
(nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || echo "no GPU") | tee "$RESULTS/logs/gpu.txt"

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

MERGE_ARGS=(--ferplus-dir "$ROOT/FERPlus/data" --rafdb-dir "$ROOT")
if [ -n "$EXTRA_DIR" ] && [ -d "$EXTRA_DIR" ]; then
    MERGE_ARGS+=(--extra-dir "$EXTRA_DIR")
fi

TRAIN_ARGS=(
    --backbone "$BACKBONE" --img-size "$IMG_SIZE"
    --epochs "$EPOCHS" --batch-size "$BATCH_SIZE" --num-workers "$WORKERS"
    --lr "$LR" --backbone-lr-mult "$BACKBONE_LR_MULT" --warmup-epochs "$WARMUP_EPOCHS"
    --weight-decay "$WEIGHT_DECAY" --drop-path-rate "$DROP_PATH_RATE"
    --grad-clip "$GRAD_CLIP" --patience "$PATIENCE" --face-dir "$FACE_DIR"
    --self-oversample 4 --mixup-alpha 0.2 --label-smoothing 0.05
    --logit-adjust-tau "$LOGIT_ADJUST_TAU" --class-weights none --eac-weight 0.5
    --ema-decay "$EMA_DECAY" --calib-mode "$CALIB_MODE"
    --self-select-weight "$SELF_SELECT_WEIGHT"
    --webcam-aug --select-metric macro_f1 --tta --resume
)
if [ -n "$INIT_EMOTIEFF" ]; then
    TRAIN_ARGS+=(--init-emotieff "$INIT_EMOTIEFF")
fi
if [ -n "$TEACHER_CKPTS" ]; then
    read -ra _TEACHER_ARR <<< "$TEACHER_CKPTS"
    TRAIN_ARGS+=(--teacher-ckpts "${_TEACHER_ARR[@]}" --kd-alpha "$KD_ALPHA" --kd-temp "$KD_TEMP")
    if [ -n "$TEACHER_WEIGHTS" ]; then
        TRAIN_ARGS+=(--teacher-weights "$TEACHER_WEIGHTS")
    fi
fi

if [ "$LOSO_ONLY" != "1" ]; then
    mkdir -p "$CKPT"
    step "merge (soft labels)"
    python merge_ferplus.py "${MERGE_ARGS[@]}" 2>&1 | tee "$RESULTS/logs/merge.log"

    step "train generic $RUN_TAG model ($BACKBONE @ ${IMG_SIZE}px)"
    if [ -f "$CKPT/history.json" ]; then
        echo "already trained ($CKPT/history.json exists) — skipping"
    else
        (cd training && python train.py "${TRAIN_ARGS[@]}" --out-dir "$CKPT") 2>&1 | tee -a "$RESULTS/logs/train.log"
    fi
    cp "$CKPT/best.pt" "$CKPT/history.json" "$RESULTS/"

    step "fine-tune per user"
    for u in $PEOPLE; do
        if [ -f "$RESULTS/personalized_${u}_report.json" ]; then echo "$u done — skipping"; continue; fi
        (cd training && python finetune.py --target "$u" --epochs 5 --lr 1e-4 \
            --l2sp 0.01 --face-dir "$FACE_DIR" \
            --ckpt "$CKPT/best.pt" \
            --out "$ROOT/training/checkpoints/ft_$u") 2>&1 | tee "$RESULTS/logs/finetune_$u.log" | tail -6
        cp "training/checkpoints/ft_$u/personalized.pt" "$RESULTS/personalized_$u.pt"
        cp "training/checkpoints/ft_$u/personalized_report.json" "$RESULTS/personalized_${u}_report.json"
    done
fi

# A fold counts as done only if its model loads, is calibrated and belongs to
# its history.json; Drive uploads the files one by one.
fold_done() {
    [ -f "$1/history.json" ] && python - "$1" <<'PY'
import json, sys, torch
d = sys.argv[1]
try:
    h = json.load(open(f"{d}/history.json"))
    c = torch.load(f"{d}/best.pt", map_location="cpu", weights_only=True)
    ok = bool(c.get("calibration")) and c["epoch"] == h["best_epoch"] and c["self_subjects"] == h["self_subjects"]
except Exception as e:
    print(f"{d}: {type(e).__name__}: {e}")
    ok = False
sys.exit(0 if ok else 1)
PY
}

if [ "$RUN_LOSO" = "1" ]; then
    step "LOSO cross-validation: $LOSO_SUBJECTS"
    for TEST_U in $LOSO_SUBJECTS; do
        VAL_U=$(python loso_folds.py val "$TEST_U")
        FOLD_DIR="$RESULTS/loso/fold_${TEST_U}"
        if fold_done "$FOLD_DIR"; then
            echo "LOSO fold $TEST_U done — skipping"
            continue
        fi
        mkdir -p "$FOLD_DIR"
        step "fold $TEST_U (val $VAL_U)"
        DS_DIR="$ROOT/dataset_loso_${TEST_U}"
        python merge_ferplus.py "${MERGE_ARGS[@]}" \
            --val-subject "$VAL_U" --test-subject "$TEST_U" --out-dir "$DS_DIR" \
            2>&1 | tee "$RESULTS/logs/merge_loso_${TEST_U}.log" | grep --line-buffered "subject split"
        (cd training && python train.py --data-dir "$DS_DIR" "${TRAIN_ARGS[@]}" --out-dir "$FOLD_DIR") \
            2>&1 | tee -a "$RESULTS/logs/loso_${TEST_U}.log" | grep --line-buffered -E "self-captured people|^epoch +[0-9]+/|resume|early stopping|Error|calibration"
        fold_done "$FOLD_DIR" || { echo "fold $TEST_U did not finish properly" >&2; exit 1; }
    done
fi

step "done"
ls -la "$RESULTS" | tee "$RESULTS/logs/done.txt"
