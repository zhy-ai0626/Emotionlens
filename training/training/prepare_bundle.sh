#!/bin/bash
# Bundle EmotionLens training + shared modules into /tmp/model-bundle.tar.gz
# so unpacking at /content/ on Colab gives the exact layout colab_run.sh expects.
set -euo pipefail

TRAINING_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO_ROOT="$(cd "$TRAINING_ROOT/.." && pwd)"
OUT="${1:-/tmp/model-bundle.tar.gz}"
STAGING="$(mktemp -d)"
trap 'rm -rf "$STAGING"' EXIT

mkdir -p "$STAGING/backend/assets"

# Shared modules & YuNet ONNX
cp -R "$REPO_ROOT/shared" "$STAGING/shared"
cp "$REPO_ROOT/backend/assets/face_detection_yunet.onnx" "$STAGING/backend/assets/"

# Training scripts, configs, and raw self-captured images
cp "$TRAINING_ROOT/colab_run.sh" "$STAGING/"
cp "$TRAINING_ROOT/merge_ferplus.py" "$STAGING/"
cp "$TRAINING_ROOT/loso_folds.py" "$STAGING/"
cp "$TRAINING_ROOT/prelabels.csv" "$STAGING/"
cp "$TRAINING_ROOT/self_subject_split.json" "$STAGING/"
cp -R "$TRAINING_ROOT/raw" "$STAGING/raw"
cp -R "$TRAINING_ROOT/training" "$STAGING/training"

if [ -d "$TRAINING_ROOT/FERPlus/data/FER2013Train" ]; then
    cp -R "$TRAINING_ROOT/FERPlus" "$STAGING/FERPlus"
    MODE="full"
else
    MODE="colab-download"
fi

echo "→ bundling from $REPO_ROOT (mode=$MODE)"
COPYFILE_DISABLE=1 tar \
    --exclude='**/__pycache__' \
    --exclude='**/.DS_Store' \
    --exclude='**/._*' \
    --exclude='**/checkpoints' \
    --exclude='FERPlus/.git' \
    --exclude='dataset' \
    -C "$STAGING" -czf "$OUT" .

echo "✓ wrote $OUT  (mode=$MODE)"
ls -lh "$OUT"
echo ""
echo "Next: upload $OUT to Google Drive root, open colab_train.ipynb in Colab. It runs:"
echo "    !bash /content/colab_run.sh"
