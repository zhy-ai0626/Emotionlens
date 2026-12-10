#!/bin/bash
# Bundle the project into /tmp/model-bundle.tar.gz for upload to Google Drive.
# Run from anywhere; this script cd's to the project root automatically.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

OUT="/tmp/model-bundle.tar.gz"

if [ -d "FERPlus/data/FER2013Train" ]; then
    MODE="full"
    EXTRA="merge_ferplus.py FERPlus/"
else
    MODE="self-only"
    EXTRA="merge_ferplus.py"
    echo "ℹ FERPlus/data not found — packing self-only bundle." >&2
    echo "  On Colab, change cell 5 to: python train.py --self-only" >&2
    echo "  To enable FERPlus later, see training/README.md route A." >&2
fi

echo "→ bundling from $ROOT (mode=$MODE)"
COPYFILE_DISABLE=1 tar --exclude='**/__pycache__' \
    --exclude='**/.DS_Store' \
    --exclude='**/._*' \
    --exclude='**/checkpoints' \
    --exclude='FERPlus/.git' \
    --exclude='dataset' \
    -czf "$OUT" \
    raw/ prelabels.csv self_subject_split.json training/ $EXTRA

echo "✓ wrote $OUT  (mode=$MODE)"
ls -lh "$OUT"
echo ""
echo "next: upload $OUT to Google Drive root, then open training/colab.ipynb in Colab."
if [ "$MODE" = "self-only" ]; then
    echo "⚠ self-only mode: in Colab, skip cell 4 (merge) and run cell 5 as:"
    echo "    !cd /content/training && python train.py --self-only"
fi
