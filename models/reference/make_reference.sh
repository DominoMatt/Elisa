#!/bin/sh
# Serial driver for make_reference.py. One model per process, one after another.
# Never run two copies of this at once (4 GB RAM machine).
# Usage: sh models/reference/make_reference.sh
set -eu

HERE=$(cd "$(dirname "$0")" && pwd)
PYTHON="$HOME/.cache/elisa-reference-venv/bin/python"

# /tmp is a RAM disk here, so keep temp files and caches on disk.
export TMPDIR="$HOME/.cache/elisa-reference-tmp"
export HF_HOME="$HOME/.cache/elisa-reference-hf"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2
mkdir -p "$TMPDIR" "$HF_HOME"

LOCK_DIRECTORY="$TMPDIR/make_reference.lock"
if ! mkdir "$LOCK_DIRECTORY" 2>/dev/null; then
    echo "another make_reference run seems active (lock $LOCK_DIRECTORY); stopping"
    exit 3
fi
trap 'rmdir "$LOCK_DIRECTORY"' EXIT

rm -f "$HERE/run_log.txt"
for step in sentences tensors tokens minilm e5 distilbert; do
    echo "=== step: $step"
    "$PYTHON" "$HERE/make_reference.py" "$step"
done
ls -l "$HERE"
