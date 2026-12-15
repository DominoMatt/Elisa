#!/bin/sh
# Download the three pretrained encoder models used by the later layers.
#
# Each model is pinned to an exact Hugging Face commit, so the files never
# change under us. After downloading, every file is checked against
# checksums.sha256 (when that file exists).
#
# Usage: sh models/fetch_models.sh      (from anywhere; files land next to this script)

set -eu

MODELS_DIRECTORY=$(cd "$(dirname "$0")" && pwd)
HUGGING_FACE_URL="https://huggingface.co"

# Files every model needs: weights, architecture settings, and the WordPiece vocabulary.
COMMON_FILES="config.json model.safetensors vocab.txt tokenizer.json tokenizer_config.json special_tokens_map.json"

# Extra files that describe sentence-transformers pooling.
SENTENCE_FILES="modules.json sentence_bert_config.json 1_Pooling/config.json"

fetch_model() {
    local_name=$1
    repository=$2
    pinned_commit=$3
    file_list=$4

    echo "== $repository ($pinned_commit) -> models/$local_name"
    for file_name in $file_list; do
        destination="$MODELS_DIRECTORY/$local_name/$file_name"
        if [ -s "$destination" ]; then
            echo "   have  $file_name"
            continue
        fi
        mkdir -p "$(dirname "$destination")"
        echo "   fetch $file_name"
        curl --fail --location --silent --show-error \
            --output "$destination.part" \
            "$HUGGING_FACE_URL/$repository/resolve/$pinned_commit/$file_name"
        mv "$destination.part" "$destination"
    done
}

fetch_model minilm-l6-v2 \
    sentence-transformers/all-MiniLM-L6-v2 \
    1110a243fdf4706b3f48f1d95db1a4f5529b4d41 \
    "$COMMON_FILES $SENTENCE_FILES"

fetch_model e5-small-v2 \
    intfloat/e5-small-v2 \
    ffb93f3bd4047442299a41ebb6fa998a38507c52 \
    "$COMMON_FILES $SENTENCE_FILES"

# DistilBERT has no special_tokens_map.json or pooling files.
fetch_model distilbert-base-uncased \
    distilbert/distilbert-base-uncased \
    12040accade4e8a0f71eabdb258fecc2e7e948be \
    "config.json model.safetensors vocab.txt tokenizer.json tokenizer_config.json LICENSE"

# modules.json lists a 2_Normalize step whose folder has no files on the Hub.
# sentence-transformers wants the (empty) folder to exist, so make it.
mkdir -p "$MODELS_DIRECTORY/minilm-l6-v2/2_Normalize" "$MODELS_DIRECTORY/e5-small-v2/2_Normalize"

CHECKSUM_FILE="$MODELS_DIRECTORY/checksums.sha256"
if [ -f "$CHECKSUM_FILE" ]; then
    echo "== checking files against checksums.sha256"
    (cd "$MODELS_DIRECTORY" && sha256sum --check --quiet checksums.sha256)
    echo "   all files match"
else
    echo "== no checksums.sha256 yet; skipping the check"
fi
