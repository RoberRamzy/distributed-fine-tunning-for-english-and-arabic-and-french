#!/usr/bin/env bash
# Run ON THE LAPTOP (where "paper verify" lives). Copies evaluation data, the old LoRA adapter and
# (with --with-train-data) the already-built training data to the master's share.
#   bash scripts/stage_from_laptop.sh user@MASTER_IP:/srv/ft [--with-train-data]
set -euo pipefail
DEST=${1:?usage: stage_from_laptop.sh user@host:/srv/ft [--with-train-data]}
PV="$(cd "$(dirname "$0")/../.." && pwd)"        # .../paper verify
OLD="$PV/test embedding/bge-m3-egyptian-ar-en-lora-v2-colab-20261004T152728Z-1-001/bge-m3-egyptian-ar-en-lora-v2-colab"
STAGE=$(mktemp -d)
mkdir -p "$STAGE/eval_data/corpora" "$STAGE/eval_data/labels" "$STAGE/eval_data/old_lora"
cp "$PV"/corpora/*.parquet "$STAGE/eval_data/corpora/"
cp "$PV/fine tune/labels/"*_labels.csv "$STAGE/eval_data/labels/"
cp "$PV/test embedding/sentences.json" "$STAGE/eval_data/"
cp "$OLD/adapter_config.json" "$OLD/adapter_model.safetensors" "$STAGE/eval_data/old_lora/"
if [ "${2:-}" = "--with-train-data" ]; then
  mkdir -p "$STAGE/laptop_data"
  for f in train.parquet teacher_en.npy dev_news.jsonl test_news.jsonl test_egyptian.jsonl stats.json; do
    cp "$PV/fine tune/data/$f" "$STAGE/laptop_data/"
  done
fi
rsync -av --progress "$STAGE/" "$DEST/"
rm -rf "$STAGE"
echo "staged to $DEST"
