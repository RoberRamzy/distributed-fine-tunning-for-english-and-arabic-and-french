#!/usr/bin/env bash
# MASTER: download bge-m3 + all datasets, build raw pairs and held-out sets, tokenize everything once.
#   bash scripts/01_prepare_data.sh            (full path, ~30-60 min, network bound)
#   bash scripts/01_prepare_data.sh --fast     (reuse laptop data staged in $SHARED_ROOT/laptop_data;
#                                               skips 02_encode_filter.sh entirely)
source "$(dirname "$0")/lib.sh"
master_py -c "from dft.paths import ensure_dirs; ensure_dirs()"
echo "== bge-m3 -> $HF_HOME"
master_py -c "from huggingface_hub import snapshot_download; print(snapshot_download('BAAI/bge-m3', allow_patterns=['*.json','sentencepiece.bpe.model','pytorch_model.bin','1_Pooling/*'], ignore_patterns=['onnx/*','imgs/*']))"
if [ "${1:-}" = "--fast" ]; then
  master_py -m dft.import_laptop --src "$SHARED_ROOT/laptop_data"
  master_py -c "from dft.data_prep import download_ntrex; download_ntrex()"
  echo "fast path ready: go to 03_bench.sh"
else
  master_py -m dft.data_prep
  master_py -m dft.tokenize_all
  echo "next: 02_encode_filter.sh"
fi
