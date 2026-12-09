#!/usr/bin/env bash
# MASTER: download bge-m3, the training corpora and the evaluation data; build raw pairs and
# held-out sets; tokenize everything once.  ~30-60 min, network bound.
source "$(dirname "$0")/lib.sh"
master_py -c "from dft.paths import ensure_dirs; ensure_dirs()"
echo "== bge-m3 -> $HF_HOME"
master_py -c "from huggingface_hub import snapshot_download; print(snapshot_download('BAAI/bge-m3', allow_patterns=['*.json','sentencepiece.bpe.model','pytorch_model.bin','1_Pooling/*'], ignore_patterns=['onnx/*','imgs/*']))"
master_py -m dft.data_prep
master_py -m dft.tokenize_all
master_py -m dft.eval_assets
echo "next: bash scripts/02_encode_filter.sh"
