"""bge-m3 dense embeddings without sentence-transformers: XLM-R encoder + CLS pooling + L2 norm."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import List, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .paths import BASE_MODEL

PAD_ID = 1  # XLM-R <pad>


def load_tokenizer(name_or_path: str = BASE_MODEL):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(name_or_path))


def load_encoder(name_or_path: str = BASE_MODEL, device: str = "cuda"):
    """fp32 XLMRobertaModel (Kepler has no usable fp16/bf16 path)."""
    from transformers import AutoModel
    model = AutoModel.from_pretrained(str(name_or_path), add_pooling_layer=False)
    return model.to(device).float()


def embed(model, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """CLS pooling + L2 normalisation (what bge-m3's 1_Pooling + 2_Normalize do)."""
    out = model(input_ids=input_ids, attention_mask=attention_mask)
    return F.normalize(out[0][:, 0], dim=-1)


def pad_batch(seqs: Sequence[np.ndarray], device) -> tuple:
    n = max(len(s) for s in seqs)
    ids = np.full((len(seqs), n), PAD_ID, dtype=np.int64)
    mask = np.zeros((len(seqs), n), dtype=np.int64)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = s
        mask[i, : len(s)] = 1
    return torch.from_numpy(ids).to(device), torch.from_numpy(mask).to(device)


@torch.no_grad()
def encode_ids(model, seqs: Sequence[np.ndarray], batch_size: int = 32, device: str = "cuda",
               progress: bool = True) -> np.ndarray:
    """Encode pre-tokenized sequences, longest first (less padding), and restore the order."""
    was_training = model.training
    model.eval()
    order = np.argsort([-len(s) for s in seqs], kind="stable")
    out = np.zeros((len(seqs), model.config.hidden_size), dtype=np.float32)
    it = range(0, len(seqs), batch_size)
    if progress:
        from tqdm import tqdm
        it = tqdm(it, desc="encode", mininterval=10)
    for i in it:
        idx = order[i:i + batch_size]
        ids, mask = pad_batch([seqs[j] for j in idx], device)
        out[idx] = embed(model, ids, mask).float().cpu().numpy()
    if was_training:
        model.train()
    return out


def tokenize(tokenizer, texts: List[str], max_length: int) -> List[np.ndarray]:
    enc = tokenizer(list(texts), truncation=True, max_length=max_length, add_special_tokens=True)
    return [np.asarray(x, dtype=np.int32) for x in enc["input_ids"]]


def encode_texts(model, tokenizer, texts: List[str], max_length: int = 512, batch_size: int = 16,
                 device: str = "cuda", progress: bool = True) -> np.ndarray:
    return encode_ids(model, tokenize(tokenizer, texts, max_length), batch_size, device, progress)


# --------------------------------------------------------------------------
# Export in sentence-transformers folder layout (loadable with SentenceTransformer(path))
# --------------------------------------------------------------------------

def save_sentence_transformer(model, tokenizer, out_dir: Path, max_seq_length: int = 8192) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    (out_dir / "modules.json").write_text(json.dumps([
        {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
        {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
        {"idx": 2, "name": "2", "path": "2_Normalize", "type": "sentence_transformers.models.Normalize"},
    ], indent=2))
    (out_dir / "sentence_bert_config.json").write_text(json.dumps({"max_seq_length": max_seq_length,
                                                                   "do_lower_case": False}, indent=2))
    (out_dir / "1_Pooling").mkdir(exist_ok=True)
    (out_dir / "1_Pooling" / "config.json").write_text(json.dumps({
        "word_embedding_dimension": model.config.hidden_size,
        "pooling_mode_cls_token": True, "pooling_mode_mean_tokens": False, "pooling_mode_max_tokens": False,
        "pooling_mode_mean_sqrt_len_tokens": False}, indent=2))
    (out_dir / "2_Normalize").mkdir(exist_ok=True)


def copy_if_exists(src: Path, dst: Path) -> None:
    if src.exists():
        shutil.copy2(src, dst)
