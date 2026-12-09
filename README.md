# Distributed fine-tuning of BAAI/bge-m3 for Arabic / English / French alignment

LoRA fine-tuning of [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) so that Arabic, English and French texts with the same meaning get close embeddings. The goal is better cross-lingual retrieval over news chunks (finance, sports, art, politics, economy, …). Training is distributed over a small cluster of older machines:

| Node | Hardware | Role |
|---|---|---|
| Master | i5 8th gen, 16 GB RAM, **no GPU** | NFS share, rendezvous store (TCPStore), data download and prep, tokenization, LoRA merge, report |
| Worker 0 / 1 | dual-core Xeon (Sandy Bridge), 64 GB RAM, **Quadro K5000 (4 GB, sm_30)** | GPU work: base embeddings, label building, distributed training, evaluation |

Workers run **PyTorch 1.12.1 built from source, CUDA 10.2, driver 470**. All three PCs are on the same VLAN.

## Design choices for this hardware

| Choice | Why |
|---|---|
| plain torch: `dft/lora.py`, `dft/gradcache.py`, `dft/train.py` (no sentence-transformers / peft / HF Trainer) | current versions of those libraries need torch ≥ 2 |
| **fp32**, 2 GPUs × 128 pairs = **global batch 256**, mini-batch 8 with gradient caching | Kepler has no bf16 or fast fp16; 4 GB VRAM |
| embeddings are **all-gathered**, so every pair is contrasted with the full global batch of 256 | more in-batch negatives give better alignment |
| **tokenized once on the master** (`tokens/`) | dual-core worker CPUs |
| **gloo** backend, only LoRA gradients synced (~56 MB/step) | NCCL support on sm_30 is uncertain; 1 GbE is enough |

**Loss:** symmetric InfoNCE over the global batch (scale 20), plus cosine distillation toward the frozen base model's English embedding (weight 1.0). The distillation term keeps the English embedding space stable. `tests/test_equivalence.py` checks that the distributed gradient equals the single-process full-batch gradient.

**LoRA:** r = 32, α = 64, on `query, key, value, dense` in all 24 layers (14.2 M trainable parameters).

**Schedule:** lr 2e-4, cosine schedule with 5% warmup, max length 256 tokens.

## Directory

```
cluster.env.example   → copy to cluster.env and edit (IPs, user, paths, network interface)
configs/              default.json (full run), smoke.json (8 quick steps)
setup/                master_setup.sh, worker_setup.sh, requirements-*.txt, check_env.py
scripts/              01…06 pipeline steps, status.sh, stop.sh, rendezvous_server.py, lib.sh
dft/                  the python package (all logic)
assets/sentences.json 10 paragraphs × ar/en/fr for a quick similarity check
tests/                test_equivalence.py (CPU, seconds)
```

Everything the jobs read and write lives on the NFS share `$SHARED_ROOT` (default `/srv/ft`), which is mounted at the **same path** on every node:

```
/srv/ft/code         this repository    /srv/ft/hf_cache     bge-m3 + NLLB (downloaded once)
/srv/ft/data         training data      /srv/ft/tokens       pre-tokenized texts
/srv/ft/eval_data    eval sets          /srv/ft/emb_shards   base embeddings (step 02)
/srv/ft/runs/<run>   checkpoints, train_log.jsonl, dev_log.jsonl, lora_final.pt, merged/
/srv/ft/results      evaluation CSVs, charts, REPORT.md      /srv/ft/logs   stdout of every job
```

## Data

All of it is downloaded by the **master** (the only node that needs internet). About 2.5 GB in total.

**Training** (parallel text, every direction between ar / en / fr):

| Dataset (Hugging Face) | Content | Pairs |
|---|---|---|
| `Helsinki-NLP/news_commentary` ar-en, ar-fr, en-fr | paragraph-level news commentary (economy, politics, finance). The **last 10% is held out** for the dev/test sets | 100k |
| `sentence-transformers/parallel-sentences-global-voices` en-ar, en-fr | citizen news, grouped into 1–4 sentence chunks | 44k |
| `sentence-transformers/parallel-sentences-talks` en-ar, en-fr | TED talks: art, science, culture | 30k |
| `Helsinki-NLP/un_pc` ar-en, ar-fr, en-fr (first shard each) | formal MSA: politics, economy | 32k |
| `unicamp-dl/mmarco` (google) en/ar/fr, streamed prefix | query → passage pairs, 75% cross-lingual, so the model stays good at retrieval | 25k |
| `Mo-Abdalkader/Egyptian-Arabic-English-Parallel-Corpus` | Egyptian dialect ↔ English | 12k |

**Filtering:** a pair is kept only if its base-model cosine is ≥ 0.40 (parallel pairs) or ≥ 0.20 (mMARCO). This leaves about 232k pairs. Any pair that contains a held-out test text is removed.

**Teacher vectors:** each side of a pair gets a teacher, the frozen base embedding of its English version.

**Evaluation:**

| Data | Test |
|---|---|
| 2,000 held-out news-commentary paragraphs in ar + en + fr | find the translation among all 2,000 (6 directions); one mixed-language index to measure same-language bias |
| `davidstap/NTREX` (NTREX-128: eng / arb / fra) | news-sentence translation retrieval |
| 2,000 held-out Egyptian ↔ English pairs (the corpus's test split) | dialect translation retrieval |
| `assets/sentences.json` | same-meaning similarity across ar / en / fr |
| UAE legal + travel corpora and Q&A benchmarks from [The Cross-Lingual Cost](https://github.com/chenamiraz/cross-lingual-cost) (Amiraz et al., 2025) | cross-lingual retrieval and monolingual regression guard (Hit@1/5/10, MRR@10), with French queries added. Labels are built by `dft/fix_labels.py`: each answer is translated into the document language with `facebook/nllb-200-distilled-600M`, then matched to a document with char TF-IDF |

## Setup (once)

### 0. On every PC
- One Linux user with the same name everywhere (`SSH_USER`).
- The master can `ssh` to both workers without a password: on the master run `ssh-keygen`, then `ssh-copy-id user@worker`.
- Workers: the NVIDIA 470 driver works (`nvidia-smi`), and your source-built torch imports. Note which `python` has it.

### 1. Master
```bash
git clone https://github.com/RoberRamzy/distributed-fine-tunning-for-english-and-arabic-and-french.git
cd distributed-fine-tunning-for-english-and-arabic-and-french
cp cluster.env.example cluster.env   # edit IPs, SSH_USER, NFS_SUBNET, WORKER_TORCH_PYTHON, GLOO_SOCKET_IFNAME
sudo bash setup/master_setup.sh      # NFS export + copies the repo to /srv/ft/code + Python 3.10 env with torch 1.12.1+cpu
```
The master needs torch **1.12.1** (CPU build) so its TCPStore speaks the same protocol as the workers. The script creates a Python 3.10 env with micromamba, which works even if the OS Python is newer.

### 2. Each worker
```bash
# get the repo + cluster.env onto the worker (git clone or scp), then:
sudo bash setup/worker_setup.sh      # mounts /srv/ft, creates /opt/dft-worker venv on top of the source-built torch
```
The venv uses `--system-site-packages`, so it reuses your torch 1.12.1 build. None of the pinned packages depend on torch, so pip never replaces it. `numpy` is pinned below 2 because torch 1.12 is built against numpy 1.x.

### 3. Check everything (all items must PASS)
```bash
# master
SHARED_ROOT=/srv/ft /opt/dft-master/env/bin/python /srv/ft/code/setup/check_env.py --role master
# each worker (local: GPU kernels on sm_30, bge-m3 + LoRA forward/backward fits in 4 GB)
cd /srv/ft/code && SHARED_ROOT=/srv/ft HF_HOME=/srv/ft/hf_cache /opt/dft-worker/bin/python setup/check_env.py --role worker
# cross-node test: start the store on the master, then run on BOTH workers within a minute
/opt/dft-master/env/bin/python /srv/ft/code/scripts/rendezvous_server.py &          # master
RANK=0 WORLD_SIZE=2 MASTER_ADDR=<master ip> MASTER_PORT=29500 DFT_RUN_ID=chk1 GLOO_SOCKET_IFNAME=<iface> \
  SHARED_ROOT=/srv/ft HF_HOME=/srv/ft/hf_cache /opt/dft-worker/bin/python setup/check_env.py --role worker --dist   # worker 0
#  ... same with RANK=1 on worker 1
python tests/test_equivalence.py     # any node, CPU, a few seconds: LoRA merge + distributed gradient == full batch
```
Run `check_env.py --role worker` after step 01 below, because it needs the bge-m3 download.

## Run

All commands run **on the master** from `/srv/ft/code`. Every long job runs detached on the workers (it survives an SSH drop) and logs to `/srv/ft/logs/`.

```bash
# 1. data (master): models, training corpora, eval data, held-out sets, tokenization
bash scripts/01_prepare_data.sh          # ~30–60 min, network bound

# 2. GPU prep (workers) + filter (master): base embeddings (resumable), NLLB labels, train.parquet
bash scripts/02_encode_filter.sh         # ~2–2.5 h

# 3. measure real speed on the K5000s (prints hours for 30k / 60k / 120k / 232k pairs)
bash scripts/03_bench.sh                 # try `bash scripts/03_bench.sh 16` too: faster if it fits in 4 GB

# 4. train
bash scripts/04_train.sh smoke           # 8 steps: the dev margin must rise
bash scripts/04_train.sh full            # default 60k pairs; e.g. --max-samples 120000 --mini-batch-size 16
bash scripts/status.sh                   # GPU use, last steps with ETA, dev checks (every 25 steps)
bash scripts/stop.sh                     # stop; checkpoints every 25 steps are kept
bash scripts/04_train.sh full --resume   # continue after a stop / crash / reboot

# 5. merge LoRA (master, CPU) + evaluate base and fine-tuned model (suites split over the 2 workers)
bash scripts/05_export_eval.sh
bash scripts/06_report.sh                # re-scored travel check + /srv/ft/results/REPORT.md + charts
```

The final model is in `/srv/ft/runs/bge-m3-ar-en-fr-news-cluster/merged/`, a normal sentence-transformers folder:
```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("/path/to/merged")   # CLS pooling + normalize, like bge-m3
```
When loading, sentence-transformers warns that `pooler.*` weights are missing. Ignore this: bge-m3 uses CLS pooling and never uses the pooler.

To compare against another LoRA adapter trained on bge-m3 (peft format), evaluate it as an extra model and add its tag to the report:
```bash
RANK=0 WORLD_SIZE=1 python -m dft.evaluate --model peft:/path/to/adapter --tag other
python -m dft.rescore_travel --tags base other new && python -m dft.report --tags base other new
```

## Report contents (`results/REPORT.md`)
- **Translation retrieval** (news paragraphs, NTREX, Egyptian, sentences.json), for every language direction:
  - accuracy@1;
  - mean same-meaning cosine;
  - margin over the hardest wrong match and over the average unrelated text.
- **Mixed-language index:**
  - the share of top-10 results in the query's own language (lower means less language bias);
  - how often both translations of the query appear in the top 2.
- **Legal / travel retrieval:**
  - Hit@1/5/10 and MRR@10 per query → document language path;
  - a regression guard (monolingual Hit@10 may drop by at most 1 point);
  - a travel English → English check re-scored with the country named in each question, with sign-test p-values.
- **Training curve:** dev margin and the two loss parts.

## Expected time

| Step | Time |
|---|---|
| 01 data | 30–60 min |
| 02 encode ~510k texts + NLLB labels on 2 × K5000 | ~2–2.5 h |
| 03 bench | ~10 min |
| 04 training, 256 pairs/step | **~90–120 s/step (estimate): 60k pairs ≈ 7–8 h, 120k ≈ 13–16 h** |
| 05 evaluation (2 models) | ~45–60 min |

Each K5000 has about 2 TFLOPS of fp32 and no tensor cores. The step time above is an estimate; `03_bench.sh` gives the real number. To go faster:
- **`--lora-top-layers 12`:** LoRA only on the top 12 of the 24 layers, about 30% faster.
- **`--mini-batch-size 16`:** if the bench shows it fits in 4 GB.
- **Fewer pairs:** for example `--max-samples 30000`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `no kernel image is available for execution on the device` | torch was not built for sm_30: rebuild with `TORCH_CUDA_ARCH_LIST=3.0` |
| `CUDA out of memory` | `--mini-batch-size 4` or `--max-seq-length 192` |
| workers hang at start | `MASTER_PORT` blocked on the master's firewall; wrong `GLOO_SOCKET_IFNAME` (use the VLAN interface from `ip -br addr`); rendezvous server not running (`/srv/ft/logs/rendezvous.log`) |
| `numpy`/`torch` ABI errors | numpy must be < 2 in the worker venv |
| one worker died | `bash scripts/stop.sh`, fix it, then `bash scripts/04_train.sh full --resume` |
| NFS permission denied | the export uses `all_squash` to `SSH_USER`; check `/etc/exports` and remount |
| `transformers` import error on Python 3.8 | use Python 3.9/3.10 for the venv, or pin `transformers==4.33.3` |

## Tests (CPU)
- `tests/test_equivalence.py`:
  - LoRA merge is exact.
  - GradCache in 1 process and in **2 gloo processes** gives the same gradient as a plain full-batch backward (max difference ~1e-8).
- `dft.model` (plain-torch encoder) matches sentence-transformers `BAAI/bge-m3` (cosine 1.0). `dft.lora.load_peft_adapter` matches peft.
- **Full dry run with a tiny model:** 2-process training → checkpoint/resume → merge → split evaluation → report. The merged folder loads with `SentenceTransformer`.

**Not covered by these tests:** torch 1.12.1 on sm_30, and the K5000's memory and speed. `check_env.py` and `03_bench.sh` are the first things to run on the cluster.

## Citation for the legal/travel benchmark
```bibtex
@article{amiraz2025crosslingual,
  title   = {The Cross-Lingual Cost: Retrieval Biases in RAG over Arabic-English Corpora},
  author  = {Amiraz, Chen and Fyodorov, Yaroslav and Haramaty, Elad and Karnin, Zohar and Lewin-Eytan, Liane},
  journal = {arXiv preprint arXiv:2507.07543},
  year    = {2025}
}
```
