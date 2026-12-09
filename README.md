# Distributed fine-tuning of BAAI/bge-m3 (AR / EN / FR alignment) on a 3-PC cluster

This is the cluster version of the laptop pipeline in `../fine tune/`. It runs the same data, the same loss and the same evaluation, rebuilt for this hardware:

| Node | Hardware | Role |
|---|---|---|
| Master | i5 8th gen, 16 GB RAM, **no GPU** | NFS share, rendezvous store (TCPStore), data download and prep, tokenization, LoRA merge, report |
| Worker 0 / 1 | dual-core Xeon (Sandy Bridge), 64 GB RAM, **Quadro K5000 (4 GB, sm_30)** | GPU work: embedding shards, distributed training, evaluation |

Workers run **PyTorch 1.12.1 built from source, CUDA 10.2, driver 470**. All three PCs are on the same VLAN.

## How the cluster version differs from the laptop

| Laptop (`fine tune/`) | Cluster (`distributed_finetune/`) | Why |
|---|---|---|
| sentence-transformers 6, peft, HF Trainer | plain torch: `dft/lora.py`, `dft/gradcache.py`, `dft/train.py` | the modern libraries need torch ≥ 2 |
| bf16, 1 GPU, batch 256 / mini 32 | **fp32**, 2 GPUs × 128 pairs = **global batch 256**, mini-batch 8 | Kepler has no bf16 or fast fp16; 4 GB VRAM |
| in-batch negatives from 1 GPU | embeddings are **all-gathered**, so the negatives come from the full 256 | same loss as the laptop (tested, see below) |
| tokenization while training | **tokenized once on the master** (`tokens/`) | dual-core worker CPUs |
| NCCL n/a | **gloo** backend, only LoRA gradients synced (~56 MB/step) | NCCL support on sm_30 is uncertain; 1 GbE is enough |

The loss is identical to the laptop's `CachedMNRLWithDistill`: symmetric InfoNCE (scale 20) plus cosine distillation toward the frozen base model's English embedding (weight 1.0). `tests/test_equivalence.py` checks that the distributed gradient equals the single-process full-batch gradient (max difference ~1e-8).

## Directory

```
cluster.env.example   → copy to cluster.env and edit (IPs, user, paths, network interface)
configs/              default.json (full run), smoke.json (8 quick steps)
setup/                master_setup.sh, worker_setup.sh, requirements-*.txt, check_env.py
scripts/              stage_from_laptop.sh, 01…06 pipeline steps, status.sh, stop.sh, rendezvous_server.py
dft/                  the python package (all logic)
tests/                test_equivalence.py (CPU, seconds)
```

Everything the jobs read and write lives on the NFS share `$SHARED_ROOT` (default `/srv/ft`), which is mounted at the **same path** on every node:

```
/srv/ft/code         this folder        /srv/ft/hf_cache     bge-m3 (downloaded once)
/srv/ft/data         training data      /srv/ft/tokens       pre-tokenized texts
/srv/ft/eval_data    eval sets          /srv/ft/emb_shards   base embeddings (step 02)
/srv/ft/runs/<run>   checkpoints, train_log.jsonl, dev_log.jsonl, lora_final.pt, merged/
/srv/ft/results      evaluation CSVs, charts, REPORT.md      /srv/ft/logs   stdout of every job
```

## Datasets

All are downloaded by the **master** (the only node that needs internet). About 2.5 GB in total.

| Dataset (Hugging Face) | Used for | Size used |
|---|---|---|
| `Helsinki-NLP/news_commentary` ar-en, ar-fr, en-fr | training (paragraph-level news); **last 10% held out**, giving the news dev/test sets | 100k pairs |
| `sentence-transformers/parallel-sentences-global-voices` en-ar, en-fr | training (citizen news, grouped into 1–4 sentence chunks) | 44k |
| `sentence-transformers/parallel-sentences-talks` en-ar, en-fr | training (TED: art, science, culture) | 30k |
| `Helsinki-NLP/un_pc` ar-en, ar-fr, en-fr (first shard each) | training (formal MSA politics/economy) | 32k |
| `unicamp-dl/mmarco` (google) en/ar/fr, streamed prefix | training (cross-lingual query→passage, 75% cross-lingual) | 25k |
| `Mo-Abdalkader/Egyptian-Arabic-English-Parallel-Corpus` | training (dialect) + its test split for evaluation | 12k + 2k |
| `davidstap/NTREX` (eng/arb/fra) | evaluation only (news sentences) | 1,997 × 3 |
| UAE legal/travel `corpora/` + fixed labels `fine tune/labels/*.csv`, `test embedding/sentences.json` | evaluation only (copied from the laptop) | — |
| `BAAI/bge-m3` (`pytorch_model.bin`) | base model | 2.3 GB |

After the cosine filter (≥ 0.40 for parallel pairs, ≥ 0.20 for mMARCO) this gives about **232k pairs**. Any pair that contains a held-out test text is removed.

## Setup (once)

### 0. On every PC
- One Linux user with the same name everywhere (`SSH_USER`).
- The master can `ssh` to both workers without a password: on the master run `ssh-keygen`, then `ssh-copy-id user@worker`.
- Workers: the NVIDIA 470 driver works (`nvidia-smi`), and your source-built torch imports. Note which `python` has it.

### 1. Master
```bash
cp cluster.env.example cluster.env   # edit IPs, SSH_USER, NFS_SUBNET, WORKER_TORCH_PYTHON, GLOO_SOCKET_IFNAME
sudo bash setup/master_setup.sh      # NFS export + copies this folder to /srv/ft/code + Python 3.10 env with torch 1.12.1+cpu
```
The master needs torch **1.12.1** (CPU build) so its TCPStore speaks the same protocol as the workers. The script creates a Python 3.10 env with micromamba, which works even if the OS Python is newer.

### 2. Each worker
```bash
# get the code + cluster.env onto the worker (e.g. scp -r the folder), then:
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
(Run `check_env.py --role worker` only after step 01 has downloaded bge-m3, or download it first.)

## Run

All commands run **on the master** from `/srv/ft/code`. Every long job runs detached on the workers (it survives an SSH drop) and logs to `/srv/ft/logs/`.

```bash
# from the LAPTOP: copy eval data + the old LoRA (and optionally the already-built training data)
bash scripts/stage_from_laptop.sh user@MASTER_IP:/srv/ft --with-train-data

# 1. data (master). Choose ONE:
bash scripts/01_prepare_data.sh --fast   # reuse the laptop's data (minutes), then skip step 2
bash scripts/01_prepare_data.sh          # rebuild everything from Hugging Face (~30–60 min)
bash scripts/02_encode_filter.sh         #   …then base-model embeddings on both workers (~1.5–2 h, resumable) + filter

# 2. measure real speed on the K5000s (prints hours for 30k / 60k / 120k / 232k pairs)
bash scripts/03_bench.sh                 # try `bash scripts/03_bench.sh 16` too: faster if it fits in 4 GB

# 3. train
bash scripts/04_train.sh smoke           # 8 steps: dev margin must rise (laptop: 0.219 → 0.304)
bash scripts/04_train.sh full            # default 60k pairs; override e.g. --max-samples 120000 --mini-batch-size 16
bash scripts/status.sh                   # GPU use, last steps with ETA, dev checks (every 25 steps)
bash scripts/stop.sh                     # stop; checkpoints every 25 steps are kept
bash scripts/04_train.sh full --resume   # continue after a stop / crash / reboot

# 4. merge LoRA (master, CPU) + evaluate base / old LoRA / new (suites split over the 2 workers)
bash scripts/05_export_eval.sh
bash scripts/06_report.sh                # re-scored travel check + /srv/ft/results/REPORT.md + charts
```

The final model is in `/srv/ft/runs/bge-m3-ar-en-fr-news-cluster/merged/`, a normal sentence-transformers folder:
```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("/path/to/merged")   # CLS pooling + normalize, like bge-m3
```
When loading, sentence-transformers warns that `pooler.*` weights are missing. Ignore this: bge-m3 uses CLS pooling and never uses the pooler.

## Expected time

| Step | Time |
|---|---|
| 01 data (full / fast) | 30–60 min / ~10 min |
| 02 encode ~510k texts on 2 × K5000 | ~1.5–2 h |
| 03 bench | ~10 min |
| 04 training, 256 pairs/step | **~90–120 s/step (estimate): 60k pairs ≈ 7–8 h, 120k ≈ 13–16 h** |
| 05 evaluation (3 models) | ~1–1.5 h |

The laptop RTX 4070 needs 22–27 s per step. Each K5000 has about 2 TFLOPS of fp32 and no tensor cores, so expect the cluster to be roughly 4× slower than the laptop. `03_bench.sh` gives the real number. To go faster:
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

## Tests already run (on the laptop, CPU)
- `tests/test_equivalence.py`: LoRA merge is exact (8.9e-8). GradCache in 1 process and in **2 gloo processes** gives the same gradient as a plain full-batch backward (max difference 1.2e-8).
- `dft.model` encoder vs sentence-transformers `BAAI/bge-m3`: cosine **1.0**. Old Egyptian LoRA through `dft.lora.load_peft_adapter` vs peft: cosine **0.99999994**.
- Full pipeline dry run with a tiny model: import → 2-process training → checkpoint/resume → merge → split evaluation (rank 0 bitext suites, rank 1 retrieval) → report → merged folder loads with `SentenceTransformer`.

What has **not** been tested yet is the real cluster stack: torch 1.12.1 on sm_30 and the K5000 memory and speed. `check_env.py` and `03_bench.sh` are the first things to run there.
