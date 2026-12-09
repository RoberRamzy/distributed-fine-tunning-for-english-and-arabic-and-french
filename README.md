# Distributed fine-tuning of bge-m3 for Arabic, English and French

This project fine-tunes [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) with LoRA so that texts with the same meaning in **Arabic, English and French** get close embedding vectors. The result is better **cross-lingual retrieval** over news chunks (finance, sports, art, politics, economy, …).

Training runs on a small cluster of three older PCs: one CPU-only master that coordinates the work and two GPU workers that train together.

## Contents
1. [How it works](#how-it-works)
2. [Requirements](#requirements)
3. [Folder layout](#folder-layout)
4. [Setup (once)](#setup-once)
5. [Running the pipeline](#running-the-pipeline)
6. [Outputs](#outputs)
7. [Configuration](#configuration)
8. [Expected time](#expected-time)
9. [Troubleshooting](#troubleshooting)
10. [Data sources and citation](#data-sources-and-citation)

---

## How it works

```
                    ┌───────────────────────────── Master (CPU) ─────────────────────────────┐
                    │ NFS share /srv/ft · rendezvous store · downloads · tokenization · report │
                    └───────────────┬──────────────────────────────────────┬─────────────────┘
                         ssh + NFS  │                                      │  ssh + NFS
                    ┌───────────────▼───────────────┐      gloo      ┌──────▼──────────────────────┐
                    │ Worker 0 · Quadro K5000 (4 GB)│◄──────────────►│ Worker 1 · Quadro K5000 (4 GB)│
                    └───────────────────────────────┘  LoRA grads    └─────────────────────────────┘
```

1. **The master prepares the data.** It downloads the model and the datasets, builds the training pairs, and tokenizes every text once.
2. **The workers do all the GPU work.** They compute base-model embeddings to filter the data, build the retrieval labels, train, and evaluate.
3. **They train together.** Every step uses a global batch of 256 pairs (128 per GPU). Embeddings are shared between the GPUs, so each pair is contrasted with all 256 pairs, and only the LoRA gradients (~56 MB) cross the network.
4. **The master writes the report.** It merges the LoRA into the model and writes a before/after report.

**Training method:**
- **Loss:** symmetric InfoNCE over the global batch (scale 20), plus cosine distillation toward the frozen base model's English embedding (weight 1.0). The distillation term keeps the English embedding space stable.
- **LoRA:** r = 32, α = 64, on `query, key, value, dense` in all 24 layers (14.2 M trainable parameters).
- **Optimizer:** AdamW with lr 2e-4, cosine schedule and 5% warmup; fp32, max length 256 tokens.
- **GPU memory:** gradient caching (mini-batches of 8) and gradient checkpointing make a batch of 128 fit in 4 GB.

**Why it is built this way:**

| Choice | Reason |
|---|---|
| Plain PyTorch for LoRA, pooling and the training loop (no peft, sentence-transformers or HF Trainer) | current versions of those libraries need torch ≥ 2 |
| fp32 everywhere | the Kepler K5000 has no bf16 and no fast fp16 |
| `gloo` backend instead of NCCL | NCCL support on sm_30 is uncertain; 1 GbE is enough for the LoRA gradients |
| Tokenize once on the master | the workers have dual-core CPUs |
| Everything on one NFS share | every node sees the same files at the same path; jobs resume after a crash |

---

## Requirements

### Hardware

| Node | Hardware | Role |
|---|---|---|
| Master | i5 8th gen, 16 GB RAM, no GPU, ~20 GB free disk, internet | NFS server, rendezvous store, data prep, tokenization, LoRA merge, report |
| Worker 0, Worker 1 | dual-core Xeon (Sandy Bridge), 64 GB RAM, **Quadro K5000 (4 GB, compute capability 3.0)** | base embeddings, labels, training, evaluation |

All three PCs must be on the same network (VLAN). Only the master needs internet.

### Software

| | Master | Workers |
|---|---|---|
| OS | Linux with `apt` (Ubuntu / Debian) | Linux with `apt` (Ubuntu / Debian) |
| NVIDIA driver / CUDA | – | driver 470, CUDA 10.2 |
| PyTorch | 1.12.1 CPU build, installed automatically by `master_setup.sh` | **1.12.1 built from source with sm_30 support** (`TORCH_CUDA_ARCH_LIST=3.0`), with the gloo backend |
| Python | 3.10, installed automatically (micromamba) | 3.8–3.10, the one your torch build uses |
| Python packages | [`setup/requirements-master.txt`](setup/requirements-master.txt) | [`setup/requirements-worker.txt`](setup/requirements-worker.txt) |
| System packages | `nfs-kernel-server rsync curl bzip2` (installed by the setup script) | `nfs-common` (installed by the setup script) |

The key pinned packages are `transformers==4.36.2`, `tokenizers==0.15.2` and `numpy==1.24.4`. These are the last versions that work with torch 1.12; numpy must stay below 2.

### Accounts and network
- **Same user:** one Linux user with the same name on all three PCs.
- **SSH:** the master can `ssh` to both workers without a password.
- **Ports:** the workers can reach the master on NFS and TCP `29500`, which is the rendezvous port.

### Disk on the share (`/srv/ft` on the master)
About 2.5 GB of downloads, plus ~5 GB of models and intermediate files, plus ~2.5 GB per merged model. Plan for **at least 15 GB**.

---

## Folder layout

```
.
├── README.md
├── cluster.env.example        template of the cluster settings → copy to cluster.env
├── assets/
├── configs/
├── setup/                     one-time installation and checks
├── scripts/                   the commands you run, in order 01 → 06
├── dft/                       the Python package with all the logic
└── tests/
```

### Top level
| Path | Purpose |
|---|---|
| `cluster.env.example` | Template for `cluster.env`: master and worker IPs, SSH user, subnet, share path, Python paths, rendezvous port, network interface. Every script reads `cluster.env`. Your real `cluster.env` is git-ignored. |
| `assets/sentences.json` | 10 paragraphs written in Arabic, English and French, for a quick same-meaning similarity check. |
| `configs/default.json` | Hyper-parameters of the full training run. See [Configuration](#configuration). |
| `configs/smoke.json` | A tiny 8-step run (512 pairs) that checks that everything works before the long run. |

### `setup/`: installation (run once)
| File | Purpose |
|---|---|
| `master_setup.sh` | **Master, as root.** Installs the NFS server and exports `/srv/ft` to the subnet. Copies this repository to `/srv/ft/code`. Opens the firewall for the subnet if `ufw` is active. Creates a Python 3.10 environment at `/opt/dft-master` with the master requirements. |
| `worker_setup.sh` | **Each worker, as root.** Installs the NFS client and mounts `/srv/ft` permanently (`/etc/fstab`). Creates the venv `/opt/dft-worker` on top of your source-built torch (`--system-site-packages`) and installs the worker requirements. |
| `requirements-master.txt` | Pinned packages for the master, including torch 1.12.1 for CPU, so its rendezvous store speaks the same protocol as the workers. |
| `requirements-worker.txt` | Pinned packages for the workers. Nothing in it depends on torch, so pip never replaces your source build. |
| `check_env.py` | Prints PASS/FAIL for every requirement: Python version, packages, write access to the share, the torch/numpy ABI, GPU kernels on the K5000, and whether bge-m3 + LoRA training fits in VRAM. With `--dist` it also tests gloo between the two workers. |

### `scripts/`: running the pipeline (all run on the master)
| File | Purpose |
|---|---|
| `01_prepare_data.sh` | Downloads bge-m3, the training corpora and the evaluation data; builds the training pairs and the held-out test sets; tokenizes all texts. |
| `02_encode_filter.sh` | **Workers:** compute the base-model embedding of every text, then build the legal/travel retrieval labels with NLLB. **Master:** filters the pairs and writes the final training set. |
| `03_bench.sh` | Times 3 real training steps and prints how many hours 30k / 60k / 120k / 232k pairs would take. Optional argument: mini-batch size. |
| `04_train.sh` | Starts training on both workers, detached. `smoke` or `full`, plus any setting override and `--resume`. |
| `05_export_eval.sh` | Merges the LoRA into the model, then evaluates the base model and the fine-tuned model, with the test suites split between the workers. |
| `06_report.sh` | Re-scores the travel check, then writes `results/REPORT.md` and the charts. |
| `status.sh` | Shows GPU use on the workers, the last training steps with ETA, and the latest dev check. |
| `stop.sh` | Stops every job on the workers. Checkpoints are kept. |
| `lib.sh` | Shared helpers used by the scripts above: read `cluster.env`, start a job on a worker over SSH, wait for jobs, start the rendezvous store. |
| `rendezvous_server.py` | The long-running TCPStore on the master that the workers meet at. The scripts start it automatically. |

### `dft/`: the Python package
Each module is run with `python -m dft.<name>`; the scripts do this for you. The tag shows where it runs.

**Data preparation**
| Module | Runs on | Purpose |
|---|---|---|
| `data_prep.py` | master | Downloads the parallel corpora; builds `raw_pairs.parquet`, the news dev/test sets and the Egyptian test set; removes any pair that overlaps the test sets. |
| `eval_assets.py` | master | Downloads the evaluation data (NTREX, the legal/travel corpora and benchmarks) and the NLLB translation model; copies `sentences.json`. |
| `tokens.py` | – | The token store: every unique text is tokenized once and saved as flat arrays that the workers read directly. |
| `tokenize_all.py` | master | Fills the token store from all training texts. |
| `encode_shards.py` | workers | Embeds every text with the frozen base model, half on each worker. Resumable. |
| `fix_labels.py` | workers | Builds the legal/travel ground-truth labels. Answers are translated into the document language with NLLB, then matched with char TF-IDF; questions are also translated into French. |
| `finalize_data.py` | master | Merges the embeddings, applies the cosine filter, and writes `train.parquet` and the English teacher vectors. |
| `batches.py` | – | Builds the deterministic plan of global batches with no duplicate texts inside a batch; each worker takes its half. |

**Model and training**
| Module | Runs on | Purpose |
|---|---|---|
| `config.py` | – | Training settings: the JSON config plus `--key value` command-line overrides. |
| `paths.py` | – | Every path under the shared folder (`SHARED_ROOT`). |
| `model.py` | – | bge-m3 without sentence-transformers: XLM-R encoder, CLS pooling, L2 normalization, batched encoding, saving in sentence-transformers format. |
| `lora.py` | – | A small LoRA implementation: inject, save, load, merge, and load a peft adapter. |
| `dist_utils.py` | workers | Connects the workers through the master's store (gloo); `all_gather` / `all_reduce` helpers. |
| `gradcache.py` | workers | One distributed training step: embed without gradients, share the embeddings, compute the loss over the global batch, then backpropagate mini-batch by mini-batch. |
| `train.py` | workers | The training loop: DDP over the LoRA weights, AdamW, cosine schedule, checkpoints every 25 steps, `--resume`, and a dev check on 300 news paragraphs. |
| `merge_export.py` | master | Merges the LoRA into bge-m3 and saves a normal sentence-transformers folder (`merged/`). |

**Evaluation and report**
| Module | Runs on | Purpose |
|---|---|---|
| `metrics.py` | – | Translation-retrieval accuracy, cosine margins, and same-language bias in a mixed index. |
| `evaluate.py` | workers | Evaluates one model (`base`, a merged folder, or `peft:<adapter dir>`). Worker 0 runs news, NTREX, Egyptian and sentences; worker 1 runs legal/travel retrieval. |
| `rescore_travel.py` | master | Re-scores travel English → English with the country named in each question as the ground truth, with sign-test p-values. |
| `report.py` | master | Writes `REPORT.md` with tables, charts and the training curve. |

### `tests/`
| File | Purpose |
|---|---|
| `test_equivalence.py` | Runs on CPU in a few seconds on any node. Checks that the LoRA merge is exact and that the distributed GradCache gradient (2 gloo processes) equals a normal full-batch gradient. |

### The shared folder (`/srv/ft`, created at run time)
```
/srv/ft/code        copy of this repository (scripts run from here)
/srv/ft/hf_cache    bge-m3 and NLLB, downloaded once
/srv/ft/data        raw_pairs.parquet, train.parquet, teacher_en.npy, dev/test sets, stats.json, raw/ (downloads)
/srv/ft/tokens      the token store
/srv/ft/emb_shards  base-model embeddings from step 02
/srv/ft/eval_data   NTREX, legal/travel corpora + benchmarks + labels, sentences.json
/srv/ft/runs/<run>  ckpt/, train_log.jsonl, dev_log.jsonl, lora_final.pt, merged/
/srv/ft/results     <model>/*.csv, charts/, REPORT.md
/srv/ft/logs        output of every job (<job>_r<rank>.log)
```

---

## Setup (once)

### 1. Prepare every PC
- Create the same Linux user on all three PCs.
- On each worker, check that `nvidia-smi` works, and find the Python that has your torch build:
  ```bash
  python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # expect 1.12.1 True
  ```
- On the master, set up password-less SSH to the workers:
  ```bash
  ssh-keygen                      # press Enter at every prompt
  ssh-copy-id <user>@<worker0-ip>
  ssh-copy-id <user>@<worker1-ip>
  ```

### 2. Master
```bash
git clone https://github.com/RoberRamzy/distributed-fine-tunning-for-english-and-arabic-and-french.git
cd distributed-fine-tunning-for-english-and-arabic-and-french
cp cluster.env.example cluster.env
nano cluster.env                    # set the values below
sudo bash setup/master_setup.sh
```
Values to set in `cluster.env`:

| Variable | Meaning |
|---|---|
| `MASTER_IP` | IP of the master on the VLAN |
| `WORKER_IPS` | IPs of the workers, worker 0 first, separated by a space |
| `SSH_USER` | the shared Linux user |
| `NFS_SUBNET` | the VLAN subnet, e.g. `192.168.10.0/24` |
| `WORKER_TORCH_PYTHON` | the worker Python that has your torch 1.12.1 build |
| `GLOO_SOCKET_IFNAME` | the workers' network interface on the VLAN (see `ip -br addr`) |
| `SHARED_ROOT`, `CODE_DIR`, `HF_HOME`, `MASTER_PYTHON`, `WORKER_PYTHON`, `MASTER_PORT` | defaults are fine |

### 3. Each worker
Copy the repository **with your `cluster.env`** to the worker (`scp -r` or `git clone` plus copying `cluster.env`), then:
```bash
sudo bash setup/worker_setup.sh
```

### 4. Check the installation
```bash
# on the master
SHARED_ROOT=/srv/ft /opt/dft-master/env/bin/python /srv/ft/code/setup/check_env.py --role master
/opt/dft-master/env/bin/python /srv/ft/code/tests/test_equivalence.py   # CPU, a few seconds
```
The worker checks need bge-m3, so run them **after step 01** below:
```bash
# on each worker
cd /srv/ft/code
SHARED_ROOT=/srv/ft HF_HOME=/srv/ft/hf_cache /opt/dft-worker/bin/python setup/check_env.py --role worker

# cross-node test: start the store on the master, then run on BOTH workers within a minute
/opt/dft-master/env/bin/python /srv/ft/code/scripts/rendezvous_server.py &                       # master
RANK=0 WORLD_SIZE=2 MASTER_ADDR=<master-ip> MASTER_PORT=29500 DFT_RUN_ID=chk1 GLOO_SOCKET_IFNAME=<iface> \
  SHARED_ROOT=/srv/ft HF_HOME=/srv/ft/hf_cache /opt/dft-worker/bin/python setup/check_env.py --role worker --dist
# same on worker 1 with RANK=1
```
Every line must say **PASS** before you start training.

---

## Running the pipeline

All commands run **on the master** from `/srv/ft/code`. Long jobs run detached on the workers, so they survive a closed SSH session. Their output goes to `/srv/ft/logs/`.

```bash
cd /srv/ft/code
```

| Step | Command | Where it runs | What it does |
|---|---|---|---|
| 1 | `bash scripts/01_prepare_data.sh` | master | downloads, builds pairs and test sets, tokenizes |
| – | *run the worker checks (Setup step 4)* | workers | |
| 2 | `bash scripts/02_encode_filter.sh` | workers → master | base embeddings, NLLB labels, filtered training set |
| 3 | `bash scripts/03_bench.sh` | workers | measures the real step time (try `bash scripts/03_bench.sh 16` too) |
| 4a | `bash scripts/04_train.sh smoke` | workers | 8-step test: the dev margin must rise |
| 4b | `bash scripts/04_train.sh full` | workers | the real training run (60k pairs by default) |
| 5 | `bash scripts/05_export_eval.sh` | master → workers | merges the LoRA, evaluates the base and fine-tuned models |
| 6 | `bash scripts/06_report.sh` | master | writes `/srv/ft/results/REPORT.md` and the charts |

**While training:**
```bash
bash scripts/status.sh                    # GPU use, last steps with ETA, dev checks
bash scripts/stop.sh                      # stop (checkpoints every 25 steps are kept)
bash scripts/04_train.sh full --resume    # continue after a stop, crash or reboot
```

**Changing settings for one run** (any key from the config can be overridden):
```bash
bash scripts/04_train.sh full --max-samples 120000 --mini-batch-size 16
```

**Comparing with another LoRA adapter** (peft format, trained on bge-m3):
```bash
cd /srv/ft/code
RANK=0 WORLD_SIZE=1 SHARED_ROOT=/srv/ft HF_HOME=/srv/ft/hf_cache \
  /opt/dft-worker/bin/python -m dft.evaluate --model peft:/path/to/adapter --tag other     # on a worker
SHARED_ROOT=/srv/ft /opt/dft-master/env/bin/python -m dft.rescore_travel --tags base other new   # master
SHARED_ROOT=/srv/ft /opt/dft-master/env/bin/python -m dft.report --tags base other new           # master
```

---

## Outputs

### The fine-tuned model
`/srv/ft/runs/bge-m3-ar-en-fr-news-cluster/merged/` is a normal sentence-transformers folder. Copy it anywhere and load it:
```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("path/to/merged")   # CLS pooling + normalize, like bge-m3
emb = model.encode(["سعر الفائدة", "interest rate", "taux d'intérêt"])
```
A warning that `pooler.*` weights are missing is expected: bge-m3 uses CLS pooling and never uses the pooler.

The LoRA weights alone are in `lora_final.pt`, and the checkpoints in `ckpt/`.

### The report (`/srv/ft/results/REPORT.md`)
| Section | What it shows |
|---|---|
| Translation retrieval: news paragraphs, NTREX, Egyptian ↔ English, sentences.json | accuracy@1 in every language direction; mean same-meaning cosine; margin over the hardest wrong match |
| Mixed-language index | share of the top 10 results in the query's own language (lower = less language bias); how often both translations rank in the top 2 |
| Legal / travel retrieval | Hit@1/5/10 and MRR@10 per query → document language; regression guard (monolingual Hit@10 may drop by at most 1 point) |
| Re-scored travel check | travel English → English re-scored with the country named in each question, with sign-test p-values |
| Training curve | dev margin and the two loss parts over the steps |

Raw numbers are in `/srv/ft/results/<model>/*.csv`.

---

## Configuration

`configs/default.json` (full run). Override any key on the command line as `--key value`, with dashes instead of underscores.

| Key | Default | Meaning |
|---|---|---|
| `run_name` | `bge-m3-ar-en-fr-news-cluster` | folder name under `/srv/ft/runs/` |
| `max_samples` | 60000 | training pairs to use (about 232k are available) |
| `global_batch_size` | 256 | pairs per step across both GPUs |
| `mini_batch_size` | 8 | pairs per forward pass on one GPU (memory) |
| `max_seq_length` | 256 | max tokens per text |
| `epochs` | 1.0 | passes over the data |
| `lr`, `warmup_ratio` | 2e-4, 0.05 | learning rate and warmup share |
| `distill_weight` | 1.0 | weight of the English-teacher distillation |
| `lora_r`, `lora_alpha`, `lora_dropout` | 32, 64, 0.05 | LoRA size |
| `lora_targets` | `query,key,value,dense` | layers that get LoRA |
| `lora_top_layers` | 0 (all) | e.g. 12 = LoRA only on the top 12 layers (~30% faster) |
| `grad_checkpointing` | true | saves memory |
| `dev_paragraphs` | 300 | size of the dev check |
| `eval_every`, `save_every` | 25, 25 | steps between dev checks and checkpoints |
| `backend` | `gloo` | distributed backend |

---

## Expected time

| Step | Time |
|---|---|
| 01 data | 30–60 min (network bound) |
| 02 embeddings + labels | ~2–2.5 h |
| 03 bench | ~10 min |
| 04 training | **~90–120 s per step (estimate): 60k pairs ≈ 7–8 h, 120k ≈ 13–16 h** |
| 05 evaluation (2 models) | ~45–60 min |

The training time is an estimate; `03_bench.sh` gives the real number on your GPUs. To go faster:
- **`--lora-top-layers 12`:** LoRA only on the top half of the layers.
- **`--mini-batch-size 16`:** if the bench shows it fits in 4 GB.
- **Fewer pairs:** for example `--max-samples 30000`.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `no kernel image is available for execution on the device` | torch was not built for sm_30: rebuild with `TORCH_CUDA_ARCH_LIST=3.0` |
| `CUDA out of memory` | `--mini-batch-size 4` or `--max-seq-length 192` |
| Workers hang at start | the master's firewall blocks port `29500`; `GLOO_SOCKET_IFNAME` is wrong (check `ip -br addr`); the rendezvous store is not running (see `/srv/ft/logs/rendezvous.log`) |
| `numpy` / `torch` ABI errors | numpy must be below 2 in the worker venv |
| One worker died | `bash scripts/stop.sh`, fix it, then `bash scripts/04_train.sh full --resume` |
| NFS permission denied | the export maps every user to `SSH_USER` (`all_squash`): check `/etc/exports` on the master and remount |
| `transformers` import error on Python 3.8 | use Python 3.9/3.10 for the venv, or pin `transformers==4.33.3` |
| A job failed | read `/srv/ft/logs/<job>_r<rank>.log` |

---

## Data sources and citation

All data is public and downloaded by the master (about 2.5 GB).

**Training**, about 232k pairs after filtering:

| Dataset (Hugging Face) | Content | Pairs |
|---|---|---|
| `Helsinki-NLP/news_commentary` (ar-en, ar-fr, en-fr) | news commentary paragraphs: economy, politics, finance. The last 10% is held out for testing | 100k |
| `sentence-transformers/parallel-sentences-global-voices` (en-ar, en-fr) | citizen news, grouped into 1–4 sentence chunks | 44k |
| `sentence-transformers/parallel-sentences-talks` (en-ar, en-fr) | TED talks: art, science, culture | 30k |
| `Helsinki-NLP/un_pc` (ar-en, ar-fr, en-fr) | formal Modern Standard Arabic: politics, economy | 32k |
| `unicamp-dl/mmarco` (en, ar, fr) | query → passage pairs, 75% cross-lingual | 25k |
| `Mo-Abdalkader/Egyptian-Arabic-English-Parallel-Corpus` | Egyptian dialect ↔ English | 12k |

**Filtering:**
- A pair is kept if its base-model cosine is ≥ 0.40, or ≥ 0.20 for mMARCO.
- Pairs that contain a held-out test text are removed.

**Evaluation:**

| Data | Source |
|---|---|
| 2,000 held-out news paragraphs (ar / en / fr) | `Helsinki-NLP/news_commentary` |
| NTREX-128 news sentences | `davidstap/NTREX` |
| 2,000 Egyptian ↔ English pairs | the test split of the Egyptian corpus above |
| 10 paragraphs (ar / en / fr) | `assets/sentences.json` |
| UAE legal + travel corpora and Q&A benchmarks | [github.com/chenamiraz/cross-lingual-cost](https://github.com/chenamiraz/cross-lingual-cost) |
| Translation model for labels | `facebook/nllb-200-distilled-600M` |

Citation for the legal/travel benchmark:
```bibtex
@article{amiraz2025crosslingual,
  title   = {The Cross-Lingual Cost: Retrieval Biases in RAG over Arabic-English Corpora},
  author  = {Amiraz, Chen and Fyodorov, Yaroslav and Haramaty, Elad and Karnin, Zohar and Lewin-Eytan, Liane},
  journal = {arXiv preprint arXiv:2507.07543},
  year    = {2025}
}
```
