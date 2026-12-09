#!/usr/bin/env bash
# Run ON EACH WORKER (copy cluster.env + this folder there first, or run from the NFS share after mounting):
#   sudo bash setup/worker_setup.sh
# - mounts the master's NFS share at the same path
# - venv that SEES your source-built torch 1.12.1 (--system-site-packages) + pinned packages
set -euo pipefail
cd "$(dirname "$0")/.."
source ./cluster.env

echo "== NFS client"
apt-get update -y
apt-get install -y nfs-common
mkdir -p "$SHARED_ROOT"
FSTAB="$MASTER_IP:$SHARED_ROOT $SHARED_ROOT nfs defaults,_netdev,hard,timeo=600 0 0"
grep -qF "$MASTER_IP:$SHARED_ROOT" /etc/fstab || echo "$FSTAB" >> /etc/fstab
mountpoint -q "$SHARED_ROOT" || mount "$SHARED_ROOT"

echo "== torch check with $WORKER_TORCH_PYTHON"
"$WORKER_TORCH_PYTHON" -c "import torch,sys; print(sys.version); print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu', torch.cuda.is_available())"

echo "== venv $(dirname "$(dirname "$WORKER_PYTHON")")"
VENV=$(dirname "$(dirname "$WORKER_PYTHON")")
"$WORKER_TORCH_PYTHON" -m venv --system-site-packages "$VENV"
"$VENV/bin/pip" install --upgrade "pip<24.1"
"$VENV/bin/pip" install -r "$CODE_DIR/setup/requirements-worker.txt"
"$VENV/bin/python" -c "import torch; assert torch.__version__.startswith('1.12'), torch.__version__; print('venv uses torch', torch.__version__)"
chown -R "$SSH_USER:$SSH_USER" "$VENV"
echo "done. Check:  SHARED_ROOT=$SHARED_ROOT HF_HOME=$HF_HOME $WORKER_PYTHON $CODE_DIR/setup/check_env.py --role worker"
