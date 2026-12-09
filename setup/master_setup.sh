#!/usr/bin/env bash
# Run ON THE MASTER from the code folder:  sudo bash setup/master_setup.sh
# - NFS server exporting $SHARED_ROOT to the VLAN
# - Python 3.10 env (micromamba) with requirements-master.txt (torch 1.12.1 CPU for the TCPStore)
set -euo pipefail
cd "$(dirname "$0")/.."
source ./cluster.env

echo "== NFS server"
apt-get update -y
apt-get install -y nfs-kernel-server rsync curl bzip2
mkdir -p "$SHARED_ROOT"
U_ID=$(id -u "$SSH_USER"); G_ID=$(id -g "$SSH_USER")
chown "$SSH_USER:$SSH_USER" "$SHARED_ROOT"
LINE="$SHARED_ROOT $NFS_SUBNET(rw,sync,no_subtree_check,all_squash,anonuid=$U_ID,anongid=$G_ID)"
grep -qF "$SHARED_ROOT $NFS_SUBNET" /etc/exports || echo "$LINE" >> /etc/exports
exportfs -ra
systemctl enable --now nfs-kernel-server

echo "== copy code to the share"
mkdir -p "$CODE_DIR"
rsync -a --exclude cluster.env ./ "$CODE_DIR/"
cp cluster.env "$CODE_DIR/cluster.env"
chown -R "$SSH_USER:$SSH_USER" "$SHARED_ROOT"

echo "== firewall (only if ufw is active)"
if command -v ufw >/dev/null && ufw status | grep -q "Status: active"; then
  ufw allow from "$NFS_SUBNET"
fi

echo "== python 3.10 env (micromamba) at /opt/dft-master"
mkdir -p /opt/dft-master && cd /opt/dft-master
if [ ! -x ./bin/micromamba ]; then
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj bin/micromamba
fi
./bin/micromamba create -y -p /opt/dft-master/env -c conda-forge python=3.10 pip
/opt/dft-master/env/bin/pip install -r "$CODE_DIR/setup/requirements-master.txt"
chown -R "$SSH_USER:$SSH_USER" /opt/dft-master
echo "done. Next (as $SSH_USER): ssh-keygen; ssh-copy-id $SSH_USER@<each worker>; then run worker_setup.sh on each worker."
