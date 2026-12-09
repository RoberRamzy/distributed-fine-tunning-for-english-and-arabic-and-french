#!/usr/bin/env bash
# Stop every dft process on the workers (checkpoints stay; continue later with 04_train.sh full --resume).
source "$(dirname "$0")/lib.sh"
for h in "${WORKERS[@]}"; do ssh -o BatchMode=yes "$SSH_USER@$h" "pkill -f 'python.* -m dft\.' || true"; echo "stopped on $h"; done
