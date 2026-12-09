#!/usr/bin/env bash
# Shared helpers for the launch scripts (run on the MASTER).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$HERE/cluster.env"
read -r -a WORKERS <<< "$WORKER_IPS"
NW=${#WORKERS[@]}
LOGS="$SHARED_ROOT/logs"
mkdir -p "$LOGS"
export SHARED_ROOT HF_HOME

master_py() { (cd "$CODE_DIR" && SHARED_ROOT="$SHARED_ROOT" HF_HOME="$HF_HOME" "$MASTER_PYTHON" "$@"); }

# run_bg <name> <rank> <world> <python args...>   -> starts on worker #rank, detached (survives ssh drop)
run_bg() {
  local name=$1 rank=$2 world=$3; shift 3
  local host=${WORKERS[$rank]}
  local log="$LOGS/${name}_r${rank}.log" pidf="$LOGS/${name}_r${rank}.pid" exitf="$LOGS/${name}_r${rank}.exit"
  rm -f "$exitf"
  ssh -o BatchMode=yes "$SSH_USER@$host" "cd '$CODE_DIR' && nohup env SHARED_ROOT='$SHARED_ROOT' HF_HOME='$HF_HOME' \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 \
    RANK=$rank WORLD_SIZE=$world MASTER_ADDR='$MASTER_IP' MASTER_PORT='$MASTER_PORT' \
    DFT_RUN_ID='${DFT_RUN_ID:-$name}' GLOO_SOCKET_IFNAME='$GLOO_SOCKET_IFNAME' \
    bash -c '\"$WORKER_PYTHON\" $* ; echo \$? > \"$exitf\"' > '$log' 2>&1 < /dev/null & echo \$! > '$pidf'"
  echo "started $name on rank $rank ($host); log: $log"
}

# wait_bg <name> <world>   -> blocks until every rank wrote its exit code; fails if any is non-zero
wait_bg() {
  local name=$1 world=$2 r
  while :; do
    local done=0
    for ((r = 0; r < world; r++)); do [ -f "$LOGS/${name}_r${r}.exit" ] && done=$((done + 1)); done
    [ "$done" -eq "$world" ] && break
    sleep 60
    for ((r = 0; r < world; r++)); do tail -n 1 "$LOGS/${name}_r${r}.log" 2>/dev/null | cut -c1-160 | sed "s/^/[r$r] /"; done
  done
  for ((r = 0; r < world; r++)); do
    local code; code=$(cat "$LOGS/${name}_r${r}.exit")
    [ "$code" = "0" ] || { echo "rank $r of $name FAILED (exit $code), see $LOGS/${name}_r${r}.log"; return 1; }
  done
  echo "$name finished on all $world workers"
}

start_store() {
  local pidf="$LOGS/rendezvous.pid"
  if [ -f "$pidf" ] && kill -0 "$(cat "$pidf")" 2>/dev/null; then return; fi
  nohup "$MASTER_PYTHON" "$CODE_DIR/scripts/rendezvous_server.py" --port "$MASTER_PORT" > "$LOGS/rendezvous.log" 2>&1 &
  echo $! > "$pidf"
  sleep 3
  echo "rendezvous TCPStore on $MASTER_IP:$MASTER_PORT (pid $(cat "$pidf"))"
}
