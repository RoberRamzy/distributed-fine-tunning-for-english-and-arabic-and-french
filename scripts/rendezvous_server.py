"""[master] Long-running torch.distributed TCPStore that the workers rendezvous on.

  python scripts/rendezvous_server.py --host 0.0.0.0 --port 29500
Start once (04_train.sh does it automatically, in the background); it can serve many runs because
each launch uses its own key prefix (DFT_RUN_ID).
"""

import argparse
import time
from datetime import timedelta

from torch.distributed import TCPStore

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="0.0.0.0")
ap.add_argument("--port", type=int, default=29500)
args = ap.parse_args()
store = TCPStore(args.host, args.port, 1, True, timedelta(hours=24), wait_for_workers=False)
print(f"TCPStore listening on {args.host}:{args.port}", flush=True)
while True:
    time.sleep(3600)
