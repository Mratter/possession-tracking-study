"""Run one registered screen with a conservative host-inclusive reservation."""
import csv
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone
from uuid import uuid4

ledger = Path("E:/Flagships/_orchestrator/modal-ledger.csv")
model = sys.argv[1]
step = int(sys.argv[2]) if len(sys.argv)>2 else 143000
size = model.split("-")[1]
gpu, rate = {"6.9b":("L40S",0.000542),"12b":("A100-80GB",0.000694)}.get(size, ("T4",0.000164))
# Maximum two physical cores and 16 GiB. Include startup and termination headroom.
rate += 2*0.0000131 + 16*0.00000222
limit = 1150
amount = math.ceil(limit*rate*100)/100
job = f"{model}-step{step}-{uuid4().hex[:8]}"
def log(seconds, cost, status):
    with ledger.open("a", newline="",encoding="utf-8") as f:
        csv.writer(f).writerow([datetime.now(timezone.utc).isoformat(),"interp",job,gpu,seconds,cost,status])
with ledger.open(encoding="utf-8-sig",newline="") as f:
    records = [r for r in csv.DictReader(f) if r["project"]=="interp"]
# Use the posted wall-time estimate or the outstanding reservation for each job.
charged = {r["purpose"]:float(r["usd_estimate"]) for r in records}
if sum(charged.values())+amount > (4 if step==143000 else 9):
    raise SystemExit("Reservation exceeds phase budget")
log(limit,amount,"reserved")
env = dict(os.environ, UV_CACHE_DIR="E:/Flagships/_cache/uv",UV_OFFLINE="1",INTERP_GPU=gpu,PYTHONUTF8="1")
start=time.monotonic()
rc=subprocess.run(["uv","run","--with","modal","python","-m","modal","run","cloud_scale.py","--model",model,"--step",str(step)], env=env).returncode
seconds=math.ceil(time.monotonic()-start)
log(seconds,round(min(seconds,limit)*rate,6),"actual")
sys.exit(rc)
