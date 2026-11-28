"""Sequential, budgeted modern controls. App IDs support later billing reconciliation."""
import csv
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from uuid import uuid4

LEDGER = Path("E:/Flagships/_orchestrator/modal-ledger.csv")
GRID = [f"{family}-{size}{suffix}" for family,sizes in [
    ("Qwen/Qwen2.5",("0.5B","1.5B","3B","7B","14B")),
    ("HuggingFaceTB/SmolLM2",("135M","360M","1.7B"))]
    for size in sizes for suffix in ("","-Instruct")]


def run(model, phase="behavior", ref="main", timeout=None, gpu=None):
    name=model.split("/")[-1]
    filename=name + ("" if ref=="main" else "-"+ref)
    if phase != "compile" and Path(f"results/modern/{phase}/{filename}.json").exists():
        return
    gpu = gpu or ("A100-80GB" if "-14B" in name else "L40S" if "-7B" in name else "T4")
    tariff={"CPU":None,"T4":"t4","L4":"l4","L40S":"l40s","A100-80GB":"a100_80gb","A100-40GB":"a100_40gb"}[gpu]
    timeout = int(timeout or 900)
    rates = json.loads(Path("results/modal-rates.json").read_text(encoding="utf-8-sig"))
    rate=(float(rates["gpu_hour_cost_"+tariff])+2*float(rates["cpu_hour_cost"])+24*float(rates["mem_gib_hour_cost"]))/3600 if tariff else (float(rates["cpu_hour_cost"])+2*float(rates["mem_gib_hour_cost"]))/3600
    limit=timeout+250
    reserve=math.ceil((limit*rate+0.002)*100)/100
    purpose=f"{phase}-{filename}-{uuid4().hex[:8]}"
    def log(seconds,cost,status):
        with LEDGER.open("a",encoding="utf-8",newline="") as f:
            csv.writer(f).writerow([datetime.now(timezone.utc).isoformat(),"interp",purpose,gpu,seconds,cost,status])
    with LEDGER.open(encoding="utf-8-sig",newline="") as f:
        charged={r["purpose"]:float(r["usd_estimate"]) for r in csv.DictReader(f) if r["project"]=="interp"}
    if sum(charged.values())+reserve>9:
        raise SystemExit("Reservation exceeds the $9 project cap")
    if phase.startswith("event-") or model=="event-draft":
        used=sum(cost for key,cost in charged.items() if key.startswith(("event-","compile-event-draft-")))
        if used+reserve>5:
            raise SystemExit("Reservation exceeds the $5 follow-up cap")
        # Owner's continuation of 27 November: at most $4 beyond the event charges on record then.
        if used+reserve>0.31413084+4:
            raise SystemExit("Reservation exceeds the $4 continuation cap")
        if phase.startswith("event-") and Path(f"results/event/{name}-{phase[6:]}.json").exists():
            return
    if phase.startswith("power-") or model=="power-draft":
        # Coordinator's power round: at most $2 beyond the ledger at its registration.
        used=sum(cost for key,cost in charged.items() if key.startswith(("power-","compile-power-draft-")))
        if used+reserve>2:
            raise SystemExit("Reservation exceeds the $2 power-round cap")
        if phase.startswith("power-") and Path(f"results/power/{phase[6:]}.json").exists():
            return
    if phase.startswith("decomp-") or model=="decomp-draft":
        # Coordinator's decomposition round, 28 November: at most $2 beyond the ledger at its registration.
        used=sum(cost for key,cost in charged.items() if key.startswith(("decomp-","compile-decomp-draft-")))
        if used+reserve>2:
            raise SystemExit("Reservation exceeds the $2 decomposition-round cap")
    log(limit,reserve,"reserved")
    env=dict(os.environ,UV_CACHE_DIR="E:/Flagships/_cache/uv",UV_OFFLINE="1",INTERP_GPU=gpu,
             INTERP_LIMIT=str(timeout),INTERP_CAUSAL=str(int(phase=="causal")),PYTHONUTF8="1",PYTHONIOENCODING="utf-8")
    start=time.monotonic()
    entry=(["typeset.py"] if phase=="compile" else ["cloud_modern.py","--model",model,"--phase",phase,"--ref",ref])
    if phase.startswith("event-"):
        entry[0]="cloud_event.py"
    if phase.startswith("power-"):
        entry=["cloud_power.py","--stage",phase[6:]]
    if phase.startswith("decomp-"):
        entry=["cloud_decomp.py","--stage",phase[7:]]
    proc=subprocess.run(["uv","run","--with","modal","python","-m","modal","run",*entry],env=env,capture_output=True)
    seconds=math.ceil(time.monotonic()-start)
    output=(proc.stdout+proc.stderr).decode("utf-8",errors="replace")
    Path("work",purpose+".log").write_text(output,encoding="utf-8")
    app=re.search(r"ap-[A-Za-z0-9]+",output)
    with Path("results/modern-apps.jsonl").open("a") as f:
        f.write(json.dumps(dict(purpose=purpose,app=app[0] if app else None,seconds=seconds,returncode=proc.returncode))+"\n")
    log(seconds,round(seconds*rate+0.002,6),"actual")
    print(filename,proc.returncode,seconds,flush=True)
    if proc.returncode:
        print(output[-2200:].encode("ascii","replace").decode(),flush=True)
        raise SystemExit(proc.returncode)


if __name__=="__main__":
    if len(sys.argv)>1:
        run(*sys.argv[1:])
    else:
        for model in GRID:
            run(model)

