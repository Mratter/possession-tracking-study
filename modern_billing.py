"""Add posted app charges to the ledger, retaining outstanding estimates."""
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import csv
import json
from pathlib import Path
import modal
from modern_runs import LEDGER

def main():
    launches=[json.loads(s) for s in Path("results/modern-apps.jsonl").read_text().splitlines()]
    with LEDGER.open(encoding="utf-8-sig",newline="") as f:
        ledger=[r for r in csv.DictReader(f) if r["project"]=="interp"]
    reservations={r["purpose"]:r for r in ledger if r["status"]=="reserved"}
    prior={r["purpose"]:r["usd_estimate"] for r in ledger if r["status"]=="posted"}
    begin=min(datetime.fromisoformat(reservations[a["purpose"]]["date"]) for a in launches)
    report=modal.Workspace.from_context().billing.report(start=begin.replace(minute=0,second=0,microsecond=0),
             end=datetime.now(timezone.utc)+timedelta(hours=1),resolution="h")
    receipts=[]
    for a in launches:
        purpose=a["purpose"]
        rows=[r for r in report if r.object_id==a["app"] and r.description in ("interp-modern-controls","interp-private-typeset","interp-event-paths","interp-event-power","interp-decomp")]
        if not rows:
            continue
        cost=sum(r.cost for r in rows)
        resources={}
        for r in rows:
            for k,v in r.cost_by_resource.items():
                resources[k]=resources.get(k,Decimal(0))+v
        receipts.append(dict(purpose=purpose,app=a["app"],usd=str(cost),resources={k:str(v) for k,v in resources.items()}))
        if purpose not in prior or Decimal(prior[purpose])!=cost:
            with LEDGER.open("a",encoding="utf-8",newline="") as f:
                csv.writer(f).writerow([datetime.now(timezone.utc).isoformat(),"interp",purpose,reservations[purpose]["gpu"],
                                        a["seconds"],str(cost),"posted"])
    Path("results/modern/billing.json").write_text(json.dumps(receipts,indent=2)+"\n")
    print(len(receipts),"posted of",len(launches),sum(Decimal(r["usd"]) for r in receipts))

if __name__=="__main__":
    main()

