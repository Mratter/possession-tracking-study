"""Reconcile this screen's ten isolated Modal apps with the published billing report."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from decimal import Decimal
import modal

ledger = Path("E:/Flagships/_orchestrator/modal-ledger.csv")
# CLI app identifiers from the corresponding launch logs in chronological order.
apps = """ap-gSJvIhcuneIGgBPUEELb05 ap-ovyUZQ8KzVlHJKp4BhS9uX ap-a4u59dDebDkTkkMo4zb54O ap-zLtAsijIflsv7W2pSwBwn4 ap-1qU82V2Sgx4jmyPdtKyEdo ap-8e9KVbj3w0eCPhoqzEmTkg ap-K1aHedqerC1DqBMXEg2hbJ ap-DQLpIaKdHJeILWFVs73Lx7 ap-Tzu1Y0W3P4PM7oso61SpUn ap-ZVrOtAA5OnymmM5Leq5aAI""".split()
def main():
    with ledger.open(encoding="utf-8-sig",newline="") as f:
        records=[r for r in csv.DictReader(f) if r["project"]=="interp"]
    jobs=[r for r in records if r["status"]=="reserved"][:len(apps)]
    report=modal.Workspace.from_context().billing.report(start=datetime(2026,11,27,21,tzinfo=timezone.utc),
               end=datetime(2026,11,27,22,tzinfo=timezone.utc),resolution="h")
    rows=[]
    prior={r["purpose"]:r for r in records if r["status"]=="posted"}
    for app,job in zip(apps,jobs,strict=True):
        entry,=[x for x in report if x.object_id==app and x.description=="interp-possession-sweep"]
        rows.append(dict(app=app,purpose=job["purpose"],usd=str(entry.cost),
                         resources={k:str(v) for k,v in entry.cost_by_resource.items()}))
        if job["purpose"] not in prior or Decimal(prior[job["purpose"]]["usd_estimate"])!=entry.cost:
            elapsed=next(r["seconds"] for r in records if r["purpose"]==job["purpose"] and r["status"]=="actual")
            with ledger.open("a",newline="") as f:
                csv.writer(f).writerow([datetime.now(timezone.utc).isoformat(),"interp",job["purpose"],job["gpu"],
                                        elapsed,str(entry.cost),"posted"])
    Path("results/modal-billing.json").write_text(json.dumps(rows,indent=2)+"\n")
    print(sum(Decimal(r["usd"]) for r in rows))
if __name__=="__main__":
    main()
