"""Rule agreement and frozen behavioral trajectories from item-level outputs."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean, stdev
from assay import summary
from development import onset, rise, spearman

R = Path("results")

def explain(rows):
    items = [r for r in rows if r["kind"]=="story"]
    def choice(r):
        x,y = r["logits"]
        return None if x==y else r["objects"][int(y>x)]
    def agree(r, word):
        picked = choice(r)
        return 0.5 if picked is None or word is None else float(picked==word)
    lexical = []
    for template in range(3):
        counts = defaultdict(Counter)
        for r in items:
            if r["template"]!=template and choice(r) is not None:
                counts[tuple(sorted(r["objects"]))][choice(r)] += 1
        for r in items:
            if r["template"]==template:
                x,y=sorted(r["objects"])
                c=counts[(x,y)]
                lexical.append(agree(r,None if c[x]==c[y] else max((x,y),key=lambda w:c[w])))
    pairs=defaultdict(list)
    for r in items:
        pairs[r["pair"]].append(choice(r))
    s=summary(rows)
    return dict(n=len(items),correct=round(s["accuracy"]*len(items)),pairs=len(pairs),
        both=round(s["both_correct"]*len(pairs)),same=sum(a==b and a is not None for a,b in pairs.values()),
        keep=s["by"]["trade"]["0"]["accuracy"], trade=s["by"]["trade"]["1"]["accuracy"],
        passed=s["passed"],ties=sum(choice(r) is None for r in items),
        last=mean(agree(r,r["objects"][1]) for r in items),
        original=mean(agree(r,r["objects"][r["query"]]) for r in items),lexical=mean(lexical))

def main():
    def scale_order(p):
        record=json.loads(p.read_text())
        return record["parameters"],record["model"],record["step"]
    files=[R/"pilot.json",*sorted(R.glob("pythia-*-test.json")),*sorted(R.glob("tiny-*/step-12288.json")),
           *sorted((R/"scale").glob("*.json"),key=scale_order)]
    finals={str(p.relative_to(R).as_posix()):explain(json.loads(p.read_text())["rows"]) for p in files}
    curves={}
    for seed in (1701,1702,1703):
        log=json.loads((R/f"train-{seed}.json").read_text())
        curve=[]
        for item in log["history"]:
            p=R/f"tiny-{seed}"/f"step-{item['step']}.json"
            data=json.loads(p.read_text())
            s=summary(data["rows"])
            curve.append(dict(step=item["step"],loss=item["val_loss"],accuracy=s["accuracy"],
                        pair=s["both_correct"],passed=s["passed"]))
        steps=[v["step"] for v in curve]
        pairs=[v["pair"] for v in curve]
        curves[seed]=dict(points=curve,onset=onset(steps,[v["passed"] for v in curve]),
                          rise=rise(steps,pairs),pair_loss_rho=spearman(pairs,[v["loss"] for v in curve]))
    acc=[c["points"][-1]["accuracy"] for c in curves.values()]
    result=dict(finals=finals,tiny=curves,tiny_final=dict(mean=mean(acc),sd=stdev(acc),range=[min(acc),max(acc)]))
    (R/"behavior-v2.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(finals,indent=2))

if __name__=="__main__":
    main()
