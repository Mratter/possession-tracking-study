"""Compute within-family seed comparisons from the recorded final test interventions."""
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev
import json

import numpy as np

from tinylm.data import save_json


def correlation(x,y):
    if np.ptp(x)==0 or np.ptp(y)==0:
        return None
    return float(np.corrcoef(x,y)[0,1])


def overlap(left,right):
    a,b = set(map(tuple,left)),set(map(tuple,right))
    return len(a & b)/len(a | b)


def compare(family, seeds, step):
    scores, causal = {}, {}
    for seed in seeds:
        base = Path("results")
        path = base/f"{family}-{seed}-test.json" if family=="pythia" else base/f"tiny-{seed}"/f"step-{step}.json"
        scores[seed] = json.loads(path.read_text())["summary"]
        causal[seed] = json.loads((base/"causal"/f"{family}-{seed}"/f"step-{step}.json").read_text())
    accuracy = [r["accuracy"] for r in scores.values()]
    support = {s:bool(scores[s]["passed"] and c["recovery"] is not None and c["recovery"]>=0.5
                      and all(c[k]["selected"]>c[k]["random95"] for k in ("patch","zero")))
               for s,c in causal.items()}
    pairs = []
    for a,b in combinations(seeds,2):
        x,y = causal[a],causal[b]
        corr = [correlation(p,q) for p,q in zip(x["profiles"],y["profiles"],strict=True)]
        overlaps = [overlap(p,q) for p,q in zip([x["selected"],*x["random"]],[y["selected"],*y["random"]],strict=True)]
        valid = sorted(v for v in corr[1:] if v is not None)
        cutoff = float(np.quantile(valid,0.95,method="inverted_cdf")) if valid else None
        pairs.append(dict(seeds=[a,b],corr=corr[0],random_corr95=cutoff,random_corr=corr[1:],
                          overlap=overlaps[0],random_overlap95=sorted(overlaps[1:])[94],random_overlap=overlaps[1:],
                          above_random=corr[0] is not None and cutoff is not None and corr[0]>cutoff))
    record = dict(step=step,behavior=scores,final_accuracy_mean=mean(accuracy),final_accuracy_sd=stdev(accuracy),
                  final_accuracy_range=[min(accuracy),max(accuracy)],mechanism_supported=support,pairs=pairs,
                  universality_supported=all(support.values()) and all(p["above_random"] for p in pairs))
    save_json(Path("results")/f"{family}-comparison.json",record)
    print(family,record["final_accuracy_range"],"universality supported",record["universality_supported"])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("family",choices=("tiny","pythia"))
    family = parser.parse_args().family
    compare(family,(1,2,3),143000) if family=="pythia" else compare(family,(1701,1702,1703),12288)
