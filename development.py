"""Score the registered TinyLM trajectories after all three training records exist."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from assay import evaluate, sha
from compare import compare, correlation
from intervene import run as intervene
from run_seeds import MARKS, SEEDS, STEPS
from tinylm.data import save_json


def onset(steps, passed):
    for i in range(len(steps)-1):
        if passed[i] and passed[i+1]:
            return dict(interval=[steps[i-1] if i else None,steps[i]],
                        later_failures=[s for s,p in zip(steps[i+2:],passed[i+2:]) if not p])
    return None


def rise(steps, values):
    if any(v is None for v in values) or values[-1]<=values[0]:
        return None
    crossings = []
    for fraction in (0.2,0.8):
        threshold = values[0]+fraction*(values[-1]-values[0])
        crossings.append(next(i for i,v in enumerate(values) if v>=threshold))
    a,b = crossings
    return dict(lower_interval=[steps[a-1],steps[a]],upper_interval=[steps[b-1],steps[b]],
                shape="abrupt at sampled resolution" if b-a<=1 else "gradual",
                decreasing_intervals=[[steps[i-1],steps[i]] for i in range(1,len(steps)) if values[i]<values[i-1]])


def ranks(values):
    a = np.asarray(values)
    return [1+(a<v).sum()+((a==v).sum()-1)/2 for v in a]


def spearman(x,y):
    paired = [(a,b) for a,b in zip(x,y,strict=True) if a is not None and b is not None]
    if len(paired)<2:
        return None
    a,b = zip(*paired)
    return correlation(ranks(a),ranks(b))


def analyze(seed, training, device):
    behavior = Path(f"results/tiny-{seed}")
    causal = Path(f"results/causal/tiny-{seed}")
    steps = [0,*MARKS]
    # The last-checkpoint discovery ranking must be written before testing earlier snapshots.
    for step in [STEPS,*steps[:-1]]:
        weights = Path(f"runs/{seed}/step-{step:07}.pt")
        digest = sha(weights)
        assert digest == training["weights_sha256"][weights.name]
        record = causal/f"step-{step}.json"
        if not record.exists():
            intervene("tiny",seed,step,device)
        assert json.loads(record.read_text())["weights_sha256"]==digest
        for family in (False, True):
            filename = f"step-{step}" + ("-family" if family else "") + ".json"
            output = behavior/filename
            if not output.exists():
                evaluate(weights,"test",output,device,family)
            assert json.loads(output.read_text())["sha256"]==digest
    curve = []
    for row in training["history"]:
        step = row["step"]
        b = json.loads((behavior/f"step-{step}.json").read_text())["summary"]
        c = json.loads((causal/f"step-{step}.json").read_text())
        family = json.loads((behavior/f"step-{step}-family.json").read_text())["summary"]
        curve.append(dict(step=step,tokens=row["tokens"],loss=row["val_loss"],behavior=b,family=family,
                          contrast=c["contrast"],patch=c["patch"],recovery=c["recovery"],
                          mechanism_pass=c["recovery"] is not None and c["recovery"]>=0.5 and c["patch"]["selected"]>c["patch"]["random95"]))
    assert [r["step"] for r in curve]==steps
    pairs = [r["behavior"]["both_correct"] for r in curve]
    recovery = [r["recovery"] for r in curve]
    losses = [r["loss"] for r in curve]
    behavior_onset = onset(steps,[r["behavior"]["passed"] for r in curve])
    mechanism_onset = onset(steps,[r["mechanism_pass"] for r in curve])
    order = None
    if behavior_onset and mechanism_onset:
        b0,b1 = behavior_onset["interval"]
        m0,m1 = mechanism_onset["interval"]
        order = "unresolved"
        if m0 is not None and b1<=m0:
            order = "behavior first"
        if b0 is not None and m1<=b0:
            order = "mechanism first"
    save_json(behavior/"trajectory.json",dict(seed=seed,curve=curve,behavior_onset=behavior_onset,
              mechanism_onset=mechanism_onset,order=order,behavior_rise=rise(steps,pairs),
              mechanism_rise=rise(steps,recovery),pair_loss_rho=spearman(pairs,losses),
              recovery_loss_rho=spearman(recovery,losses)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.device=="cuda":
        from run_seeds import free_gpu
        free,load = free_gpu()
        if free<3000 or load>35:
            raise SystemExit(f"Shared GPU busy ({free} MiB free, {load}% load). Run on CPU or retry.")
        torch.backends.cuda.matmul.allow_tf32 = False
    assert onset([0,1,2,3],[False,True,True,False])==dict(interval=[0,1],later_failures=[3])
    assert rise([0,1,2],[0,1,1])["shape"]=="abrupt at sampled resolution"
    assert np.isclose(spearman([1,2,2,3],[3,2,2,1]),-1)
    records = [json.loads(Path(f"results/train-{s}.json").read_text()) for s in SEEDS]
    assert all(r["completed"] and r["history"][-1]["step"]==STEPS for r in records)
    for s,r in zip(SEEDS,records):
        analyze(s,r,args.device)
    compare("tiny",SEEDS,STEPS)
