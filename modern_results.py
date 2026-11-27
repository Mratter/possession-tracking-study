"""Rebuild the held-out audit and all modern statistics from saved measurements."""
import base64
import io
import json
import math
from pathlib import Path
import re

import numpy as np

from assay import ASSETS, PILOT, PILOT_SHA, encoded, margin, score, sha, summary
from modern_runs import GRID
from prompts import examples, copy_controls
from tinylm.model import Transformer

ROOT=Path("results")
OUT=ROOT/"modern"


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


def audit_rows():
    stories=list(examples("test"))
    pairs=len(stories)//2
    return [stories[2*round(i*(pairs-1)/9)+event] for i in range(10) for event in (0,1)]


def pilot_audit():
    import torch
    from tokenizers import Tokenizer
    torch.set_num_threads(2)
    assert sha(PILOT)==PILOT_SHA
    ck=torch.load(PILOT,map_location="cpu",weights_only=True,mmap=True)
    net=Transformer(ck["identity"]["config"])
    net.load_state_dict(ck["model"])
    selected={r["prompt"] for r in audit_rows()}
    rows=[r for r in encoded("test",Tokenizer.from_file(str(ASSETS/"tokenizer.json")),net.config["context"])
          if r["prompt"] in selected]
    score(net.eval(),rows,"cpu")
    write(OUT/"pilot-audit.json",dict(sha256=PILOT_SHA,rows=rows))


def causal(rec,behavior):
    sets=rec["sets"]
    h=max(h for l,h in rec["components"])
    assert len(sets)==100 and all(len({tuple(p) for p in s})==3 and sum(p[1]==h for p in s)==sum(p[1]==h for p in sets[0]) for s in sets)
    assert rec["revision"]==behavior["revision"]
    for split in ("discovery","test"):
        assert rec["items"][split]==[[r["pair"],r["trade"]] for r in examples(split)]
    def unpack(key,n):
        with np.load(io.BytesIO(base64.b64decode(rec[key])),allow_pickle=False) as a:
            raw=a["margins"]
        assert raw.shape==(n+4,384) and np.isfinite(raw).all()
        np.testing.assert_allclose(raw[-2:],raw[:2],atol=0.002,rtol=1e-4)
        return raw
    discovery=unpack("discovery",len(rec["components"]))
    order=np.argsort(-(discovery[0]-discovery[2:-2]).mean(1,dtype=np.float64),kind="stable")
    assert [rec["components"][i] for i in order[:3]]==sets[0]
    raw=unpack("test",200)
    rows=[r for r in behavior["rows"] if r["kind"]=="story"]
    np.testing.assert_allclose(raw[0],[margin(r) for r in rows],atol=0.002,rtol=1e-4)
    from re import sub
    by_prompt={r["prompt"]:r for r in rows}
    donor_margins=[]
    for r in rows:
        a,b=r["objects"]
        donor=sub(r"\b("+a+"|"+b+r")\b",lambda m:b if m[0]==a else a,r["prompt"])
        donor_margins.append(-margin(by_prompt[donor]))
    np.testing.assert_allclose(raw[1],donor_margins,atol=0.002,rtol=1e-4)
    contrast=(raw[0]-raw[1]).mean(dtype=np.float64)
    effects=(raw[0]-raw[2:-2]).mean(1,dtype=np.float64).reshape(2,100)
    patch,zero=effects[:,0]
    patch95,zero95=np.sort(effects[:,1:],axis=1)[:,94]
    recovery=patch/contrast if contrast>=0.1 else None
    event=unpack("event",100)
    np.testing.assert_allclose(event[0],raw[0],atol=0.002,rtol=1e-4)
    pairs={(r["pair"],r["trade"]):i for i,r in enumerate(rows)}
    np.testing.assert_allclose(event[1],[-raw[0,pairs[r["pair"],1-r["trade"]]] for r in rows],atol=0.002,rtol=1e-4)
    event_contrast=(event[0]-event[1]).mean(dtype=np.float64)
    event_drops=(event[0]-event[2:-2]).mean(axis=1,dtype=np.float64)
    passed=summary(behavior["rows"])["passed"]
    def outcomes(values):
        per_event=[int((values[i::2]>0).sum()) for i in (0,1)]
        both=int((values.reshape(-1,2)>0).all(axis=1).sum())
        template=np.array([r["template"] for r in rows])
        minimum=min(float(values[template==i].mean()) for i in range(3))
        return dict(keep=per_event[0],trade=per_event[1],both=both,
                    passed=bool(min(per_event)>=0.60*192 and both>=0.40*192 and minimum>0))
    return dict(after_zero=outcomes(raw[102]),after_patch=outcomes(raw[2]),
                after_event_patch=outcomes(event[2]),event=dict(contrast=event_contrast,patch=event_drops[0],random95=np.sort(event_drops[1:])[94],
                           recovery=event_drops[0]/event_contrast if event_contrast>=0.1 else None),
                selected=[f"L{l} MLP" if k==h else f"L{l} H{k}" for l,k in sets[0]],
        contrast=contrast,patch=patch,patch95=patch95,zero=zero,zero95=zero95,recovery=recovery,
        supported=bool(passed and recovery is not None and recovery>=0.5 and patch>patch95 and zero>zero95),
        endpoints_max_abs=float(abs(raw[-2:]-raw[:2]).max()))


def main(complete=True):
    v2=json.loads((ROOT/"behavior-v2.json").read_text())
    paths={"TinyLM 407 (pilot)":OUT/"pilot-audit.json"}
    for key in v2["finals"]:
        if key=="pilot.json":
            continue
        label=key.split("/")[-1].replace("-step143000","").replace(".json","")
        if key.startswith("tiny-"):
            label="TinyLM "+key.split("/")[0][5:]
        if label.startswith("pythia-") and label.endswith("-test"):
            label="pythia-14m-seed"+label.split("-")[1]
        paths[label]=ROOT/key
    expected=[dict(r,kind="story") for r in examples("test")]+[dict(r,kind="copy") for r in copy_controls("test")]
    modern={}
    mechanisms={}
    for name in GRID:
        label=name.split("/")[-1]
        path=OUT/"behavior"/(label+".json")
        if not path.exists() and not complete:
            continue
        rec=json.loads(path.read_text())
        assert rec["model"]==name and re.fullmatch("[a-f0-9]{40}",rec["revision"])
        for actual,item in zip(rec["rows"],expected,strict=True):
            assert all(actual[k]==v for k,v in item.items())
            assert len(set(actual["choices"]))==2 and all(map(math.isfinite,actual["logits"])) and 0<=actual["mass"]<=1
        modern[label]=summary(rec["rows"])
        paths[label]=path
        intervention=OUT/"causal"/(label+".json")
        if intervention.exists():
            mechanisms[label]=causal(json.loads(intervention.read_text()),rec)
    items=audit_rows()
    for label,path in paths.items():
        rows=json.loads(path.read_text())["rows"]
        indexed={r["prompt"]:r for r in rows}
        for item in items:
            row=indexed[item["prompt"]]
            assert row["objects"]==item["objects"] and row["target"]==item["target"]
            a,b=row["logits"]
            item.setdefault("choices",{})[label]="Tie" if a==b else row["objects"][int(b>a)]
    write(OUT/"audit.json",items)
    write(OUT/"summary.json",dict(models=modern,causal=mechanisms))
    for k,s in modern.items():
        print(k,*[round(s["by"]["trade"][str(i)]["accuracy"]*192) for i in (0,1)],round(s["both_correct"]*192),s["passed"])
    print(mechanisms)


if __name__=="__main__":
    import sys
    if "--pilot" in sys.argv:
        pilot_audit()
    main("--partial" not in sys.argv)
