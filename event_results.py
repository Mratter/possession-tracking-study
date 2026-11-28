"""Replay the predeclared criteria from the event experiment's item margins."""
from pathlib import Path
import base64
import io
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
FOLDER = ROOT / "results/event"
PRIMARY = "Qwen2.5-1.5B"
SMALL = "Qwen2.5-0.5B"
OTHER = "SmolLM2-1.7B"


def array(value):
    with np.load(io.BytesIO(base64.b64decode(value)),allow_pickle=False) as f:
        data = f["values"]
    assert np.isfinite(data).all()
    return data.astype(np.float64)


def read(model, phase, split):
    return json.loads((FOLDER/f"{model}-{phase}-{split}.json").read_text())


def ratio(x,denom):
    return float(x/denom) if denom >= .1 else None


def baseline(r):
    clean,donor = np.array(r["clean"]),np.array(r["donor"])
    assert clean.shape==donor.shape==(16,) and np.isfinite(clean).all()
    np.testing.assert_array_equal(donor,-clean[np.arange(16)^1])
    assert len({row["prompt"] for row in r["rows"]})==16
    assert all(len(tokens)==len(r["tokens"][0]) for tokens in r["tokens"])
    assert r["replay_error"]<.002
    for i,row in enumerate(r["rows"]):
        assert row["target"]==row["query"]^row["trade"]
        assert row["objects"]==r["rows"][i^1]["objects"] and row["query"]==r["rows"][i^1]["query"]
    return clean,float((clean-donor).mean())


def map_stats(r):
    clean,B = baseline(r)
    raw = array(r["raw"])
    T = len(r["tokens"][0])
    assert raw.shape==(r["layers"],T,len(clean))
    np.testing.assert_allclose(raw[-1,-1],r["donor"],atol=.002)
    np.testing.assert_allclose(raw[:,:r["verb"]],np.broadcast_to(clean,raw[:,:r["verb"]].shape),atol=.002)
    l,p = r["anchor"]
    diff = clean-raw
    qmask = np.array([row["query"] for row in r["rows"]])
    effect = float(diff[l,p].mean())
    qgroups = [float(diff[l,p,qmask==i].mean()) for i in (0,1)]
    qualifies = (diff.mean(2)>=.5*B) & (B>=.1)
    for i in (0,1):
        qualifies &= diff[:,:,qmask==i].mean(2)>0
    if r["qualified"] is not None:
        sites = [(a,b) for a in range(r["layers"]) for b in range(r["verb"]+1,T-1)]
        passed = [site for site in sites if qualifies[site]]
        assert bool(passed)==r["qualified"]
        assert (l,p)==(passed[0] if passed else max(sites,key=lambda site:diff[site].mean()))
    qd = np.array(r["query_donor"])
    np.testing.assert_array_equal(qd,-clean[np.arange(16)^2])
    qb = float((clean-qd).mean())
    qe = float((clean-np.array(r["query_patch"])).mean())
    qr = ratio(qe,qb)
    return dict(anchor=[l,p],token=r["tokens"][0][p],verb=r["verb"],query=r["name"],
                verb_blocks=np.flatnonzero(qualifies[:,r["verb"]]).tolist(),
                final_blocks=np.flatnonzero(qualifies[:,-1]).tolist(),
                interior_cells=int(qualifies[:,r["verb"]+1:-1].sum()),
                depth=r["layers"],tokens=T,contrast=B,mean_effect=effect,recovery=ratio(effect,B),
                per_query=qgroups,donor_choices=int((raw[l,p]<0).sum()),event_pass=bool(qualifies[l,p]),
                query_contrast=qb,query_effect=qe,query_recovery=qr,
                joint_pass=bool(qualifies[l,p] and p>=r["name"] and qr is not None and qr>=.5),
                clean_pairs=int((np.minimum(clean[::2],clean[1::2])>0).sum()))


def path_stats(r):
    clean,B = baseline(r)
    raw,clamp = array(r["path_raw"]),array(r["clamp_raw"])
    assert raw.shape==clamp.shape==(40,16)
    assert r["sets"][0]==[r["senders"],r["receivers"]]
    for choices in r["sets"]:
        for units,expected in zip(choices,r["sets"][0]):
            roles = lambda s:sorted((p,h==r["heads"]) for l,p,h in s)
            assert roles(units)==roles(expected) and len(set(map(tuple,units)))==len(units)
    effect = (clean-raw).mean(1)
    remaining = (clamp+clamp[:,np.arange(16)^1]).mean(1)
    removed = B-remaining
    e95 = float(sorted(effect[1:])[37])
    c95 = float(sorted(removed[1:])[37])
    stats=dict(anchor=r["anchor"],contrast=B,senders=r["senders"],receivers=r["receivers"],collisions=r["collisions"],
                path_effect=float(effect[0]),path95=e95,recovery=ratio(effect[0],B),
                remaining=ratio(remaining[0],B),removed=float(removed[0]),removed95=c95,
                clamped_mean=float(clamp[0].mean()),passed=bool(B>=.1 and effect[0]>=.5*B and
                abs(remaining[0])<=.2*B and effect[0]>e95 and removed[0]>c95))
    if "sender_joint_raw" in r:
        x=(clean-array(r["sender_joint_raw"])).mean(1)
        stats.update(sender_joint_effect=float(x[0]),sender_joint_recovery=ratio(x[0],B),
                     sender_joint_random95=float(sorted(x[1:])[37]))
    return stats


def windows():
    result = {}
    for t,r in read(PRIMARY,"map","discovery")["templates"].items():
        clean,B = baseline(r)
        d = clean-array(r["raw"])
        sufficient = (d.mean(2)>=.5*B) & (B>=.1)
        for q in (0,1):
            sufficient &= d[:,:,[i for i,row in enumerate(r["rows"]) if row["query"]==q]].mean(2)>0
        last = int(np.flatnonzero(sufficient[:,-1])[0])
        first = int(np.flatnonzero(sufficient[:last,r["verb"]])[-1])
        result[t]=dict(window=[first,last],layers=r["layers"])
    return result


def answer_stats(r,control):
    clean,B=baseline(r)
    np.testing.assert_allclose(clean,control["clean"],atol=.002)
    query=array(control["query_raw"])
    noun=array(control["noun_final_raw"])
    event=array(r["raw"])
    assert query.shape==event.shape and noun.shape==event[:,-1].shape
    l,p=r["anchor"]
    np.testing.assert_allclose(query[l,p],r["query_patch"],atol=.002)
    groups=np.array([row["query"] for row in r["rows"]])
    joint=np.ones(len(noun),dtype=bool)
    profiles={}
    for key,raw,partner in (("event",event[:,-1],1),("query",query[:,-1],2),("noun",noun,4)):
        donor=-clean[np.arange(len(clean))^partner]
        np.testing.assert_allclose(raw[-1],donor,atol=.002)
        contrast=(clean-donor).mean()
        delta=clean-raw
        enough=(delta.mean(1)>=.5*contrast) & (contrast>=.1)
        for q in (0,1):
            enough &= delta[:,groups==q].mean(1)>0
        joint &= enough
        profiles[key]=np.flatnonzero(enough).tolist()
    return dict(blocks=np.flatnonzero(joint).tolist(),by_donor=profiles)


def verify_paths(phase):
    discovered = read(PRIMARY,phase,"discovery")["templates"]
    stats = {}
    for r in discovered.values():
        clean,_ = baseline(r)
        for stage in ("sender","receiver"):
            raw = array(r[stage+"_raw"])
            ranking = np.argsort(-(clean-raw).mean(1),kind="stable")[:4]
            assert [r[stage+"_pool"][i] for i in ranking]==r[stage+"s"]
    for model in (PRIMARY,SMALL):
        data = read(model,phase,"fresh")
        assert data["revision"]==read(model,"map","fresh")["revision"]
        stats[model]={t:path_stats(r) for t,r in data["templates"].items()}
        for t,r in data["templates"].items():
            ref = read(model,"map","fresh")["templates"][t]
            np.testing.assert_allclose(r["clean"],ref["clean"],atol=.002)
            if phase=="edge":
                for field in ("path","clamp"):
                    np.testing.assert_allclose(array(r[field+"_raw"])[0],r["full_"+field],atol=.002)
            original=discovered[t]
            def scale(n,a,b):
                return int(np.floor(n*(b-1)/(a-1)+.5))
            for stage,collisions in zip(("senders","receivers"),r["collisions"]):
                mapped=set()
                for l,p,h in original[stage]:
                    position=(len(r["tokens"][0])-1 if p==len(original["tokens"][0])-1 else
                              r["verb"] if p==original["verb"] else r["anchor"][1])
                    block=scale(l,original["layers"],r["layers"])
                    if phase=="edge" and stage=="receivers":
                        block=max(block,r["window"][1]+1)
                    mapped.add((block,position,r["heads"] if h==original["heads"]
                                else scale(h,original["heads"],r["heads"])))
                assert mapped==set(map(tuple,r[stage])) and collisions==4-len(mapped)
    return stats


def summarize():
    summary = dict(maps={},paths=verify_paths("paths"),edges=verify_paths("edge"))
    assert windows()==json.loads((FOLDER/"windows.json").read_text())
    for model,split in [(PRIMARY,"discovery"),(PRIMARY,"fresh"),(SMALL,"fresh"),(OTHER,"fresh")]:
        data = read(model,"map",split)
        prior = json.loads((ROOT/f"results/modern/behavior/{model}.json").read_text())
        assert data["revision"]==prior["revision"]
        key = model+" "+split
        summary["maps"][key]={t:map_stats(r) for t,r in data["templates"].items()}
        controls = data if model==OTHER else read(model,"edge",split)
        for t,r in data["templates"].items():
            summary["maps"][key][t]["readout"]=answer_stats(r,controls["templates"][t])
            anchor=read(PRIMARY,"map","discovery")["templates"][t]
            l,p=anchor["anchor"]
            assert r["anchor"]==[int(np.floor(l*(r["layers"]-1)/(anchor["layers"]-1)+.5)),
                                 len(r["tokens"][0])-len(anchor["tokens"][0])+p]
            expected={"bag","doll"} if split=="discovery" else {"ring","coin"}
            for row in r["rows"]:
                assert set(row["objects"])==expected
                names=("Sam","Anna") if split=="discovery" else ("Rose","John")
                assert all(name in row["prompt"] for name in names)
    summary["family_transfer"] = all(r["event_pass"] for r in summary["maps"][OTHER+" fresh"].values())
    summary["circuit_support"] = {key:all(r["passed"] for r in summary[key][PRIMARY].values()) for key in ("paths","edges")}
    return summary


if __name__=="__main__":
    data=summarize()
    (FOLDER/"summary.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    for key,group in data["maps"].items():
        print(key,[(r["anchor"],r["token"],r["recovery"]) for r in group.values()])
    for key,group in data["paths"].items():
        print(key,[(r["recovery"],r["remaining"],r["passed"]) for r in group.values()])
