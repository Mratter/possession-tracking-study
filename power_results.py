"""Selection and scoring for the powered search (PROTOCOL.md, 'Power, joint positions and route search')."""
import json
import sys
import numpy as np
from event_results import ROOT, array

FOLDER = ROOT/"results/power"
N_BOOT = 2000


def load(stage):
    return json.loads((FOLDER/f"{stage}.json").read_text())


def edge_plan():
    return json.loads((ROOT/"results/event/Qwen2.5-1.5B-edge-discovery.json").read_text())["templates"]


def select():
    screen = load("screen")
    plan = edge_plan()
    new, union = {}, set()
    for t,groups in screen["templates"].items():
        effect = np.mean([(np.array(g["clean"])-array(g["screen"])).mean(-1) for g in groups],axis=0)  # (L,H)
        L,H = effect.shape
        frozen = {(l,h) for l,p,h in plan[t]["senders"]+plan[t]["receivers"]}
        order = sorted(((l,h) for l in range(L) for h in range(H)),key=lambda u:(-effect[u],u))
        new[t] = [list(u) for u in order if u not in frozen][:8]
        union |= {(l,h) for l,p,h in plan[t]["senders"]+plan[t]["receivers"]} | set(map(tuple,new[t]))
        print(t,"new heads",[(u,round(float(effect[tuple(u)]),3)) for u in new[t]])
        print(t,"frozen senders' screen effects",[((l,h),round(float(effect[l,h]),3)) for l,p,h in plan[t]["senders"]])
    sel = dict(new=new,union=sorted(map(list,union)),lexicon=screen["lexicon"])
    (FOLDER/"selection.json").write_text(json.dumps(sel,indent=2)+"\n")
    return sel


class Pairs:
    """Item margins pooled over groups; bootstrap resamples keep/trade pairs."""
    def __init__(self, cleans):
        self.clean = np.concatenate([np.array(c) for c in cleans])
        n = len(self.clean)
        self.partner = np.concatenate([(np.arange(len(c))^1) + off for c,off in zip(cleans,np.cumsum([0]+[len(c) for c in cleans[:-1]]))])
        self.donor = -self.clean[self.partner]
        self.pair = np.concatenate([np.arange(len(c))//2 + off//2 for c,off in zip(cleans,np.cumsum([0]+[len(c) for c in cleans[:-1]]))])
        self.npairs = n//2
        rng = np.random.default_rng(20261129)
        self.boot = rng.integers(0,self.npairs,(N_BOOT,self.npairs))
        self.B = float((self.clean-self.donor).mean())

    def sums(self, values):
        return np.bincount(self.pair,weights=values,minlength=self.npairs)

    def ratio(self, numerator_rows):
        num, den = self.sums(numerator_rows), self.sums(self.clean-self.donor)
        point = num.sum()/den.sum()
        bs = num[self.boot].sum(1)/den[self.boot].sum(1)
        return dict(value=float(point),ci=[float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))])

    def recovery(self, patched):
        return self.ratio(self.clean-patched)

    def remaining(self, clamp):
        return self.ratio(clamp+clamp[self.partner])


def circuit(pairs, route, clamp):
    """route, clamp: (40, n) pooled margins; set 0 is the selected circuit."""
    effect = (pairs.clean-route).mean(1)
    remaining = (clamp+clamp[:,pairs.partner]).mean(1)
    removed = pairs.B-remaining
    e95, c95 = float(sorted(effect[1:])[37]), float(sorted(removed[1:])[37])
    rec, rem = pairs.recovery(route[0]), pairs.remaining(clamp[0])
    return dict(contrast=pairs.B,recovery=rec,remaining=rem,effect=float(effect[0]),effect95=e95,
                removed=float(removed[0]),removed95=c95,
                passed=bool(pairs.B>=.1 and rec["value"]>=.5 and abs(rem["value"])<=.2 and effect[0]>e95 and removed[0]>c95))


def pooled(groups, key, field):
    return np.concatenate([array(g[key][field]) if key else array(g[field]) for g in groups],axis=-1)


def score():
    out = dict(maps={},joint={},circuits={},long={})
    circ = load("circuits")
    sel = json.loads((FOLDER/"selection.json").read_text())
    lines = [json.loads(s) for s in (FOLDER/"maps.jsonl").read_text().splitlines()] if (FOLDER/"maps.jsonl").exists() else []
    if lines:
        assert lines[0]["lexicon"]==circ["lexicon"]
    by_prompt = {p:c for t in circ["templates"] for g in circ["templates"][t] for p,c in zip(g["prompts"],g["clean"])}
    out["map_groups"] = [[x["names"],x["nouns"]] for x in lines[1:]]
    for t in (("0","2") if lines else ()):
        groups = [x["templates"][t] for x in lines[1:]]
        for g in groups:
            np.testing.assert_allclose(g["clean"],[by_prompt[p] for p in g["prompts"]],atol=.002)
        lengths = {len(g["tokens"]) for g in groups}
        verbs = {g["verb"] for g in groups}
        assert len(lengths)==1 and len(verbs)==1, (lengths,verbs)
        g0 = groups[0]
        pairs = Pairs([g["clean"] for g in groups])
        raw = pooled(groups,None,"event_map")   # (L, T-verb, n)
        L,P,n = raw.shape
        query = np.concatenate([np.array([r["query"] for r in _rows(g)]) for g in groups])
        diff = pairs.clean-raw
        qual = (diff.mean(2)>=.5*pairs.B)
        for q in (0,1):
            qual &= diff[:,:,query==q].mean(2)>0
        cells = {}
        for l in range(L):
            for p in (0,P-1):
                cells[f"{l},{p}"] = pairs.recovery(raw[l,p])
        interior = [(l,p) for l in range(L) for p in range(1,P-1)]
        best = max(interior,key=lambda c:diff[c].mean())
        # bootstrap distribution of the first final-token block with >=50% mean recovery
        num = np.stack([pairs.sums(diff[l,-1]) for l in range(L)])
        den = pairs.sums(pairs.clean-pairs.donor)
        bs = num[:,pairs.boot].sum(2)/den[pairs.boot].sum(1)
        first = [int(np.flatnonzero(col>=.5)[0]) if (col>=.5).any() else None for col in bs.T]
        firsts = [f for f in first if f is not None]
        readout = {}
        for key,partner in (("query_final",2),("noun_final",4)):
            r = pooled(groups,None,key)  # (L, n)
            part = np.concatenate([(np.arange(len(g["clean"]))^partner) + i*len(g["clean"]) for i,g in enumerate(groups)])
            donor = -pairs.clean[part]
            B = (pairs.clean-donor).mean()
            rec = (pairs.clean-r).mean(1)/B
            readout[key] = dict(contrast=float(B),recovery=rec.tolist(),first50=int(np.flatnonzero(rec>=.5)[0]))
        out["maps"][t] = dict(pairs=pairs.npairs,groups=len(groups),contrast=pairs.B,tokens=g0["tokens"],verb=g0["verb"],name=g0["name"],
            clean_pairs=int((np.minimum(pairs.clean,pairs.clean[pairs.partner])>0).sum()//2),
            verb_blocks=np.flatnonzero(qual[:,0]).tolist(),final_blocks=np.flatnonzero(qual[:,-1]).tolist(),
            interior_cells=int(qual[:,1:-1].sum()),best_interior=dict(block=best[0],position=best[1]+g0["verb"],
            token=g0["tokens"][best[1]+g0["verb"]],**pairs.recovery(raw[best])),
            first_final50_ci=[int(np.percentile(firsts,2.5)),int(np.percentile(firsts,97.5))],first_final50_undefined=len(first)-len(firsts),
            verb_final_cells=cells,readout=readout)
        names = groups[0]["joint"]["names"]
        jraw = np.concatenate([array(g["joint"]["raw"]) for g in groups],axis=-1)   # (L, S, n)
        table = {}
        for s,name in enumerate(names):
            d = pairs.clean-jraw[:,s]
            ok = (d.mean(1)>=.5*pairs.B)
            for q in (0,1):
                ok &= d[:,query==q].mean(1)>0
            table[name] = dict(positions=len(groups[0]["joint"]["positions"][s]),qualifies=ok.tolist(),
                               recovery=[pairs.recovery(jraw[l,s]) for l in range(L)])
        smallest = []
        for l in range(L):
            q = [nm for nm in names if table[nm]["qualifies"][l]]
            smallest.append(min(q,key=lambda nm:(table[nm]["positions"],names.index(nm))) if q else None)
        out["joint"][t] = dict(sets=table,smallest=smallest)
    for t in ("0","2"):
        cg = circ["templates"][t]
        cp = Pairs([g["clean"] for g in cg])
        ve = circuit(cp,pooled(cg,"verb_edge","path_raw"),pooled(cg,"verb_edge","clamp_raw"))
        full = np.concatenate([g["verb_edge"]["full_path"] for g in cg])
        np.testing.assert_allclose(pooled(cg,"verb_edge","path_raw")[0],full,atol=.002)
        for g in cg:
            assert g["verb_edge"]["sets"]==cg[0]["verb_edge"]["sets"]
            for k in ("strict_verb","strict_all","extended"):
                assert g[k]["sets"]==cg[0][k]["sets"]
        res = dict(verb_edge=ve,senders=cg[0]["verb_edge"]["senders"],receivers=cg[0]["verb_edge"]["receivers"],new=sel["new"][t])
        for k in ("strict_verb","strict_all","extended"):
            res[k] = circuit(cp,pooled(cg,k,"route"),pooled(cg,k,"clamp"))
        out["circuits"][t] = res
    lg = load("long")
    assert sorted(map(tuple,lg["sets"][0]))==sorted(map(tuple,sel["union"]))
    for cell,groups in lg["cells"].items():
        p = Pairs([g["clean"] for g in groups])
        out["long"][cell] = dict(pairs=p.npairs,clean_pairs=int((np.minimum(p.clean,p.clean[p.partner])>0).sum()//2),
                                 **circuit(p,pooled(groups,None,"patch"),pooled(groups,None,"clamp")))
    out["union"] = sel["union"]
    out["extended_support"] = all(out["circuits"][t]["extended"]["passed"] for t in out["circuits"])
    return out


def _rows(g):
    from itertools import product
    return [dict(query=q) for n,o,q,e in product(range(2),repeat=4)]


def fmt(r):
    return f"{100*r['value']:.1f}% [{100*r['ci'][0]:.1f}, {100*r['ci'][1]:.1f}]"


if __name__=="__main__":
    if sys.argv[1:]==["select"]:
        select()
    else:
        s = score()
        (FOLDER/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n")
        for t,m in s["maps"].items():
            print("map",t,m["pairs"],"pairs contrast",round(m["contrast"],3),"clean pairs",m["clean_pairs"],"verb",m["verb_blocks"],"final",m["final_blocks"],
                  "interior",m["interior_cells"],"first50 CI",m["first_final50_ci"],"best interior",m["best_interior"]["block"],m["best_interior"]["token"],fmt(m["best_interior"]),
                  "readout first50",{k:v["first50"] for k,v in m["readout"].items()})
            print(" smallest joint set by block",list(enumerate(s["joint"][t]["smallest"])))
        for t,c in s["circuits"].items():
            for k in ("verb_edge","strict_verb","strict_all","extended"):
                r = c[k]
                print(t,k,"rec",fmt(r["recovery"]),"rem",fmt(r["remaining"]),"eff/95",round(r["effect"],3),round(r["effect95"],3),
                      "removed/95",round(r["removed"],3),round(r["removed95"],3),"pass",r["passed"])
        for cell,r in s["long"].items():
            print("long",cell,r["pairs"],"clean pairs",r["clean_pairs"],"rec",fmt(r["recovery"]),"rem",fmt(r["remaining"]),
                  "eff/95",round(r["effect"],3),round(r["effect95"],3),"removed/95",round(r["removed"],3),round(r["removed95"],3),"pass",r["passed"])
