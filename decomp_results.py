"""Ranking, random sets and curves for the final-position decomposition (PROTOCOL.md, secondary analysis)."""
import json
import random
import sys
import numpy as np
from event_results import ROOT, array

FOLDER = ROOT/"results/decomp"
K = [1,2,4,8,16,32,64,221]
L, H, FIRST = 28, 12, 11
POOL = [(l,h) for l in range(FIRST,L) for h in range(H+1)]
N_BOOT = 2000


def lines(stage):
    return [json.loads(s) for s in (FOLDER/f"{stage}.jsonl").read_text().splitlines()]


def name(u):
    l,h = u
    return f"B{l} MLP" if h==H else f"B{l} H{h}"


def plan():
    rank = lines("rank")
    groups = rank[1:]
    assert len(groups)==4 and len(POOL)==221
    out = dict(ranking={},sets={},positions=None)
    rng = random.Random(20261201)
    randoms = {k:[sorted(rng.sample(POOL,k)) for _ in range(39)] for k in K[:-1]}
    for t in ("0","2"):
        eff = np.mean([(np.array(g["templates"][t]["clean"])-array(g["templates"][t]["single"])).mean(1) for g in groups],axis=0)
        order = sorted(range(len(POOL)),key=lambda i:(-eff[i],POOL[i]))
        ranked = [POOL[i] for i in order]
        out["ranking"][t] = [[list(POOL[i]),float(eff[i])] for i in order]
        out["sets"][t] = [[list(u) for u in ranked[:k]] for k in K]+[[list(u) for u in s] for k in K[:-1] for s in randoms[k]]
        print(t,"top 16",[(name(POOL[i]),round(float(eff[i]),3)) for i in order[:16]])
    pos = [g["templates"]["0"]["positions"] for g in groups]
    raw = np.concatenate([array(p["raw"]) for p in pos],axis=-1)  # (blocks, 7, H, rows)
    clean = np.concatenate([g["templates"]["0"]["clean"] for g in groups])
    eff = (clean-raw).mean(-1)
    tokens = groups[0]["templates"]["0"]["tokens"]
    idx = sorted(np.ndindex(eff.shape),key=lambda i:-eff[i])[:12]
    out["positions"] = [dict(block=pos[0]["blocks"][b],position=pos[0]["positions"][p],token=tokens[pos[0]["positions"][p]],
                             head=int(h),effect=float(eff[b,p,h])) for b,p,h in idx]
    B = float((clean+clean[(np.arange(len(clean))^1)]).mean())
    out["positions_contrast"] = B
    print("position heads",[(o["block"],o["token"],o["head"],round(o["effect"],3)) for o in out["positions"]],"contrast",round(B,3))
    (FOLDER/"plan.json").write_text(json.dumps(out,indent=1)+"\n")


class Curve:
    def __init__(self, groups, t):
        self.clean = np.concatenate([g["templates"][t]["clean"] for g in groups])
        trade = np.concatenate([g["templates"][t]["trade"] for g in groups]).astype(bool)
        self.m = np.concatenate([array(g["templates"][t]["sets_margins"]) for g in groups],axis=-1)
        n = len(self.clean)
        partner = np.arange(n)^1
        self.donor = -self.clean[partner]
        self.keep = np.flatnonzero(~trade)
        self.trade = self.keep^1
        assert (trade[self.trade]).all()
        self.npairs = len(self.keep)
        self.boot = np.random.default_rng(20261129).integers(0,self.npairs,(N_BOOT,self.npairs))

    def parts(self, m):
        """Per-pair numerators/denominators: sufficiency on keep rows, necessity on trade rows."""
        k,t = self.keep,self.trade
        return ((self.clean[k]-m[...,k]),(self.clean[k]-self.donor[k]),(m[...,t]-self.donor[t]),(self.clean[t]-self.donor[t]))

    def ratios(self, m, idx=None):
        a,b,c,d = self.parts(m)
        if idx is None:
            return a.sum(-1)/b.sum(), c.sum(-1)/d.sum()
        return a[...,idx].sum(-1)/b[idx].sum(-1), c[...,idx].sum(-1)/d[idx].sum(-1)


def first(curve, ok):
    hit = np.flatnonzero(ok(curve))
    return K[hit[0]] if len(hit) else None


def score():
    rows = lines("curves")
    groups = rows[1:]
    p = json.loads((FOLDER/"plan.json").read_text())
    out = dict(groups=len(groups),pairs=None,templates={})
    for t in ("0","2"):
        c = Curve(groups,t)
        assert c.m.shape[0]==len(p["sets"][t])==len(K)+39*(len(K)-1)
        top = c.m[:len(K)]
        rnd = c.m[len(K):].reshape(len(K)-1,39,-1)
        rec,rem = c.ratios(top)
        rrec,rrem = c.ratios(rnd)                                   # (7,39)
        # the full pool has only one possible set; random equals ranked there
        rmed = np.append(np.median(rrec,1),rec[-1]); r95 = np.append(np.sort(rrec,1)[:,37],rec[-1])
        mmed = np.append(np.median(rrem,1),rem[-1]); m05 = np.append(np.sort(rrem,1)[:,1],rem[-1])
        brec,brem = c.ratios(top,c.boot)                              # (K, boot)
        ci = lambda x:[float(np.percentile(x,2.5)),float(np.percentile(x,97.5))]
        k50b = [first(brec[:,i],lambda x:x>=.5) for i in range(N_BOOT)]
        k20b = [first(brem[:,i],lambda x:x<=.2) for i in range(N_BOOT)]
        def kci(ks):
            vals = [k for k in ks if k is not None]
            return dict(range=[int(np.percentile(vals,2.5)),int(np.percentile(vals,97.5))] if vals else None,
                        undefined=len(ks)-len(vals))
        k50, k20 = first(rec,lambda x:x>=.5), first(rem,lambda x:x<=.2)
        ranked = [tuple(u) for u,e in p["ranking"][t]]
        def describe(k):
            if k is None:
                return None
            units = ranked[:k]
            return dict(mlps=sum(h==H for l,h in units),heads=sum(h<H for l,h in units),
                        blocks=sorted({l for l,h in units}),units=[name(u) for u in units])
        out["pairs"] = c.npairs
        out["templates"][t] = dict(
            contrast_keep=float(c.parts(top)[1].mean()),
            curve=[dict(k=k,recovery=float(rec[i]),recovery_ci=ci(brec[i]),random_median=float(rmed[i]),random95=float(r95[i]),
                        remaining=float(rem[i]),remaining_ci=ci(brem[i]),random_remaining_median=float(mmed[i]),random_remaining_best5=float(m05[i]))
                   for i,k in enumerate(K)],
            k50=k50,k50_boot=kci(k50b),k50_random_median=first(rmed,lambda x:x>=.5),k50_random95=first(r95,lambda x:x>=.5),
            k20=k20,k20_boot=kci(k20b),k20_random_median=first(mmed,lambda x:x<=.2),k20_random_best5=first(m05,lambda x:x<=.2),
            top_at_k50=describe(k50),top_at_k20=describe(k20),
            concentrated=None)
        r = out["templates"][t]
        step = lambda a,b: (a is not None and (b is None or K.index(a) < K.index(b)))
        r["concentrated"] = bool(step(k50,r["k50_random_median"]) and step(k20,r["k20_random_median"]))
    out["positions"] = p["positions"]
    return out


if __name__=="__main__":
    if sys.argv[1:]==["plan"]:
        plan()
    else:
        s = score()
        (FOLDER/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n")
        print("groups",s["groups"],"pairs",s["pairs"])
        for t,r in s["templates"].items():
            print("template",t,"contrast",round(r["contrast_keep"],3))
            for c in r["curve"]:
                print(f"  k={c['k']:3d} rec {100*c['recovery']:6.1f} [{100*c['recovery_ci'][0]:.1f},{100*c['recovery_ci'][1]:.1f}] rand med {100*c['random_median']:6.1f} p95 {100*c['random95']:6.1f} | rem {100*c['remaining']:6.1f} [{100*c['remaining_ci'][0]:.1f},{100*c['remaining_ci'][1]:.1f}] rand med {100*c['random_remaining_median']:6.1f} best5 {100*c['random_remaining_best5']:6.1f}")
            print("  k50",r["k50"],r["k50_boot"],"random med",r["k50_random_median"],"p95",r["k50_random95"])
            print("  k20",r["k20"],r["k20_boot"],"random med",r["k20_random_median"],"best5",r["k20_random_best5"])
            print("  top@k50",r["top_at_k50"]); print("  top@k20",r["top_at_k20"]); print("  concentrated",r["concentrated"])
