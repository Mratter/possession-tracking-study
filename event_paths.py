"""Measure sender -> residual -> receiver paths and bypass under paired clamping."""
from collections import Counter
from contextlib import ExitStack
import random
import numpy as np
import torch
from event_trace import anchor_at, pack, transfer


class Paths:
    def __init__(self, trace, anchor):
        self.t = trace
        self.l,self.p = anchor
        self.sender_pool = self.pool(range(max(0,self.l-2),self.l+1),(trace.verb,self.p))
        self.receiver_pool = self.pool(range(self.l+1,min(self.l+4,trace.L)),(self.p,trace.T-1))

    def pool(self, layers, positions):
        return [(l,p,h) for l in layers for p in sorted(set(positions)) for h in range(self.t.H+1)]

    def value(self, tensor, unit):
        l,p,h = unit
        if h == self.t.H:
            return tensor[:,p]
        width = tensor.shape[-1] // self.t.H
        return tensor[:,p,h*width:(h+1)*width]

    def clean(self, unit):
        l,p,h = unit
        source = self.t.mlp if h == self.t.H else self.t.attn
        return self.value(source[l],unit)

    def edit(self, circuits, stop, source):
        """Each entry is a distinct batch of intact recipient stories."""
        t = self.t
        edits = {}
        for slot,units in enumerate(circuits):
            for unit in units:
                l,p,h = unit
                edits.setdefault((l,h==t.H),[]).append((slot,unit))
        first = min((l for l,_ in edits),default=stop)
        batch = t.x[first].repeat(len(circuits),1,1)
        with ExitStack() as stack:
            for (l,is_mlp), sites in edits.items():
                def apply(tensor,sites=sites):
                    for slot,u in sites:
                        slab = tensor[slot*t.B:(slot+1)*t.B]
                        self.value(slab,u).copy_(source(slot,u))
                if is_mlp:
                    def post(mod,args,out,apply=apply):
                        apply(out)
                    stack.enter_context(t.layers[l].mlp.register_forward_hook(post))
                else:
                    def pre(mod,args,apply=apply):
                        apply(args[0])
                    stack.enter_context(t.layers[l].self_attn.o_proj.register_forward_pre_hook(pre))
            return t.advance(batch,first,stop)

    def landmark(self,sender_sets):
        return self.edit(sender_sets,self.l+1,lambda slot,u:self.clean(u)[self.t.event])[:,self.p].clone()

    def received(self,anchor_values,receiver_sets):
        t = self.t
        k = len(receiver_sets)
        x = t.x[self.l+1].repeat(k,1,1)
        x[:,self.p] = anchor_values
        result = {}
        with ExitStack() as stack:
            for l,h_mlp in sorted({(l,h==t.H) for units in receiver_sets for l,p,h in units}):
                def capture(tensor,l=l,h_mlp=h_mlp):
                    for slot,units in enumerate(receiver_sets):
                        for u in units:
                            if u[0]==l and (u[2]==t.H)==h_mlp:
                                result[slot,u] = self.value(tensor[slot*t.B:(slot+1)*t.B],u).clone()
                if h_mlp:
                    def post(mod,args,out,capture=capture):
                        capture(out)
                    stack.enter_context(t.layers[l].mlp.register_forward_hook(post))
                else:
                    def pre(mod,args,capture=capture):
                        capture(args[0])
                    stack.enter_context(t.layers[l].self_attn.o_proj.register_forward_pre_hook(pre))
            t.advance(x,self.l+1,max(u[0] for units in receiver_sets for u in units)+1)
        return result

    def screen(self):
        t = self.t
        def rank(raw,pool):
            effect = (t.clean-raw).mean(1,dtype=np.float64)
            return [pool[i] for i in np.argsort(-effect,kind="stable")[:4]]
        sender_raw = []
        for off in range(0,len(self.sender_pool),4):
            singles = [[u] for u in self.sender_pool[off:off+4]]
            sender_raw.extend(t.downstream(self.l,self.p,self.landmark(singles)))
        senders = rank(sender_raw,self.sender_pool)
        received = self.received(self.landmark([senders]),[self.receiver_pool])
        receiver_raw = []
        for off in range(0,len(self.receiver_pool),4):
            singles = [[u] for u in self.receiver_pool[off:off+4]]
            x = self.edit(singles,t.L,lambda slot,u:received[0,u])
            receiver_raw.extend(t.margin(x))
        receivers = rank(receiver_raw,self.receiver_pool)
        return dict(senders=senders,receivers=receivers,sender_pool=self.sender_pool,receiver_pool=self.receiver_pool,
                    sender_raw=pack(sender_raw),receiver_raw=pack(receiver_raw))

    def matched(self, selected, pool, rng):
        units = []
        for (p,mlp),n in sorted(Counter((p,h==self.t.H) for l,p,h in selected).items()):
            choices = [u for u in pool if u[1]==p and (u[2]==self.t.H)==mlp]
            units.extend(rng.sample(choices,n))
        return sorted(units)

    def evaluate(self,senders,receivers):
        t = self.t
        rng = random.Random(20261128)
        def matched_pool(selected,pool):
            # Rounding across model depths can move a boundary by one layer.
            return sorted(set(pool) | set(selected))
        sp,rp = matched_pool(senders,self.sender_pool),matched_pool(receivers,self.receiver_pool)
        sets = [(senders,receivers)]+[(self.matched(senders,sp,rng),self.matched(receivers,rp,rng)) for _ in range(39)]
        faith,clamp = [],[]
        for off in range(0,len(sets),4):
            group = sets[off:off+4]
            ss,rr = zip(*group)
            received = self.received(self.landmark(ss),rr)
            out = self.edit(rr,t.L,lambda slot,u:received[slot,u])
            faith.extend(t.margin(out))
            merged = [sorted(set(s+r)) for s,r in group]
            out = self.edit(merged,t.L,lambda slot,u:(self.clean(u)+self.clean(u)[t.event])*.5)
            clamp.extend(t.margin(out))
        return dict(sets=sets,path_raw=pack(faith),clamp_raw=pack(clamp))


def path_study(t,plan):
    l,p = anchor_at(t,plan)
    path = Paths(t,(min(l,t.L-2),p))
    base = dict(anchor=[path.l,p])
    if "senders" not in plan:
        return dict(**base,**path.screen())
    def convert(units,sender):
        origin_anchor = plan["anchor"][1]
        sites = [(transfer(a,plan["layers"],t.L),
                  p if b==origin_anchor else (t.verb if sender else t.T-1),
                  t.H if c==plan["heads"] else transfer(c,plan["heads"],t.H)) for a,b,c in units]
        return sorted(set(sites))
    ss,rr = convert(plan["senders"],True),convert(plan["receivers"],False)
    assert all(l<=path.l for l,p,h in ss) and all(l>path.l for l,p,h in rr)
    return dict(**base,senders=ss,receivers=rr,collisions=[len(plan["senders"])-len(ss),len(plan["receivers"])-len(rr)],
                **path.evaluate(ss,rr))
