"""Powered fresh set, joint positions, all-context route search and long templates (remote side)."""
from contextlib import ExitStack
from itertools import product
import random
import numpy as np
import torch
from event_trace import Trace, pack, transfer

DISCOVERY = ([("Sam","Anna"),("Max","Sue"),("Ben","Kate"),("Dan","Eve"),("Jim","Meg")],
             [("bag","doll"),("box","key"),("ball","hat"),("book","cup"),("car","kite")],2,2)
FRESH = ([("Mark","Jane"),("Paul","Ruth"),("Fred","Nina"),("Carl","Beth"),("Greg","Lisa"),("Luke","Emma"),("Adam","Rosa")],
         [("shoe","sock"),("fork","bowl"),("drum","flag"),("lamp","rope"),("bell","mask"),("coat","vase"),("gift","map")],4,4)
DELAYS = ["", " The sun was low. It was getting late."]


def stories(templates, template, names, nouns, delay=0):
    stem, keep, trade, end = templates[template]
    rows = []
    for n, o, q, e in product(range(2), repeat=4):
        a, b = names[::1 if n == 0 else -1]
        x, y = nouns[::1 if o == 0 else -1]
        prompt = stem.format(a=a,b=b,x=x,y=y) + " " + (trade if e else keep) + DELAYS[delay] + end.format(q=(a,b)[q])
        rows.append(dict(prompt=prompt, objects=[x,y], target=q^e, query=q, trade=e))
    return rows


def aligned(tok, templates, names, nouns):
    for template in (0,2):
        rows = stories(templates, template, names, nouns)
        ids = [tok.encode(r["prompt"]) for r in rows]
        if len({len(s) for s in ids}) != 1:
            return False
        ids = np.array(ids)
        for partner in (1,2):
            changes = ids != ids[np.arange(16)^partner]
            if not changes.any() or not (changes.any(0) == changes.all(0)).all():
                return False
        for seq, r in zip(ids.tolist(), rows):
            for word in r["objects"]:
                if tok.encode(r["prompt"] + " " + word)[:-1] != seq:
                    return False
    return True


def lexicon(toks, templates, spec):
    names, nouns, kn, ko = spec
    good_names = [p for p in names if all(len(t.encode(" "+p[0]))==len(t.encode(" "+p[1])) for t in toks)][:kn]
    good_nouns = [p for p in nouns if all(len(t.encode(" "+w))==1 for t in toks for w in p)][:ko]
    assert len(good_names)==kn and len(good_nouns)==ko
    groups = [(n,o) for n in good_names for o in good_nouns]
    assert all(aligned(t,templates,n,o) for t in toks for n,o in groups)
    return dict(names=good_names, nouns=good_nouns, groups=groups,
                rejected=dict(names=[p for p in names[:names.index(good_names[-1])] if p not in good_names],
                              nouns=[p for p in nouns[:nouns.index(good_nouns[-1])] if p not in good_nouns]))


def head_values(t, positions):
    """Final-position pre-o_proj input per block with donor keys/values at `positions`."""
    out = {}
    for l in range(t.L):
        attn = t.layers[l].self_attn
        def swap(mod,args,o):
            o[:,positions] = o[t.event][:,positions]
        def capture(mod,args,l=l):
            out[l] = args[0][:,-1].clone()
        with ExitStack() as hooks:
            for projection in (attn.k_proj,attn.v_proj):
                hooks.enter_context(projection.register_forward_hook(swap))
            hooks.enter_context(attn.o_proj.register_forward_pre_hook(capture))
            t.advance(t.x[l],l,l+1)
    return out


def d_head(t):
    return t.attn[0].shape[-1] // t.H


def screen(t, values):
    """Each head's donor-context value alone, everything downstream recomputed."""
    d = d_head(t)
    raw = np.zeros((t.L,t.H,t.B))
    for l in range(t.L):
        for off in range(0,t.H,6):
            heads = list(range(off,min(off+6,t.H)))
            def pre(mod,args,heads=heads):
                for j,h in enumerate(heads):
                    args[0][j*t.B:(j+1)*t.B,-1,h*d:(h+1)*d] = values[l][:,h*d:(h+1)*d]
            with t.layers[l].self_attn.o_proj.register_forward_pre_hook(pre):
                x = t.advance(t.x[l].repeat(len(heads),1,1),l,t.L)
            raw[l,heads] = t.margin(x)
    return raw


def final_patch(t, slots, start):
    """slots: list of dicts {(l,h): tensor (B,d) or None}; h==H is the MLP. None means recompute.
    With strict=True in a slot, every other final-position unit is held clean."""
    d, k = d_head(t), len(slots)
    with ExitStack() as hooks:
        for l in range(start,t.L):
            def pre(mod,args,l=l):
                a = args[0]
                for j,s in enumerate(slots):
                    rows = slice(j*t.B,(j+1)*t.B)
                    for h in range(t.H):
                        key = (l,h)
                        if key in s["units"]:
                            v = s["units"][key]
                            if v is not None:
                                a[rows,-1,h*d:(h+1)*d] = v
                        elif s["strict"]:
                            a[rows,-1,h*d:(h+1)*d] = t.attn[l][:,-1,h*d:(h+1)*d]
            def post(mod,args,out,l=l):
                for j,s in enumerate(slots):
                    rows = slice(j*t.B,(j+1)*t.B)
                    key = (l,t.H)
                    if key in s["units"]:
                        if s["units"][key] is not None:
                            out[rows,-1] = s["units"][key]
                    elif s["strict"]:
                        out[rows,-1] = t.mlp[l][:,-1]
            hooks.enter_context(t.layers[l].self_attn.o_proj.register_forward_pre_hook(pre))
            hooks.enter_context(t.layers[l].mlp.register_forward_hook(post))
        x = t.advance(t.x[start].repeat(k,1,1),start,t.L)
    return t.margin(x)


def clean_unit(t, unit, rows=None):
    l,h = unit
    d = d_head(t)
    idx = slice(None) if rows is None else rows
    return t.mlp[l][idx,-1] if h == t.H else t.attn[l][idx,-1,h*d:(h+1)*d]


def matched(units, roles, L, H, rng):
    """Replace each unit by one of the same type and role within two blocks, no repeats in a set."""
    out, used = [], set()
    for (l,h),role in sorted(zip(units,roles)):
        blocks = range(max(0,l-2),min(L,l+3))
        pool = [(b,H) for b in blocks] if h == H else [(b,g) for b in blocks for g in range(H)]
        pool = [u for u in pool if u not in used]
        u = rng.choice(pool)
        used.add(u)
        out.append((u,role))
    return out


def circuit_test(t, senders, receivers, values, rng_seed):
    """Strict route and midpoint clamp for the selected circuit and 39 matched random circuits."""
    units = [tuple(u) for u in senders]+[tuple(u) for u in receivers]
    roles = ["s"]*len(senders)+["r"]*len(receivers)
    rng = random.Random(rng_seed)
    sets = [list(zip(units,roles))]+[matched(units,roles,t.L,t.H,rng) for _ in range(39)]
    d = d_head(t)
    route, clamp = [], []
    for off in range(0,len(sets),4):
        group = sets[off:off+4]
        slots = [dict(strict=True,units={u:(values[u[0]][:,u[1]*d:(u[1]+1)*d] if r=="s" else None) for u,r in s}) for s in group]
        start = min(u[0] for s in group for u,r in s)
        route.extend(final_patch(t,slots,start))
        mids = [dict(strict=False,units={u:(clean_unit(t,u)+clean_unit(t,u)[t.event])*.5 for u,r in s}) for s in group]
        clamp.extend(final_patch(t,mids,start))
    return dict(sets=[[[list(u),r] for u,r in s] for s in sets],route=pack(np.array(route,dtype=np.float32)),
                clamp=pack(np.array(clamp,dtype=np.float32)))


def joint_sets(t):
    v, f, n = t.verb, t.T-1, t.name
    between = list(range(v+1,f))
    sets = {"verb":[v],"final":[f],"verb+final":[v,f],"verb+name":[v,n],"verb+name+final":[v,n,f],
            "between":between,"between+final":between+[f],"verb..final":list(range(v,f+1))}
    names = list(sets)
    raw = np.zeros((t.L,len(names),t.B))
    for l in range(t.L):
        x = t.x[l+1]
        for off in range(0,len(names),4):
            chunk = names[off:off+4]
            batch = x.repeat(len(chunk),1,1)
            for j,name in enumerate(chunk):
                p = sets[name]
                batch[j*t.B:(j+1)*t.B,p] = x[t.event][:,p]
            raw[l,off:off+len(chunk)] = t.margin(t.advance(batch,l+1,t.L))
    return dict(names=names,positions=[sets[k] for k in names],raw=pack(raw.astype(np.float32)))


def final_donors(t):
    query = [t.downstream(l,-1,t.x[l+1][t.query,-1])[0] for l in range(t.L)]
    noun_partner = torch.arange(t.B,device=t.ids.device)^4
    for i,j in enumerate(noun_partner.tolist()):
        assert t.rows[i]["objects"]==t.rows[j]["objects"][::-1] and t.rows[i]["target"]==t.rows[j]["target"]
    noun = [t.downstream(l,-1,t.x[l+1][noun_partner,-1])[0] for l in range(t.L)]
    return dict(query_final=pack(np.array(query,dtype=np.float32)),noun_final=pack(np.array(noun,dtype=np.float32)))


def base(t):
    return dict(clean=t.clean.tolist(),tokens=t.tokens[0],verb=t.verb,name=t.name,layers=t.L,heads=t.H,
                prompts=[r["prompt"] for r in t.rows],replay_error=t.error)


class Rows:
    """Unaligned stories (template 1 or delays): batches of equal token length."""
    def __init__(self, net, tok, rows):
        self.net, self.rows = net, rows
        self.layers = net.model.layers
        self.L, self.H = len(self.layers), net.config.num_attention_heads
        self.ids = [tok.encode(r["prompt"]) for r in rows]
        answers = []
        for seq,r in zip(self.ids,rows):
            pair = []
            for word in r["objects"][::1 if r["target"]==0 else -1]:
                ext = tok.encode(r["prompt"]+" "+word)
                assert ext[:-1]==seq
                pair.append(ext[-1])
            answers.append(pair)
        self.answers = torch.tensor(answers,device=net.device)
        self.batches = {}
        for i,s in enumerate(self.ids):
            self.batches.setdefault(len(s),[]).append(i)
        B = len(rows)
        self.attn = torch.zeros(B,self.L,net.config.hidden_size,device=net.device)
        self.mlp = torch.zeros(B,self.L,net.config.hidden_size,device=net.device)
        self.clean = np.zeros(B)
        for idx in self.batches.values():
            with ExitStack() as hooks:
                for l,block in enumerate(self.layers):
                    def a(mod,args,l=l,idx=idx):
                        self.attn[idx,l] = args[0][:,-1]
                    def m(mod,args,out,l=l,idx=idx):
                        self.mlp[idx,l] = out[:,-1]
                    hooks.enter_context(block.self_attn.o_proj.register_forward_pre_hook(a))
                    hooks.enter_context(block.mlp.register_forward_hook(m))
                self.clean[idx] = self.run(idx,[])
        self.partner = np.arange(B)^1

    def run(self, idx, slots):
        """slots: list of {(l,h): tensor(len(idx),d)}; returns (k,len(idx)) margins."""
        k = max(1,len(slots))
        ids = torch.tensor([self.ids[i] for i in idx],device=self.net.device).repeat(k,1)
        d = self.net.config.hidden_size // self.H
        n = len(idx)
        with ExitStack() as hooks:
            for l,block in enumerate(self.layers):
                def pre(mod,args,l=l):
                    for j,s in enumerate(slots):
                        for (b,h),v in s.items():
                            if b==l and h<self.H:
                                args[0][j*n:(j+1)*n,-1,h*d:(h+1)*d] = v
                def post(mod,args,out,l=l):
                    for j,s in enumerate(slots):
                        if (l,self.H) in s:
                            out[j*n:(j+1)*n,-1] = s[(l,self.H)]
                hooks.enter_context(block.self_attn.o_proj.register_forward_pre_hook(pre))
                hooks.enter_context(block.mlp.register_forward_hook(post))
            logits = self.net(ids,use_cache=False,logits_to_keep=1).logits[:,-1]
        logits = logits.reshape(k,n,-1).gather(2,self.answers[idx][None].expand(k,-1,-1))
        out = (logits[...,0]-logits[...,1]).cpu().numpy()
        return out if slots else out[0]

    def value(self, unit, rows):
        l,h = unit
        if h==self.H:
            return self.mlp[rows,l]
        d = self.attn.shape[-1]//self.H
        return self.attn[rows,l,h*d:(h+1)*d]

    def test(self, sets):
        B = len(self.rows)
        patch, clamp = np.zeros((len(sets),B)), np.zeros((len(sets),B))
        for idx in self.batches.values():
            partner = [int(self.partner[i]) for i in idx]
            for off in range(0,len(sets),4):
                group = sets[off:off+4]
                p = self.run(idx,[{u:self.value(u,partner) for u in s} for s in group])
                c = self.run(idx,[{u:(self.value(u,idx)+self.value(u,partner))*.5 for u in s} for s in group])
                patch[off:off+len(group),idx] = p
                clamp[off:off+len(group),idx] = c
        return patch, clamp


def map_order(groups):
    """Deviation order: every name pair with the first two noun pairs first, then the rest."""
    nouns = []
    for n,o in groups:
        if o not in nouns:
            nouns.append(o)
    first = [g for g in groups if g[1] in nouns[:2]]
    return first+[g for g in groups if g not in first]


@torch.inference_mode()
def stream_maps(net, tok, toks, templates, skip=()):
    """Yield one group (both templates) at a time so a timeout keeps finished groups."""
    fresh = lexicon(toks,templates,FRESH)
    yield dict(lexicon=dict(discovery=lexicon(toks,templates,DISCOVERY),fresh=fresh))
    for names,nouns in map_order(fresh["groups"]):
        if [list(names),list(nouns)] in [list(map(list,s)) for s in skip]:
            continue
        out = dict(names=names,nouns=nouns,templates={})
        for template in (0,2):
            t = Trace(net,tok,stories(templates,template,names,nouns))
            g = base(t)
            raw = t.map()[:,t.verb:]
            g.update(event_map=pack(raw.astype(np.float32)),**final_donors(t),joint=joint_sets(t))
            out["templates"][str(template)] = g
        yield out


@torch.inference_mode()
def measure(net, tok, toks, templates, stage, plan):
    disc, fresh = lexicon(toks,templates,DISCOVERY), lexicon(toks,templates,FRESH)
    record = dict(lexicon=dict(discovery=disc,fresh=fresh),stage=stage)
    if stage == "screen":
        record["templates"] = {}
        for template in (0,2):
            groups = []
            for names,nouns in disc["groups"]:
                t = Trace(net,tok,stories(templates,template,names,nouns))
                values = head_values(t,list(range(t.verb,t.T-1)))
                groups.append(dict(**base(t),screen=pack(screen(t,values).astype(np.float32))))
            record["templates"][str(template)] = groups
    elif stage in ("maps","circuits"):
        record["templates"] = {}
        for template in (0,2):
            groups = []
            for names,nouns in fresh["groups"]:
                t = Trace(net,tok,stories(templates,template,names,nouns))
                g = base(t)
                if stage == "maps":
                    raw = t.map()[:,t.verb:]
                    g.update(event_map=pack(raw.astype(np.float32)),**final_donors(t),joint=joint_sets(t))
                else:
                    from event_paths import verb_study
                    p = plan["edge"][str(template)]
                    old = verb_study(t,p)
                    g["verb_edge"] = {k:old[k] for k in ("senders","receivers","sets","path_raw","clamp_raw","full_path","full_clamp")}
                    allctx = head_values(t,list(range(t.verb,t.T-1)))
                    verbonly = head_values(t,[t.verb])
                    def units(key):
                        return [(l,h) for l,p_,h in key]
                    ss, rr = units(old["senders"]), units(old["receivers"])
                    new = [tuple(u) for u in plan["new"][str(template)]]
                    g["strict_verb"] = circuit_test(t,ss,rr,verbonly,20261130)
                    g["strict_all"] = circuit_test(t,ss,rr,allctx,20261130)
                    g["extended"] = circuit_test(t,ss+new,rr,allctx,20261130)
                groups.append(g)
            record["templates"][str(template)] = groups
    elif stage == "long":
        union = sorted({tuple(u) for u in plan["union"]})
        H = net.config.num_attention_heads
        L = len(net.model.layers)
        rng = random.Random(20261131)
        sets = [union]+[[u for u,r in matched(union,["u"]*len(union),L,H,rng)] for _ in range(39)]
        record["sets"] = [[list(u) for u in s] for s in sets]
        record["cells"] = {}
        for template,delay in product((0,1,2),(0,1)):
            cell = []
            for names,nouns in fresh["groups"][:4]:
                r = Rows(net,tok,stories(templates,template,names,nouns,delay))
                patch, clamp = r.test(sets)
                cell.append(dict(clean=r.clean.tolist(),prompts=[x["prompt"] for x in r.rows],
                                 patch=pack(patch.astype(np.float32)),clamp=pack(clamp.astype(np.float32))))
            record["cells"][f"{template}-{delay}"] = cell
    return record
