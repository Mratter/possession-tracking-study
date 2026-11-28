"""Final-position decomposition: single-unit ranking and top-k / random-k activation patches (remote side)."""
from contextlib import ExitStack
import numpy as np
import torch
from event_trace import Trace, pack
from event_power import DISCOVERY, FRESH, lexicon, map_order, stories

FIRST = 11


def pool(L, H):
    return [(l,h) for l in range(FIRST,L) for h in range(H+1)]


def patch_sets(t, sets, width=8):
    """Replace each set's final-position unit outputs by the partner story's values; all else recomputed."""
    d = t.attn[0].shape[-1]//t.H
    out = []
    for off in range(0,len(sets),width):
        chunk = [set(map(tuple,s)) for s in sets[off:off+width]]
        start = min(l for s in chunk for l,h in s)
        with ExitStack() as hooks:
            for l in range(start,t.L):
                heads = [[h for b,h in s if b==l and h<t.H] for s in chunk]
                mlp = [(l,t.H) in s for s in chunk]
                if any(heads):
                    def pre(mod,args,l=l,heads=heads):
                        for j,hs in enumerate(heads):
                            for h in hs:
                                args[0][j*t.B:(j+1)*t.B,-1,h*d:(h+1)*d] = t.attn[l][t.event,-1,h*d:(h+1)*d]
                    hooks.enter_context(t.layers[l].self_attn.o_proj.register_forward_pre_hook(pre))
                if any(mlp):
                    def post(mod,args,o,l=l,mlp=mlp):
                        for j,m in enumerate(mlp):
                            if m:
                                o[j*t.B:(j+1)*t.B,-1] = t.mlp[l][t.event,-1]
                    hooks.enter_context(t.layers[l].mlp.register_forward_hook(post))
            x = t.advance(t.x[start].repeat(len(chunk),1,1),start,t.L)
        out.extend(t.margin(x))
    return np.array(out,dtype=np.float32)


def position_screen(t, blocks=range(4,12), n=7):
    """Each head at each of the n words after the verb, patched alone from the partner story."""
    d = t.attn[0].shape[-1]//t.H
    positions = list(range(t.verb+1,t.verb+1+n))
    assert positions[-1] < t.T-1
    raw = np.zeros((len(blocks),n,t.H,t.B),dtype=np.float32)
    for bi,l in enumerate(blocks):
        units = [(pi,h) for pi in range(n) for h in range(t.H)]
        for off in range(0,len(units),12):
            chunk = units[off:off+12]
            def pre(mod,args,chunk=chunk):
                for j,(pi,h) in enumerate(chunk):
                    p = positions[pi]
                    args[0][j*t.B:(j+1)*t.B,p,h*d:(h+1)*d] = t.attn[l][t.event,p,h*d:(h+1)*d]
            with t.layers[l].self_attn.o_proj.register_forward_pre_hook(pre):
                x = t.advance(t.x[l].repeat(len(chunk),1,1),l,t.L)
            m = t.margin(x)
            for j,(pi,h) in enumerate(chunk):
                raw[bi,pi,h] = m[j]
    return dict(blocks=list(blocks),positions=positions,raw=pack(raw))


def base(t):
    return dict(clean=t.clean.tolist(),prompts=[r["prompt"] for r in t.rows],tokens=t.tokens[0],verb=t.verb,
                layers=t.L,heads=t.H,replay_error=t.error,trade=[r["trade"] for r in t.rows])


@torch.inference_mode()
def stream(net, tok, toks, templates, stage, plan, skip=()):
    disc, fresh = lexicon(toks,templates,DISCOVERY), lexicon(toks,templates,FRESH)
    yield dict(lexicon=dict(discovery=disc,fresh=fresh))
    groups = disc["groups"] if stage=="rank" else map_order(fresh["groups"])
    done = [list(map(list,s)) for s in skip]
    for names,nouns in groups:
        if [list(names),list(nouns)] in done:
            continue
        out = dict(names=names,nouns=nouns,templates={})
        for template in (0,2):
            t = Trace(net,tok,stories(templates,template,names,nouns))
            g = base(t)
            if stage == "rank":
                units = pool(t.L,t.H)
                g["single"] = pack(patch_sets(t,[[u] for u in units]))
                if template == 0 and plan.get("positions"):
                    g["positions"] = position_screen(t)
            else:
                sets = plan["sets"][str(template)]
                g["sets_margins"] = pack(patch_sets(t,sets))
            out["templates"][str(template)] = g
        yield out
