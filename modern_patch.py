"""Final-token causal interventions for the Qwen2/Llama decoder in Transformers 4.51.

Earlier tokens cannot attend to the edited token. Reuse their clean keys and
values. Batch independent interventions on that last token, and replay the
clean and all-donor endpoints against full forwards for every item.
"""
from contextlib import ExitStack
from itertools import groupby
import base64
import io
import random

import numpy as np
import torch


class Prefix:
    def __init__(self, cache, copies):
        self.cache = cache
        self.copies = copies

    def update(self, key, value, layer, cache_kwargs):
        return tuple(torch.cat((prefix[:, :, :-1].repeat(self.copies,1,1,1),last),dim=2)
                     for prefix,last in zip(self.cache[layer],(key,value)))


def take_output(net, ids):
    before, mlp = {}, {}
    with ExitStack() as hooks:
        for i,layer in enumerate(net.model.layers):
            def pre(module,args,i=i):
                before[i]=args[0][:,-1].clone()
            def post(module,args,out,i=i):
                mlp[i]=out[:,-1].clone()
            hooks.enter_context(layer.self_attn.o_proj.register_forward_pre_hook(pre))
            hooks.enter_context(layer.mlp.down_proj.register_forward_hook(post))
        output=net.model(ids,use_cache=True,output_hidden_states=True)
    return output,before,mlp


def raw64(data):
    stream=io.BytesIO()
    np.savez_compressed(stream,margins=data)
    return base64.b64encode(stream.getvalue()).decode("ascii")


@torch.inference_mode()
def effects(net, rows, conditions, event_donor=False):
    layers=net.model.layers
    heads=net.config.num_attention_heads
    by_id={tuple(r["ids"]):i for i,r in enumerate(rows)}
    by_pair={(r["pair"],r["trade"]):i for i,r in enumerate(rows)}
    donor_ix=[]
    for i,r in enumerate(rows):
        if event_donor:
            j=by_pair[r["pair"],1-r["trade"]]
            other=rows[j]
            assert r["choices"]==other["choices"] and r["ids"][-1]==other["ids"][-1] and r["target"]!=other["target"]
            donor_ix.append(j)
            continue
        a,b=r["choices"]
        ids=r["ids"]
        assert ids.count(a)==ids.count(b)==1
        did=tuple(b if x==a else a if x==b else x for x in ids)
        j=by_id[did]
        other=rows[j]
        assert other["objects"]==r["objects"][::-1] and all(other[k]==r[k] for k in ("target","trade","delay","query","template"))
        donor_ix.append(j)
    def lengths(i):
        return len(rows[i]["ids"]),len(rows[donor_ix[i]]["ids"])
    ordered=sorted(range(len(rows)),key=lengths)
    output=np.full((2+len(conditions),len(rows)),np.nan,np.float32)
    # Group conditions with nearby first intervention layers to skip clean computation.
    ordering=sorted(range(len(conditions)),key=lambda k:min((l for l,h in conditions[k][1]),default=0))
    for (length,_),group in groupby(ordered,key=lengths):
        group=list(group)
        for start in range(0,len(group),32):
            ix=group[start:start+32]
            ids=torch.tensor([rows[i]["ids"] for i in ix],device="cuda")
            did=torch.tensor([rows[donor_ix[i]]["ids"] for i in ix],device="cuda")
            candidates=torch.tensor([rows[i]["choices"][::1 if rows[i]["target"]==0 else -1] for i in ix],device="cuda")
            clean,_,_=take_output(net,ids)
            donor,attn,mlp=take_output(net,did)
            weights=net.lm_head.weight[candidates]
            def margin(hidden):
                scores=torch.einsum("nbh,bch->nbc",hidden,weights)
                return scores[:,:,0]-scores[:,:,1]
            for i,out in enumerate((clean,donor)):
                full=net.lm_head(out.last_hidden_state[:,-1]).gather(1,candidates)
                output[i,ix]=(full[:,0]-full[:,1]).cpu().numpy()
            del donor
            pos=torch.tensor([[length-1]],device="cuda")
            rotary=net.model.rotary_emb(clean.last_hidden_state[:,-1:],pos)
            nitems=len(ix)
            for offset in range(0,len(ordering),16):
                block=ordering[offset:offset+16]
                edits={}
                for slot,k in enumerate(block):
                    mode,parts=conditions[k]
                    for l,h in parts:
                        edits.setdefault((l,h==heads),[]).append((slot,h,mode))
                first=min((l for l,_ in edits),default=0)
                if any(not conditions[k][1] for k in block):
                    first=0
                x=clean.hidden_states[first][:,-1:].repeat(len(block),1,1)
                cache=Prefix(clean.past_key_values,len(block))
                def replace(tensor,source,units,is_mlp):
                    shaped=tensor.view(len(block),nitems,-1)
                    width=tensor.shape[-1]//heads
                    for slot,h,mode in units:
                        part=slice(None) if is_mlp else slice(h*width,(h+1)*width)
                        if mode=="zero":
                            shaped[slot,:,part]=0
                        else:
                            shaped[slot,:,part]=source[:,part]
                with ExitStack() as hooks:
                    for (l,is_mlp),units in edits.items():
                        if is_mlp:
                            def post(mod,args,out,units=units,l=l):
                                replace(out,mlp[l],units,True)
                            hooks.enter_context(layers[l].mlp.down_proj.register_forward_hook(post))
                        else:
                            def pre(mod,args,units=units,l=l):
                                replace(args[0],attn[l],units,False)
                            hooks.enter_context(layers[l].self_attn.o_proj.register_forward_pre_hook(pre))
                    for l in range(first,len(layers)):
                        x=layers[l](x,position_ids=pos,past_key_value=cache,use_cache=True,
                                    cache_position=pos[0],position_embeddings=rotary)[0]
                values=margin(net.model.norm(x[:,0]).reshape(len(block),nitems,-1)).cpu().numpy()
                output[np.ix_([2+k for k in block],ix)]=values
    assert np.isfinite(output).all()
    return output


@torch.inference_mode()
def verify_full(net,rows,conditions,raw,indices):
    """Compare interior interventions with direct full-sequence forwards."""
    errors=[]
    heads=net.config.num_attention_heads
    for item in (0,1):
        r=rows[item]
        ids=torch.tensor([r["ids"]],device="cuda")
        a,b=r["choices"]
        donor=torch.tensor([[b if t==a else a if t==b else t for t in r["ids"]]],device="cuda")
        _,attn,mlp=take_output(net,donor)
        for index in indices:
            mode,parts=conditions[index]
            with ExitStack() as hooks:
                for l,h in parts:
                    layer=net.model.layers[l]
                    if h==heads:
                        def post(mod,args,out,l=l):
                            out[:,-1]=0 if mode=="zero" else mlp[l]
                        hooks.enter_context(layer.mlp.down_proj.register_forward_hook(post))
                    else:
                        def pre(mod,args,l=l,h=h):
                            width=args[0].shape[-1]//heads
                            part=slice(h*width,(h+1)*width)
                            args[0][:,-1,part]=0 if mode=="zero" else attn[l][:,part]
                        hooks.enter_context(layer.self_attn.o_proj.register_forward_pre_hook(pre))
                logits=net(ids,use_cache=False,logits_to_keep=1).logits[0,-1]
                value=float((logits[a]-logits[b])*(1-2*r["target"]))
            errors.append(abs(value-float(raw[2+index,item])))
    assert max(errors)<0.002, errors
    return max(errors)

def analyze(net,rows):
    heads=net.config.num_attention_heads
    components=[(l,h) for l in range(len(net.model.layers)) for h in range(heads+1)]
    train=[r for r in rows if r["pair"].startswith("discovery-")]
    test=[r for r in rows if r["pair"].startswith("test-")]
    configs=[("patch",[p]) for p in components]
    print("Discovery components:",len(components),flush=True)
    screen=effects(net,train,[*configs,("patch",[]),("patch",components)])
    np.testing.assert_allclose(screen[-2:],screen[:2],atol=0.002,rtol=1e-4)
    drops=(screen[0]-screen[2:-2]).mean(axis=1,dtype=np.float64)
    discovery_error=verify_full(net,train,configs,screen,[0,len(configs)//2,len(configs)-1])
    selected=[components[i] for i in np.argsort(-drops,kind="stable")[:3]]
    n=sum(h<heads for l,h in selected)
    rng=random.Random(20261127)
    sets=[selected]+[sorted(rng.sample([p for p in components if p[1]<heads],n)+
                            rng.sample([p for p in components if p[1]==heads],3-n)) for _ in range(99)]
    conditions=[(mode,s) for mode in ("patch","zero") for s in sets]
    print("Held-out noun patch and zero:",selected,flush=True)
    held=effects(net,test,conditions+[("patch",[]),("patch",components)])
    np.testing.assert_allclose(held[-2:],held[:2],atol=0.002,rtol=1e-4)
    held_error=verify_full(net,test,conditions,held,[0,1,100,101])
    print("Held-out event patch",flush=True)
    event=effects(net,test,[("patch",s) for s in sets]+[("patch",[]),("patch",components)],event_donor=True)
    np.testing.assert_allclose(event[-2:],event[:2],atol=0.002,rtol=1e-4)
    return dict(event=raw64(event),full_forward_error=dict(discovery=discovery_error,test=held_error),components=components,sets=sets,discovery=raw64(screen),test=raw64(held),
                items={s:[[r["pair"],r["trade"]] for r in rs] for s,rs in (("test",test),("discovery",train))})

