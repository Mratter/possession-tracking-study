"""Patch or zero the registered components at the final prefix position."""
import argparse
import json
import random
import re
from contextlib import ExitStack
from itertools import groupby
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from assay import ASSETS, encoded, sha
from tinylm.data import save_json
from tinylm.model import Transformer


class Sites:
    def __init__(self, net, public):
        self.net, self.public = net, public
        if public:
            layers = net.lm.gpt_neox.layers
            self.heads = net.lm.config.num_attention_heads
            self.modules = [(b.attention.dense, b.mlp.dense_4h_to_h) for b in layers]
        else:
            self.heads = net.config["heads"]
            self.modules = [(b.out, b.down) for b in net.blocks]
        self.components = [(l,h) for l in range(len(self.modules)) for h in range(self.heads+1)]

    def prefix(self, ids):
        return self.net(ids,cache=True)[1]

    def last(self, ids, past):
        return self.net(ids,past=past)[0][:, -1]

    def hooks(self, stack, operation, layers=None):
        for l, (attn,mlp) in enumerate(self.modules):
            if layers is not None and l not in layers:
                continue
            def before(module, args, l=l):
                x = operation(l, False, args[0])
                return None if x is None else (x,)
            def after(module, args, output, l=l):
                return operation(l, True, output)
            stack.enter_context(attn.register_forward_pre_hook(before))
            stack.enter_context(mlp.register_forward_hook(after))


def oriented(logits, candidates):
    two = logits.gather(1,candidates)
    return two[:,0] - two[:,1]


def donor_rows(rows):
    lookup = {r["prompt"]:r for r in rows}
    donors = []
    for row in rows:
        a,b = row["objects"]
        swapped = re.sub(r"\b("+a+"|"+b+r")\b", lambda m:b if m[0]==a else a,row["prompt"])
        donor = lookup[swapped]
        diffs = [(x,y) for x,y in zip(row["ids"],donor["ids"]) if x!=y]
        assert len(row["ids"]) == len(donor["ids"]) and diffs == [tuple(row["choices"]),tuple(row["choices"][::-1])]
        assert row["choices"][row["target"]] != donor["choices"][donor["target"]]
        donors.append(donor)
    return donors


@torch.inference_mode()
def effects(sites, rows, conditions, device):
    donors = donor_rows(rows)
    output = np.full((2+len(conditions),len(rows)),np.nan,dtype=np.float32)
    order = sorted(range(len(rows)),key=lambda i:len(rows[i]["ids"]))
    for _, group in groupby(order,key=lambda i:len(rows[i]["ids"])):
        indices = list(group)
        for start in range(0,len(indices),24):
            ix = indices[start:start+24]
            ids = torch.tensor([rows[i]["ids"] for i in ix],device=device)
            other = torch.tensor([donors[i]["ids"] for i in ix],device=device)
            candidates = torch.tensor([rows[i]["choices"][::1 if rows[i]["target"]==0 else -1] for i in ix],device=device)
            past = None if sites.public else sites.prefix(ids[:,:-1])
            clean = oriented(sites.net(ids)[0][:,-1] if sites.public else sites.last(ids[:,-1:],past),candidates)
            donor_acts = {}
            def capture(l,m,x):
                donor_acts[l,m] = x[:,-1].clone()
            with ExitStack() as stack:
                sites.hooks(stack,capture)
                donor = oriented(sites.net(other)[0][:,-1],candidates)
            output[0,ix], output[1,ix] = clean.cpu(), donor.cpu()
            if start == 0 and not sites.public:
                torch.testing.assert_close(clean, oriented(sites.net(ids)[0][:,-1],candidates),atol=4e-5,rtol=1e-5)
            size = len(ix)
            block_size = 1 if sites.public else 8
            caches = {}
            for j in range(0,len(conditions),block_size):
                block = conditions[j:j+block_size]
                n = len(block)
                if not sites.public and n not in caches:
                    caches[n] = [tuple(x.repeat((n,)+(1,)*(x.ndim-1)) for x in layer) for layer in past]
                edits = {}
                for index,(mode,components) in enumerate(block):
                    for l,h in components:
                        edits.setdefault((l,h==sites.heads),[]).append((index,h,mode))
                def edit(l,m,x):
                    if (l,m) not in edits:
                        return None
                    out = x.clone()
                    for index,h,mode in edits[l,m]:
                        width = x.shape[-1] // sites.heads
                        part = slice(None) if m else slice(h*width,(h+1)*width)
                        dest = out[index*size:(index+1)*size,-1,part]
                        if mode == "zero":
                            dest.zero_()
                        else:
                            dest.copy_(donor_acts[l,m][:,part])
                    return out
                with ExitStack() as stack:
                    sites.hooks(stack,edit,{l for l,_ in edits})
                    logits = sites.net(ids)[0][:,-1] if sites.public else sites.last(ids[:,-1:].repeat(n,1),caches[n])
                patched = oriented(logits,candidates.repeat(n,1)).reshape(n,size)
                output[2+j:2+j+n,ix] = patched.cpu().numpy()
    assert np.isfinite(output).all()
    return output


def random_sets(sites, selected, seed):
    rng = random.Random(20261127+seed)
    nh = sum(h<sites.heads for l,h in selected)
    heads = [p for p in sites.components if p[1]<sites.heads]
    mlps = [p for p in sites.components if p[1]==sites.heads]
    return [sorted(rng.sample(heads,nh)+rng.sample(mlps,len(selected)-nh)) for _ in range(99)]


def save_raw(out, name, data):
    target = out / (name+".npz")
    temp = out / (name+".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f,margins=data)
    temp.replace(target)
    return sha(target)


def run(family, seed, step, device):
    public = family=="pythia"
    out = Path("results/causal") / f"{family}-{seed}"
    out.mkdir(parents=True,exist_ok=True)
    if public:
        from pythia import Pythia, REVISIONS
        assert step == 143000
        directory = Path(f"work/pythia-{seed}")
        net = Pythia(directory)
        tokenizer = Tokenizer.from_file(str(directory/"tokenizer.json"))
        context = net.lm.config.max_position_embeddings
        source = dict(revision=REVISIONS[seed],weights_sha256=sha(directory/"pytorch_model.bin"))
    else:
        path = Path(f"runs/{seed}/step-{step:07}.pt")
        ck = torch.load(path,map_location="cpu",weights_only=True,mmap=True)
        assert ck["step"]==step and ck["identity"]["config"]["seed"]==seed
        assert ck["identity"]["tokenizer_sha"]==sha(ASSETS/"tokenizer.json")
        net = Transformer(ck["identity"]["config"])
        net.load_state_dict(ck["model"])
        tokenizer = Tokenizer.from_file(str(ASSETS/"tokenizer.json"))
        context = net.config["context"]
        source = dict(weights_sha256=sha(path))
    net.eval().to(device)
    sites = Sites(net,public)
    def stories(split):
        return [r for r in encoded(split,tokenizer,context) if r["kind"]=="story"]
    discovery = out/"selection.json"
    if step == (143000 if public else 12288):
        rows = stories("discovery")
        configs = [("patch",[p]) for p in sites.components]
        raw = effects(sites,rows,[*configs,("patch",sites.components)],device)
        np.testing.assert_allclose(raw[-1],raw[1],atol=5e-5,rtol=1e-5)
        drop = (raw[0]-raw[2:-1]).mean(axis=1,dtype=np.float64)
        selected = [sites.components[i] for i in np.argsort(-drop,kind="stable")[:3]]
        digest = save_raw(out,"discovery",raw)
        save_json(discovery,dict(**source,components=sites.components,drop=drop.tolist(),selected=selected,
                                 raw_sha256=digest,items=[[r["pair"],r["trade"]] for r in rows]))
    else:
        selected = [tuple(p) for p in json.loads(discovery.read_text())["selected"]]
    rows = stories("test")
    samples = random_sets(sites,selected,seed)
    candidates = [selected,*samples]
    modes = ("patch","zero") if step in (143000,12288) else ("patch",)
    conditions = [(mode,s) for mode in modes for s in candidates]
    raw = effects(sites,rows,conditions,device)
    drop = raw[0]-raw[2:]
    base = float((raw[0]-raw[1]).mean(dtype=np.float64))
    patch = float(drop[0].mean(dtype=np.float64))
    digest = save_raw(out,f"step-{step}",raw)
    result = dict(**source,seed=seed,step=step,device=device,selected=selected,random=samples,
                  modes=modes,raw_sha256=digest,items=[[r["pair"],r["trade"]] for r in rows],
                  contrast=base,recovery=patch/base if base>=0.1 else None)
    for i,mode in enumerate(modes):
        values = drop[100*i:100*(i+1)].mean(axis=1,dtype=np.float64)
        result[mode] = dict(selected=values[0],random95=np.sort(values[1:])[94],random=values[1:].tolist())
    profiles = []
    for t in range(3):
        for event in range(2):
            for delay in range(2):
                which = [j for j,r in enumerate(rows) if (r["template"],r["trade"],r["delay"])==(t,event,delay)]
                profiles.append(drop[:100,which].mean(axis=1,dtype=np.float64))
    result["profiles"] = np.stack(profiles,axis=1).tolist()
    save_json(out/f"step-{step}.json",result)
    print(family,seed,step,"donor contrast",base,"joint patch drop",patch,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("family",choices=["tiny","pythia"])
    p.add_argument("seed",type=int)
    p.add_argument("step",type=int)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    a = p.parse_args()
    torch.set_num_threads(2)
    run(a.family,a.seed,a.step,a.device)
