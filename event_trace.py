"""Aligned event counterfactuals and residual-stream interventions."""
from contextlib import ExitStack
from itertools import product
import base64
import io
import numpy as np
import torch


def pack(array):
    f = io.BytesIO()
    np.savez_compressed(f, values=np.asarray(array))
    return base64.b64encode(f.getvalue()).decode()


def stories(templates, template, split):
    names, nouns = (("Sam", "Anna"), ("bag", "doll")) if split == "discovery" else (("Rose", "John"), ("ring", "coin"))
    stem, keep, trade, end = templates[template]
    rows = []
    for n, o, q, e in product(range(2), repeat=4):
        a, b = names[::1 if n == 0 else -1]
        x, y = nouns[::1 if o == 0 else -1]
        prompt = stem.format(a=a,b=b,x=x,y=y) + " " + (trade if e else keep) + end.format(q=(a,b)[q])
        rows.append(dict(prompt=prompt, objects=[x,y], target=q^e, query=q, trade=e))
    return rows


class Trace:
    def __init__(self, net, tok, rows):
        self.net = net
        self.layers = net.model.layers
        self.H = net.config.num_attention_heads
        self.L = len(self.layers)
        self.rows = rows
        ids = [tok.encode(r["prompt"]) for r in rows]
        self.ids = torch.tensor(ids, device=net.device)
        self.B, self.T = self.ids.shape
        self.event = torch.arange(self.B, device=net.device) ^ 1
        self.query = torch.arange(self.B, device=net.device) ^ 2
        changes = self.ids != self.ids[self.event]
        assert changes.any(0).equal(changes.all(0)) and changes.any()
        self.verb = int(changes[0].nonzero()[-1])
        qdiff = self.ids != self.ids[self.query]
        assert qdiff.any(0).equal(qdiff.all(0)) and qdiff.any()
        self.name = int(qdiff[0].nonzero()[-1])
        self.tokens = [tok.convert_ids_to_tokens(seq) for seq in ids]
        answers = []
        for seq, r in zip(ids, rows):
            pair = []
            for word in r["objects"][::1 if r["target"] == 0 else -1]:
                extended = tok.encode(r["prompt"] + " " + word)
                assert extended[:-1] == seq
                pair.append(extended[-1])
            assert pair[0] != pair[1]
            answers.append(pair)
        self.answers = torch.tensor(answers, device=net.device)
        self.weights = net.lm_head.weight[self.answers]
        self.x = [net.model.embed_tokens(self.ids)]
        self.attn, self.mlp = {}, {}
        with ExitStack() as hooks:
            for l, block in enumerate(self.layers):
                def attention(mod, args, l=l):
                    self.attn[l] = args[0].detach().clone()
                def mlp(mod, args, out, l=l):
                    self.mlp[l] = out.detach().clone()
                def residual(mod, args, out, l=l):
                    self.x.append(out[0].detach().clone())
                hooks.enter_context(block.self_attn.o_proj.register_forward_pre_hook(attention))
                hooks.enter_context(block.mlp.register_forward_hook(mlp))
                hooks.enter_context(block.register_forward_hook(residual))
            logits = net(self.ids, use_cache=False, logits_to_keep=1).logits[:, -1].gather(1,self.answers)
        self.clean = (logits[:,0]-logits[:,1]).cpu().numpy()
        self.donor = -self.clean[np.arange(self.B)^1]
        positions = torch.arange(self.T, device=net.device)
        mask = torch.full((self.T,self.T), torch.finfo(self.x[0].dtype).min, device=net.device).triu(1)
        self.kw = dict(attention_mask=mask[None,None], position_ids=positions[None], cache_position=positions,
                       position_embeddings=net.model.rotary_emb(self.x[0],positions[None]),use_cache=False)
        replay = self.margin(self.advance(self.x[0],0,self.L))[0]
        np.testing.assert_allclose(replay,self.clean,atol=.002,rtol=1e-4)
        self.error = float(np.max(abs(replay-self.clean)))

    def advance(self, x, start, end):
        for l in range(start,end):
            x = self.layers[l](x,**self.kw)[0]
        return x

    def margin(self, x):
        h = self.net.model.norm(x[:,-1]).reshape(-1,self.B,self.weights.shape[-1])
        logits = torch.einsum("kbh,bch->kbc",h,self.weights)
        return (logits[:,:,0]-logits[:,:,1]).cpu().numpy()

    def downstream(self, l, p, values):
        k = values.shape[0] // self.B
        x = self.x[l+1].repeat(k,1,1)
        x[:,p] = values
        return self.margin(self.advance(x,l+1,self.L))

    def map(self, donor_index=None):
        donor_index = self.event if donor_index is None else donor_index
        raw = np.broadcast_to(self.clean,(self.L,self.T,self.B)).copy()
        for l in range(self.L):
            x = self.x[l+1]
            positions = (x != x[donor_index]).any(-1).any(0).nonzero().flatten().tolist()
            for off in range(0,len(positions),4):
                group = positions[off:off+4]
                batch = x.repeat(len(group),1,1)
                for j,p in enumerate(group):
                    batch[j*self.B:(j+1)*self.B,p] = x[donor_index,p]
                raw[l,group] = self.margin(self.advance(batch,l+1,self.L))
        np.testing.assert_allclose(raw[-1,-1],-self.clean[donor_index.cpu().numpy()],atol=.002,rtol=1e-4)
        first=int((self.ids != self.ids[donor_index]).any(0).nonzero()[0])
        np.testing.assert_allclose(raw[:,:first], np.broadcast_to(self.clean,raw[:,:first].shape),atol=.002)
        return raw

    def answer_controls(self):
        opposite = torch.arange(self.B,device=self.net.device)^4
        for i,j in enumerate(opposite.tolist()):
            a,b = self.rows[i],self.rows[j]
            assert a["objects"]==b["objects"][::-1] and a["target"]==b["target"]
            ids = self.ids[i]
            differences = ids!=self.ids[j]
            assert differences.sum()==2 and set(ids[differences].tolist())==set(self.answers[i].tolist())
        noun = [self.downstream(l,-1,self.x[l+1][opposite,-1])[0] for l in range(self.L)]
        np.testing.assert_allclose(noun[-1],-self.clean[opposite.cpu().numpy()],atol=.002,rtol=1e-4)
        return dict(query_raw=pack(self.map(self.query)),noun_final_raw=pack(noun))

    def info(self):
        return dict(rows=self.rows,tokens=self.tokens,clean=self.clean.tolist(),donor=self.donor.tolist(),
                    layers=self.L,heads=self.H,verb=self.verb,name=self.name,replay_error=self.error)


def select(trace, raw):
    diff = trace.clean - raw
    contrast = (trace.clean-trace.donor).mean(dtype=np.float64)
    candidates = [(l,p) for l in range(trace.L) for p in range(trace.verb+1,trace.T-1)]
    passed = [(l,p) for l,p in candidates if contrast >= .1 and diff[l,p].mean() >= .5*contrast and
              all(diff[l,p,[i for i,r in enumerate(trace.rows) if r["query"]==q]].mean()>0 for q in (0,1))]
    site = passed[0] if passed else max(candidates,key=lambda cell:diff[cell].mean())
    return site,bool(passed)


def transfer(index, old_size, new_size):
    return int(np.floor(index*(new_size-1)/(old_size-1)+.5))


def anchor_at(trace, plan):
    layer = transfer(plan["anchor"][0],plan["layers"],trace.L)
    # Both stories share the same suffix after the update. Preserve token role.
    pos = trace.T - len(plan["tokens"][0]) + plan["anchor"][1]
    assert pos>trace.verb and pos<trace.T-1
    assert trace.tokens[0][pos]==plan["tokens"][0][plan["anchor"][1]] or pos == trace.name
    return layer,pos


@torch.inference_mode()
def measure(net,tok,templates,template,split,phase,plan):
    tr = Trace(net,tok,stories(templates,template,split))
    record = tr.info()
    if phase == "map":
        raw = tr.map()
        if plan:
            site = anchor_at(tr,plan)
            qualified = None
        else:
            site,qualified = select(tr,raw)
        l,p = site
        q = tr.downstream(l,p,tr.x[l+1][tr.query,p])[0]
        record.update(raw=pack(raw),anchor=site,qualified=qualified,query_patch=q.tolist(),
                      query_donor=(-tr.clean[np.arange(tr.B)^2]).tolist())
    elif phase == "edge":
        from event_paths import verb_study
        record.update(verb_study(tr,plan))
    else:
        from event_paths import path_study
        record.update(path_study(tr,plan))
    if phase=="edge" or (phase=="map" and net.config.model_type=="llama"):
        record.update(tr.answer_controls())
    return record
