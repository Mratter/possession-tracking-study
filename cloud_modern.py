"""Frozen story completion on public weights in a disposable Modal worker."""
import json
import os
from pathlib import Path

import modal

app = modal.App("interp-modern-controls")
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.6.0", "transformers==4.51.3", "accelerate==1.6.0"))


@app.function(image=(image.add_local_file(Path(__file__).with_name("modern_patch.py"),"/root/modern_patch.py") if os.environ.get("INTERP_CAUSAL")=="1" else image), gpu=os.getenv("INTERP_GPU", "T4"), cpu=(1, 2),
              memory=(4096, 24576), timeout=int(os.getenv("INTERP_LIMIT", "900")),
              startup_timeout=180, retries=0, max_containers=1, scaledown_window=2)
def measure(model, rows, phase, ref):
    import torch
    from huggingface_hub import model_info, list_repo_refs
    from itertools import groupby
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    info = model_info(model, revision=ref)
    license_name = model_info(model).card_data.get("license")
    assert license_name in ("apache-2.0", "qwen-research", "other"), license_name
    tok = AutoTokenizer.from_pretrained(model, revision=info.sha)
    net = AutoModelForCausalLM.from_pretrained(model, revision=info.sha, torch_dtype=torch.float32,
        attn_implementation="eager", device_map={"": "cuda"}).eval()
    for row in rows:
        ids = tok.encode(row["prompt"])
        choices = [tok.encode(" "+w, add_special_tokens=False) for w in row["objects"]]
        assert len(ids) <= net.config.max_position_embeddings and len(set(tuple(c) for c in choices)) == 2
        assert all(len(c)==1 and tok.encode(row["prompt"]+" "+w)==ids+c for c,w in zip(choices,row["objects"]))
        row.update(ids=ids, choices=[c[0] for c in choices])
    refs = list_repo_refs(model)
    record = dict(model=model, revision=info.sha, ref=ref, license=license_name,
                  refs=[b.name for b in [*refs.branches,*refs.tags]], gpu=torch.cuda.get_device_name(),
                  parameters=sum(p.numel() for p in net.parameters()), torch=str(torch.__version__))
    if phase == "causal":
        from modern_patch import analyze
        return dict(**record, **analyze(net,rows))
    with torch.inference_mode():
        for _, group in groupby(sorted(rows,key=lambda r:len(r["ids"])),key=lambda r:len(r["ids"])):
            group = list(group)
            for start in range(0,len(group),16):
                batch = group[start:start+16]
                ids = torch.tensor([r["ids"] for r in batch], device="cuda")
                choices = torch.tensor([r["choices"] for r in batch], device="cuda")
                logits = net(ids,use_cache=False,logits_to_keep=1).logits[:,-1,:]
                mass = logits.softmax(-1).gather(1,choices).sum(1)
                for row,two,p in zip(batch,logits.gather(1,choices).tolist(),mass.tolist()):
                    row.update(logits=two,mass=p)
    return dict(**record, rows=rows)


@app.local_entrypoint()
def main(model: str, phase: str="behavior", ref: str="main"):
    from prompts import examples, copy_controls
    rows = [dict(r,kind="story") for r in examples("test")]
    if phase == "causal":
        rows += [dict(r,kind="story") for r in examples("discovery")]
    else:
        rows.extend(dict(r,kind="copy") for r in copy_controls("test"))
    pinned=ref
    if phase=="causal":
        prior=Path("results/modern/behavior")/(model.split("/")[-1]+".json")
        pinned=json.loads(prior.read_text())["revision"]
    record = measure.remote(model, rows, phase, pinned)
    dest = Path("results/modern") / phase / (model.split("/")[-1] + ("" if ref=="main" else "-"+ref) + ".json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(record, allow_nan=False,separators=(",",":"))+"\n")
    temp.replace(dest)


