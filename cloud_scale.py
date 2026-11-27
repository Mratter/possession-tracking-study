"""One remote Pythia evaluation. Launch through budget_run.py."""
import json
import os
from pathlib import Path

import modal

gpu = os.environ.get("INTERP_GPU", "T4")
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.6.0", "transformers==4.51.3", "accelerate==1.6.0"))
app = modal.App("interp-possession-sweep")

@app.function(image=image, gpu=gpu, timeout=900, startup_timeout=180,
              cpu=(1, 2), memory=(4096, 16384), max_containers=1, retries=0,
              scaledown_window=2)
def measure(model_id, step, prompts):
    import torch
    from huggingface_hub import model_info
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from itertools import groupby
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    info = model_info(model_id, revision=f"step{step}")
    card = model_info(model_id).card_data
    if not card or card.get("license") != "apache-2.0":
        raise ValueError(f"License requires review for {model_id}")
    tok = AutoTokenizer.from_pretrained(model_id, revision=info.sha)
    net = AutoModelForCausalLM.from_pretrained(model_id, revision=info.sha, torch_dtype=torch.float32,
        attn_implementation="eager", device_map={"":"cuda"}).eval()
    for row in prompts:
        ids = tok.encode(row["prompt"])
        choices = [tok.encode(" "+w) for w in row["objects"]]
        assert len(ids) <= net.config.max_position_embeddings
        assert all(len(c)==1 and tok.encode(row["prompt"]+" "+w)==ids+c for c,w in zip(choices,row["objects"]))
        row.update(ids=ids, choices=[c[0] for c in choices])
    with torch.inference_mode():
        for _, group in groupby(sorted(prompts,key=lambda r:len(r["ids"])),key=lambda r:len(r["ids"])):
            rows = list(group)
            for start in range(0,len(rows),8):
                batch = rows[start:start+8]
                ids = torch.tensor([r["ids"] for r in batch], device="cuda")
                choices = torch.tensor([r["choices"] for r in batch], device="cuda")
                logits = net(ids,use_cache=False).logits[:,-1,:]
                mass = logits.softmax(-1).gather(1,choices).sum(1)
                for row,two,p in zip(batch,logits.gather(1,choices).tolist(),mass.tolist()):
                    row.update(logits=two,mass=p)
    return dict(model=model_id,revision=info.sha,step=step,license=card["license"],rows=prompts,
                gpu=torch.cuda.get_device_name(),parameters=sum(p.numel() for p in net.parameters()))

@app.local_entrypoint()
def main(model: str, step: int=143000):
    from prompts import examples, copy_controls
    rows = [dict(r,kind="story") for r in examples("test")]
    rows.extend(dict(r,kind="copy") for r in copy_controls("test"))
    record = measure.remote("EleutherAI/"+model,step,rows)
    dest = Path("results/scale")/f"{model}-step{step}.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(record,allow_nan=False,separators=(",",":")))

