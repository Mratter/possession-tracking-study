"""Resumable stream for the final-position decomposition. Only margins leave Modal."""
import json
import os
from pathlib import Path
import modal

image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.6.0", "transformers==4.51.3", "accelerate==1.6.0")
         .add_local_file("event_trace.py","/root/event_trace.py").add_local_file("event_paths.py","/root/event_paths.py")
         .add_local_file("event_power.py","/root/event_power.py").add_local_file("decomp.py","/root/decomp.py"))
app = modal.App("interp-decomp")


@app.function(image=image,gpu="T4",cpu=(1,2),memory=(4096,24576),max_containers=1,
              timeout=int(os.environ.get("INTERP_LIMIT","1800")),startup_timeout=180,scaledown_window=2)
def run(model,rev,small,small_rev,templates,stage,plan,skip):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from decomp import stream
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(model,revision=rev)
    other = AutoTokenizer.from_pretrained(small,revision=small_rev)
    net = AutoModelForCausalLM.from_pretrained(model,revision=rev,torch_dtype=torch.float32,
                    attn_implementation="eager",device_map={"":"cuda"}).eval()
    yield from stream(net,tok,[tok,other],templates,stage,plan,skip)


@app.local_entrypoint()
def main(stage:str):
    from prompts import TEMPLATES
    folder = Path("results/decomp")
    folder.mkdir(parents=True,exist_ok=True)
    plan = dict(positions=True) if stage=="rank" else json.loads((folder/"plan.json").read_text())
    rev = lambda name: json.loads(Path(f"results/modern/behavior/{name}.json").read_text())["revision"]
    dest = folder/f"{stage}.jsonl"
    done = [json.loads(s) for s in dest.read_text().splitlines()] if dest.exists() else []
    skip = [[d["names"],d["nouns"]] for d in done[1:]]
    with dest.open("a" if done else "w") as f:
        for part in run.remote_gen("Qwen/Qwen2.5-1.5B",rev("Qwen2.5-1.5B"),"Qwen/Qwen2.5-0.5B",rev("Qwen2.5-0.5B"),
                                   TEMPLATES,stage,plan,skip):
            if done and "lexicon" in part:
                assert json.loads(json.dumps(part["lexicon"]))==done[0]["lexicon"]
                continue
            f.write(json.dumps(part,separators=(",",":"),allow_nan=False)+"\n")
            f.flush()
            print("saved",part.get("names"),part.get("nouns"),flush=True)
