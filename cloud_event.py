"""Run one bounded stage. Only compact item margins leave Modal."""
import json
import os
from pathlib import Path
import modal
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.6.0", "transformers==4.51.3", "accelerate==1.6.0"))

app = modal.App("interp-event-paths")
image = image.add_local_file("event_trace.py","/root/event_trace.py").add_local_file("event_paths.py","/root/event_paths.py")

@app.function(image=image,gpu="T4",cpu=(1,2),memory=(4096,24576),max_containers=1,retries=0,
              timeout=int(os.environ.get("INTERP_LIMIT","3600")),startup_timeout=180,scaledown_window=2)
def evaluate(model,rev,templates,split,phase,plans):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from event_trace import measure
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(model,revision=rev)
    net = AutoModelForCausalLM.from_pretrained(model,revision=rev,torch_dtype=torch.float32,
                    attn_implementation="eager",device_map={"":"cuda"}).eval()
    data = {}
    for template in (0,2):
        print(model,phase,split,template,flush=True)
        data[str(template)] = measure(net,tok,templates,template,split,phase,plans.get(str(template)))
    return dict(model=model,revision=rev,split=split,phase=phase,templates=data)

@app.local_entrypoint()
def main(model:str,phase:str,ref:str):
    from prompts import TEMPLATES
    folder = Path("results/event")
    folder.mkdir(parents=True,exist_ok=True)
    operation,split = phase.split("-")[1:]
    plans = {}
    if operation=="edge" and split=="discovery":
        plans = json.loads((folder/"windows.json").read_text())
    elif (operation,split)!=("map","discovery"):
        prior = operation if operation in ("paths","edge") and split=="fresh" else "map"
        plans = json.loads((folder/f"Qwen2.5-1.5B-{prior}-discovery.json").read_text())["templates"]
        plans = {t:{k:r[k] for k in ("anchor","layers","heads","tokens","senders","receivers","window") if k in r} for t,r in plans.items()}
    name = model.split("/")[-1]
    rev = json.loads(Path(f"results/modern/behavior/{name}.json").read_text())["revision"]
    result = evaluate.remote(model,rev,TEMPLATES,split,operation,plans)
    dest = folder/f"{name}-{operation}-{split}.json"
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(result,separators=(",",":"),allow_nan=False)+"\n")
    temp.replace(dest)

