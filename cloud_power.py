"""Run one bounded stage of the powered search. Only compact item margins leave Modal."""
import json
import os
from pathlib import Path
import modal

image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.6.0", "transformers==4.51.3", "accelerate==1.6.0")
         .add_local_file("event_trace.py","/root/event_trace.py").add_local_file("event_paths.py","/root/event_paths.py")
         .add_local_file("event_power.py","/root/event_power.py"))
app = modal.App("interp-event-power")


@app.function(image=image,gpu="T4",cpu=(1,2),memory=(4096,24576),max_containers=1,retries=0,
              timeout=int(os.environ.get("INTERP_LIMIT","1800")),startup_timeout=180,scaledown_window=2)
def evaluate(model,rev,small,small_rev,templates,stage,plan):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from event_power import measure
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(model,revision=rev)
    other = AutoTokenizer.from_pretrained(small,revision=small_rev)
    net = AutoModelForCausalLM.from_pretrained(model,revision=rev,torch_dtype=torch.float32,
                    attn_implementation="eager",device_map={"":"cuda"}).eval()
    print(model,stage,flush=True)
    return dict(model=model,revision=rev,**measure(net,tok,[tok,other],templates,stage,plan))


@app.function(image=image,gpu="T4",cpu=(1,2),memory=(4096,24576),max_containers=1,
              timeout=int(os.environ.get("INTERP_LIMIT","1800")),startup_timeout=180,scaledown_window=2)
def stream(model,rev,small,small_rev,templates,skip):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from event_power import stream_maps
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(model,revision=rev)
    other = AutoTokenizer.from_pretrained(small,revision=small_rev)
    net = AutoModelForCausalLM.from_pretrained(model,revision=rev,torch_dtype=torch.float32,
                    attn_implementation="eager",device_map={"":"cuda"}).eval()
    yield from stream_maps(net,tok,[tok,other],templates,skip)


@app.local_entrypoint()
def main(stage:str):
    from prompts import TEMPLATES
    folder = Path("results/power")
    folder.mkdir(parents=True,exist_ok=True)
    plan = {}
    if stage in ("circuits","long"):
        sel = json.loads((folder/"selection.json").read_text())
        edge = json.loads(Path("results/event/Qwen2.5-1.5B-edge-discovery.json").read_text())["templates"]
        plan = dict(edge={t:{k:r[k] for k in ("anchor","layers","heads","tokens","senders","receivers","window")} for t,r in edge.items()},
                    new=sel["new"],union=sel["union"])
    rev = lambda name: json.loads(Path(f"results/modern/behavior/{name}.json").read_text())["revision"]
    if stage == "mapstream":
        dest = folder/"maps.jsonl"
        done = [json.loads(s) for s in dest.read_text().splitlines()] if dest.exists() else []
        skip = [[d["names"],d["nouns"]] for d in done[1:]]
        with dest.open("a" if done else "w") as f:
            for part in stream.remote_gen("Qwen/Qwen2.5-1.5B",rev("Qwen2.5-1.5B"),"Qwen/Qwen2.5-0.5B",rev("Qwen2.5-0.5B"),TEMPLATES,skip):
                if done and "lexicon" in part:
                    assert json.loads(json.dumps(part["lexicon"]))==done[0]["lexicon"]
                    continue
                f.write(json.dumps(part,separators=(",",":"),allow_nan=False)+"\n")
                f.flush()
                print("group done",part.get("names"),part.get("nouns"),flush=True)
        return
    result = evaluate.remote("Qwen/Qwen2.5-1.5B",rev("Qwen2.5-1.5B"),"Qwen/Qwen2.5-0.5B",rev("Qwen2.5-0.5B"),
                             TEMPLATES,stage,plan)
    dest = folder/f"{stage}.json"
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(result,separators=(",",":"),allow_nan=False)+"\n")
    temp.replace(dest)
