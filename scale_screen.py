"""Execute the registered final-checkpoint stopping rule in order."""
import json
from pathlib import Path
import subprocess
import sys
from assay import summary

def run(model,step=143000):
    dest=Path(f"results/scale/{model}-step{step}.json")
    if not dest.is_file():
        subprocess.run([sys.executable,"-B","budget_run.py",model,str(step)],check=True)
    return summary(json.loads(dest.read_text())["rows"])["passed"]

if __name__=="__main__":
    for size in ("31m","70m","160m","410m","1b","1.4b","2.8b","6.9b","12b"):
        seeds = (1,2,3) if size.endswith("m") else (1234,)
        models = [f"pythia-{size}"+(f"-seed{s}" if s!=1234 else "") for s in seeds]
        if run(models[0]):
            replicated = [run(m) for m in models[1:]]
            if all(replicated):
                for step in (0,1000,4000,16000,32000,64000,96000):
                    for m in models:
                        run(m,step)
                break
