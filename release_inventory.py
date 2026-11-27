"""Look for distinct published weight revisions, using Hub metadata only."""
import json
from pathlib import Path
import subprocess
from urllib.parse import urlencode

def fetch(url):
    return json.loads(subprocess.check_output(["curl","-fsSL","--connect-timeout","8","--max-time","25","--retry","2",url]))

def main():
    model="Qwen/Qwen2.5-1.5B"
    api="https://huggingface.co/api/models/"
    refs=fetch(api+model+"/refs")
    commits=fetch(api+model+"/commits/main")
    # LFS object names identify identical weights even when repository commits differ.
    history=[]
    for commit in commits:
        files=fetch(api+model+"/tree/"+commit["id"])
        weights={f["path"]:f.get("lfs",{}).get("oid",f["oid"]) for f in files
                 if f["path"].endswith((".safetensors",".bin"))}
        history.append(dict(commit=commit["id"],title=commit["title"],weights=weights))
    releases=fetch(api+"?"+urlencode({"author":"Qwen","search":"Qwen2.5-1.5B","limit":100}))
    out=dict(model=model,refs=refs,history=history,publisher_search=[r["id"] for r in releases])
    Path("results/modern/release-history.json").write_text(json.dumps(out,indent=2)+"\n")
    print("refs",[r["name"] for r in refs["branches"]],"weight manifests",len({tuple(sorted(r["weights"].items())) for r in history if r["weights"]}))
if __name__=="__main__":
    main()
