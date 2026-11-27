"""Fetch pinned public Pythia weights and evaluate the fixed batteries locally."""
import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path("work/hf").resolve()))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch
from tokenizers import Tokenizer
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from assay import encoded, family_summary, score, sha, summary
from tinylm.data import save_json

REVISIONS = {1:"370bf994df50ae0467c1acb7b2df049ac3133658",
             2:"9c4ad2f010290e885be25d37fe093b1f5ce161e9",
             3:"0487df47f76a78021abdce55495a08b8f9584788"}


def fetch(seed):
    model = f"EleutherAI/pythia-14m-seed{seed}"
    rev = REVISIONS[seed]
    directory = Path("work") / f"pythia-{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    url = "https://huggingface.co"
    with urllib.request.urlopen(f"{url}/api/models/{model}/tree/{rev}",timeout=30) as response:
        tree = {r["path"]:r for r in json.load(response)}
    hashes = {}
    for name in ("pytorch_model.bin","config.json","tokenizer.json"):
        metadata = tree[name]
        dest = directory / name
        if not dest.exists():
            tmp = dest.with_suffix(".chunks")
            size = metadata["size"]
            offset = tmp.stat().st_size if tmp.exists() else 0
            while offset < size:
                end = min(offset+4*1024**2,size)-1
                request = urllib.request.Request(f"{url}/{model}/resolve/{rev}/{name}?chunk={offset}",
                                                 headers={"Range":f"bytes={offset}-{end}"})
                for attempt in range(3):
                    try:
                        with urllib.request.urlopen(request,timeout=35) as source:
                            if source.status==200 and offset==0:
                                data = source.read(size+1)
                                assert len(data)==size
                            else:
                                assert source.headers["Content-Range"]==f"bytes {offset}-{end}/{size}"
                                data = source.read(end-offset+2)
                                assert len(data)==end-offset+1
                        break
                    except (OSError, TimeoutError):
                        if attempt==2:
                            raise
                        time.sleep(1+attempt)
                with tmp.open("ab") as out:
                    out.write(data)
                offset += len(data)
            tmp.replace(dest)
        assert dest.stat().st_size == metadata["size"]
        hashes[name] = sha(dest)
        if "lfs" in metadata:
            assert hashes[name] == metadata["lfs"]["oid"]
        else:
            raw = dest.read_bytes()
            assert hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest() == metadata["oid"]
    return directory, dict(model=model, revision=rev, step=143000, sha256=hashes)


class Pythia(torch.nn.Module):
    def __init__(self, directory):
        super().__init__()
        cfg = GPTNeoXConfig.from_json_file(directory / "config.json")
        cfg._attn_implementation = "eager"
        self.lm = GPTNeoXForCausalLM(cfg)
        state = torch.load(directory / "pytorch_model.bin", weights_only=True, map_location="cpu")
        # Older NeoX releases serialized their fixed causal mask and rotary frequencies.
        missing, extra = self.lm.load_state_dict(state, strict=False)
        assert not missing and all(k.endswith((".attention.bias",".attention.masked_bias",
                                               ".attention.rotary_emb.inv_freq")) for k in extra), (missing,extra)
        self.eval()

    def forward(self, ids):
        return (self.lm(ids, use_cache=False, logits_to_keep=1).logits,)


def main():
    torch.set_num_threads(2)
    for seed in REVISIONS:
        directory, source = fetch(seed)
        model = Pythia(directory)
        tok = Tokenizer.from_file(str(directory / "tokenizer.json"))
        for split in ("discovery","test"):
            for family in (False,True):
                rows = encoded(split,tok,model.lm.config.max_position_embeddings,family)
                score(model,rows,"cpu")
                result = family_summary(rows) if family else summary(rows)
                name = f"pythia-{seed}-{split}" + ("-family" if family else "")
                record = dict(**source, seed=seed, split=split, family=family, device="cpu",
                              parameters=sum(p.numel() for p in model.parameters()), summary=result, rows=rows)
                dest = Path("results") / (name+".json")
                tmp = dest.with_suffix(".tmp")
                tmp.write_text(json.dumps(record, separators=(",",":"), allow_nan=False)+"\n")
                tmp.replace(dest)
                print(name, result.get("accuracy", result.get("family",{}).get("overall")), flush=True)


if __name__ == "__main__":
    main()
