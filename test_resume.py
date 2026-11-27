"""Small, offline regression check for the study's compact checkpoints."""
import contextlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from tinylm.data import digest
from tinylm.train import train


def check_resume():
    work = Path("work")
    work.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as scratch, contextlib.redirect_stdout(io.StringIO()):
        root = Path(scratch)
        stream = np.random.default_rng(9).integers(0,16,96,dtype="<u2").tobytes()
        splits = {}
        for name in ("train","valid"):
            (root/f"{name}.bin").write_bytes(stream)
            splits[name] = {"sha256":digest(stream)}
        (root/"manifest.json").write_text(json.dumps(dict(splits=splits,vocab=16,tokenizer_sha="fixture")))
        cfg = dict(device="cpu",width=16,heads=2,layers=2,position="rope",hidden=32,
                   context=8,batch=2,accum=1,warmup=1,dropout=0.1,seed=19,lr=0.001,story_boundaries=True)
        uninterrupted, resumed = root/"full",root/"partial"
        train(cfg,root,uninterrupted,4,[2])
        train(cfg,root,resumed,4,[2],stop=2)
        train(cfg,root,resumed,4,[2],resume=True)
        for step in (0,2,4):
            name = f"step-{step:07}.pt"
            a = torch.load(uninterrupted/name,weights_only=True)
            b = torch.load(resumed/name,weights_only=True)
            assert a["identity"]==b["identity"] and a["step"]==b["step"]==step
            assert all(torch.equal(t,b["model"][k]) for k,t in a["model"].items())
        a,b = [torch.load(path/"resume.pt",weights_only=True) for path in (uninterrupted,resumed)]
        assert a["cursor"]==b["cursor"] and a["scheduler"]==b["scheduler"] and torch.equal(a["rng"],b["rng"])
        assert [r["val_loss"] for r in a["history"]]==[r["val_loss"] for r in b["history"]]
        for key,state in a["optimizer"]["state"].items():
            assert all(torch.equal(v,b["optimizer"]["state"][key][k]) for k,v in state.items())


if __name__ == "__main__":
    check_resume()
    print("CPU checkpoint restart reproduced the uninterrupted run.")
