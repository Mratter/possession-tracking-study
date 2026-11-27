import argparse
import json
import math
import os
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import digest, save_json
from .model import Transformer


def peak_rss_mib():
    if sys.platform == "win32":
        import ctypes as ct
        from ctypes import wintypes as w
        class Counters(ct.Structure):
            _fields_ = [("cb", w.DWORD), ("faults", w.DWORD)] + [
                (key, ct.c_size_t) for key in ("peak", "current", "a", "b", "c", "d", "e", "f")]
        mem = Counters()
        if not ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1), ct.byref(mem), ct.sizeof(mem)):
            raise OSError("GetProcessMemoryInfo failed")
        return mem.peak / 2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)


class Packed:
    def __init__(self, data, ctx, seed):
        self.data, self.ctx, self.seed = data, ctx, seed
        self.n = (len(data)-1)//ctx
        if not self.n:
            raise ValueError("Split too short for context")
        self.epoch = -1

    def batch(self, cursor, batch, device):
        rows = []
        for i in range(cursor, cursor+batch):
            epoch, j = divmod(i, self.n)
            if epoch != self.epoch:
                self.order = np.random.default_rng(self.seed+epoch).permutation(self.n)
                self.epoch = epoch
            start = self.order[j] * self.ctx
            rows.append(self.data[start:start+self.ctx+1])
        xy = torch.from_numpy(np.asarray(rows, dtype=np.int64)).to(device)
        return xy[:, :-1], xy[:, 1:]


@torch.inference_mode()
def evaluate(net, stream, batch, device):
    net.eval()
    ctx = net.config["context"]
    total = 0.
    for start in range(0, len(stream)-1, ctx*batch):
        length = min(ctx*batch, len(stream)-1-start)
        full = length//ctx
        for offset, b, t in [(start, full, ctx), (start+full*ctx, 1, length%ctx)]:
            if not b or not t:
                continue
            x = torch.from_numpy(stream[offset:offset+b*t].astype(np.int64)).reshape(b,t).to(device)
            y = torch.from_numpy(stream[offset+1:offset+b*t+1].astype(np.int64)).to(device)
            logits = net(x)[0]
            total += F.cross_entropy(logits.flatten(0,1), y, reduction="sum").item()
    net.train()
    return total / (len(stream)-1)


def train(c, data_dir, out, steps, marks, resume=False, stop=None):
    if steps < 1 or any(i < 1 or i > steps for i in marks):
        raise ValueError("Invalid checkpoint schedule")
    device = c["device"]
    cuda = device == "cuda"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    torch.manual_seed(c["seed"])
    random.seed(c["seed"])
    manifest_bytes = (data_dir/"manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    c = dict(c, vocab=manifest["vocab"])
    streams = {}
    for s in ("train", "valid"):
        path = data_dir/(s+".bin")
        if digest(path.read_bytes()) != manifest["splits"][s]["sha256"]:
            raise ValueError("Packed split hash mismatch")
        streams[s] = np.memmap(path, dtype="<u2", mode="r")
    out.mkdir(parents=True, exist_ok=True)
    schedule = sorted(set(marks) | {steps})
    identity = dict(config=c, data_sha=digest(manifest_bytes), tokenizer_sha=manifest["tokenizer_sha"], steps=steps, marks=schedule)
    latest = out / "resume.pt"
    if latest.exists() and not resume:
        raise ValueError("Run has checkpoints. Use --resume or a fresh directory.")
    net = Transformer(c).to(device)
    torch.manual_seed(c["seed"] + 1)
    optimizer = torch.optim.AdamW(net.parameters(), lr=c["lr"], weight_decay=0.1)
    scheduler = None
    if c.get("warmup"):
        warm = min(c["warmup"], max(1, steps//8))
        def multiplier(i):
            if i < warm:
                return (i+1)/warm
            progress = min(1., (i-warm)/max(1,steps-warm-1))
            return 0.1 + 0.45*(1+math.cos(math.pi*progress))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,multiplier)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda, init_scale=512)
    packed = Packed(streams["train"], c["context"], c["seed"])
    step, cursor, compute, elapsed, history = 0, 0, 0., 0., []
    if resume:
        if not latest.exists():
            raise ValueError("No checkpoint to resume")
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        if saved["identity"] != identity:
            raise ValueError("Checkpoint configuration, schedule or data changed")
        net.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        if scheduler:
            scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        torch.set_rng_state(saved["rng"])
        random.setstate(saved["python_rng"])
        if cuda:
            torch.cuda.set_rng_state(saved["cuda_rng"])
        step, cursor, compute, elapsed, history = (saved[k] for k in ("step","cursor","compute","elapsed","history"))
        del saved
    precision = "fp16 autocast + scaler" if cuda else "fp32"
    stats = dict(**identity, parameters=sum(p.numel() for p in net.parameters()), precision=precision,
                 device=torch.cuda.get_device_name() if cuda else platform.processor(),
                 python=platform.python_version(), torch=str(torch.__version__), cuda=torch.version.cuda,
                 platform=platform.platform())
    sync = torch.cuda.synchronize if cuda else lambda: None
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    reason = None
    window_start, window_step = compute, step
    def snapshot():
        path = out / f"step-{step:07}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(dict(identity=identity, step=step, model=net.state_dict()), tmp)
        tmp.replace(path)

    if not resume:
        history.append(dict(step=0, tokens=0, val_loss=evaluate(net, streams["valid"], c["batch"], device)))
        snapshot()
    else:
        # A process may have exited between publishing the resume state and the weights.
        if not (out / f"step-{step:07}.pt").exists():
            snapshot()
    save_json(out/"history.json", history)
    while step < steps:
        sync()
        before = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        for micro in range(c["accum"]):
            x, y = packed.batch(cursor + micro*c["batch"], c["batch"], device)
            with torch.autocast(device, dtype=torch.float16, enabled=cuda):
                logits = net(x)[0]
                loss = F.cross_entropy(logits.flatten(0,1), y.reshape(-1))/c["accum"]
            scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if (not cuda or scheduler) and not torch.isfinite(norm):
            raise FloatingPointError("Nonfinite gradient")
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        sync()
        compute += time.perf_counter()-before
        if scaler.get_scale() < previous_scale:
            continue
        cursor += c["batch"] * c["accum"]
        step += 1
        used_lr = optimizer.param_groups[0]["lr"]
        if scheduler:
            scheduler.step()
        if scheduler and (step in (8,32) or step % 100 == 0 or step == steps):
            rate = (step-window_step)*c["context"]*c["batch"]*c["accum"]/(compute-window_start)
            print(json.dumps(dict(step=step,tokens=cursor*c["context"],warm_tokens_s=rate,
                                 gradient_norm=float(norm),lr=used_lr,elapsed_s=time.perf_counter()-started)),flush=True)
            window_step, window_start = step,compute
        if step in schedule or step == stop:
            val = evaluate(net, streams["valid"], c["batch"], device)
            tokens = cursor*c["context"]
            row = dict(step=step, tokens=tokens, val_loss=val, perplexity=math.exp(val),
                       train_tokens_s=tokens/compute, elapsed_s=elapsed+time.perf_counter()-started,
                       peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20 if cuda else 0,
                       peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20 if cuda else 0,
                       peak_rss_mib=peak_rss_mib())
            row.update(gradient_norm=float(norm), lr=used_lr)
            history.append(row)
            tmp = latest.with_suffix(".tmp")
            torch.save(dict(identity=identity, step=step, cursor=cursor, compute=compute, elapsed=row["elapsed_s"],
                            history=history, model=net.state_dict(), optimizer=optimizer.state_dict(),
                            scaler=scaler.state_dict(), scheduler=scheduler.state_dict() if scheduler else None,
                            rng=torch.get_rng_state(), python_rng=random.getstate(),
                            cuda_rng=torch.cuda.get_rng_state() if cuda else None), tmp)
            tmp.replace(latest)
            snapshot()
            save_json(out/"history.json", history)
            print(out.name, json.dumps(row), flush=True)
            if c.get("patience") and len(history)-1-min(range(len(history)), key=lambda j: history[j]["val_loss"]) >= c["patience"]:
                reason = "validation plateau"
                break
            if step == stop:
                break
    save_json(out/"metrics.json", dict(**stats, completed=step==steps or reason is not None, history=history,
                                      finish_reason=reason or ("budget" if step==steps else "paused"),
                                      elapsed_s=elapsed+time.perf_counter()-started,
                                      checkpoint_bytes=sum(p.stat().st_size for p in out.glob("step-*.pt"))))
    return net


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/research.json")
    p.add_argument("--data", default="data/books")
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--marks", type=int, nargs="*", default=[])
    p.add_argument("--position", choices=["learned", "rope"])
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop", type=int, help="Exit after writing this step. Resume with the original schedule.")
    a = p.parse_args()
    config = json.loads(Path(a.config).read_text())
    if a.position:
        config["position"] = a.position
    train(config, Path(a.data), Path(a.out), a.steps, a.marks, a.resume, a.stop)

