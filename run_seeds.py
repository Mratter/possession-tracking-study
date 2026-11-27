"""Run the three fixed TinyStories replications serially, resuming the latest save."""
import json
import msvcrt
import os
import shutil
import subprocess
import time
from pathlib import Path

from assay import ASSETS, sha
from tinylm.data import save_json
from tinylm.train import train

ROOT = Path(__file__).resolve().parent
DATA = Path("E:/TinyLM/data/story")
STEPS = 12288
MARKS = [32, 128, 256, 512, 768, 1024, *range(1536, STEPS + 1, 768)]
SEEDS = (1701, 1702, 1703)


def free_gpu():
    line = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free,utilization.gpu",
                                    "--format=csv,noheader,nounits", "-i", "0"], text=True)
    return [int(v.strip()) for v in line.strip().split(",")]


def main():
    os.chdir(ROOT)
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    assert sha(DATA / "manifest.json") == sha(ASSETS / "manifest.json")
    assert sha(DATA / "tokenizer.json") == sha(ASSETS / "tokenizer.json")
    assert len(MARKS) == 21 and len(set(MARKS)) == 21 and MARKS[-1] == STEPS
    config = json.loads((ASSETS / "story.json").read_text())
    with (runs / "training.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        for seed in SEEDS:
            output = runs / str(seed)
            metrics = output / "metrics.json"
            if not (metrics.exists() and json.loads(metrics.read_text())["completed"]):
                while True:
                    free, utilization = free_gpu()
                    if free >= 3800 and utilization <= 35:
                        break
                    print(f"GPU busy: {free} MiB free, {utilization}% load", flush=True)
                    time.sleep(60)
                print(f"Starting seed {seed}, {free} MiB free, {utilization}% load", flush=True)
                if shutil.disk_usage(ROOT).free < 1_300_000_000:
                    raise OSError("Insufficient disk space for a trajectory")
                train(dict(config, seed=seed, patience=0), DATA, output, STEPS, MARKS,
                      resume=(output / "resume.pt").exists())
            record = json.loads(metrics.read_text())
            assert [r["step"] for r in record["history"]] == [0, *MARKS]
            assert record["history"][-1]["tokens"] == 100663296
            record["weights_sha256"] = {p.name:sha(p) for p in sorted(output.glob("step-*.pt"))}
            assert len(record["weights_sha256"]) == len(MARKS) + 1
            save_json(ROOT / "results" / f"train-{seed}.json", record)


if __name__ == "__main__":
    main()
