"""Complete the registered behavioral trajectories on CPU, using local weights only."""
import json
from pathlib import Path
from assay import evaluate
from run_seeds import SEEDS, STEPS

if __name__ == "__main__":
    for seed in SEEDS:
        log = json.loads(Path(f"results/train-{seed}.json").read_text())
        assert log["completed"]
        for step in [STEPS, *(v["step"] for v in log["history"] if v["step"] != STEPS)]:
            weights = Path(f"runs/{seed}/step-{step:07}.pt")
            for family in (False, True):
                suffix = "-family" if family else ""
                dest = Path(f"results/tiny-{seed}/step-{step}{suffix}.json")
                if not dest.exists():
                    evaluate(weights, "test", dest, "cpu", family)
                assert json.loads(dest.read_text())["sha256"] == log["weights_sha256"][weights.name]
