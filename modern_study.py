"""Resume the registered grid and run the prespecified same-family contrast."""
import json
from pathlib import Path
from modern_runs import GRID, run
from assay import summary


def selected():
    for prefix in ("Qwen/","HuggingFaceTB/"):
        for instruct in (False,True):
            previous=None
            for model in GRID:
                if not model.startswith(prefix) or model.endswith("-Instruct")!=instruct:
                    continue
                path=Path("results/modern/behavior")/(model.split("/")[-1]+".json")
                passed=summary(json.loads(path.read_text())["rows"])["passed"]
                if passed and previous:
                    return model,previous
                previous=None if passed else model
    return None


if __name__=="__main__":
    for model in GRID:
        run(model)
    boundary=selected()
    if boundary is None:
        raise SystemExit("No within-series fail-to-pass boundary; inspect results before intervention")
    for model in boundary:
        size=model.split("-")[1]
        # Allow time for the exhaustive component screen and both matched test distributions.
        run(model,phase="causal",timeout=2400)
