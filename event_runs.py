"""Continue missing stages of the registered search, one worker at a time."""
import json
from event_results import FOLDER, windows
from modern_runs import run

QWEN = "Qwen/Qwen2.5-1.5B"
SMALL = "Qwen/Qwen2.5-0.5B"
SMOL = "HuggingFaceTB/SmolLM2-1.7B"


def stage(model,phase):
    run(model,"event-"+phase,timeout=1800,gpu="T4")


if __name__=="__main__":
    stage(QWEN,"map-discovery")
    (FOLDER/"windows.json").write_text(json.dumps(windows(),indent=2)+"\n")
    for model,phase in ((QWEN,"paths-discovery"),(QWEN,"edge-discovery"),(QWEN,"map-fresh"),
                       (QWEN,"paths-fresh"),(QWEN,"edge-fresh"),(SMALL,"map-fresh"),(SMALL,"paths-fresh"),
                       (SMALL,"edge-fresh"),(SMOL,"map-fresh")):
        stage(model,phase)
