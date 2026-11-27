"""Check fixed controls, replay the pilot and summarize available study records."""
import csv
import json
import math
import re
from pathlib import Path
from statistics import mean

from assay import PILOT, evaluate, margin, summary
from prompts import LEXICON, examples

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def control_scores(split):
    rows = list(examples(split))
    assert len({r["prompt"] for r in rows}) == len(rows) == 384
    assert all(r["target"] in (0, 1) for r in rows)
    for r in rows:
        words = re.findall(r"\b\w+\b", r["prompt"])
        x, y = r["objects"]
        assert words.count(x) == words.count(y) == 1 and words.index(x) < words.index(y)
        assert r["target"] == (1 - r["query"] if r["trade"] else r["query"])
    scores = dict(first=mean(r["target"] == 0 for r in rows),
                  recent=mean(r["target"] == 1 for r in rows),
                  original_owner=mean(r["target"] == r["query"] for r in rows),
                  frequency_random_tie=0.5)
    assert all(v == 0.5 for v in scores.values())
    return scores


def main():
    vocab = [{w for pairs in groups for pair in pairs for w in pair} for groups in LEXICON.values()]
    assert all(a.isdisjoint(b) for i, a in enumerate(vocab) for b in vocab[i + 1:])
    baselines = {split: control_scores(split) for split in LEXICON}
    saved = json.loads((RESULTS / "pilot.json").read_text())
    replay = ROOT / "work/pilot-replay.json"
    evaluate(PILOT, "pilot", replay, "cpu")
    fresh = json.loads(replay.read_text())
    assert fresh["summary"] == summary(fresh["rows"])
    assert saved["sha256"] == fresh["sha256"] and len(saved["rows"]) == len(fresh["rows"])
    for a, b in zip(saved["rows"], fresh["rows"]):
        assert {k:v for k,v in a.items() if k not in ("logits","mass")} == {
            k:v for k,v in b.items() if k not in ("logits","mass")}
        assert all(math.isclose(x, y, abs_tol=1e-5) for x, y in zip(a["logits"], b["logits"]))
        assert math.isclose(a["mass"], b["mass"], abs_tol=1e-6)
    assert saved["summary"] == summary(saved["rows"])
    trials = [r for r in fresh["rows"] if r["kind"] == "story"]
    paired = list(zip(trials[::2], trials[1::2]))
    assert all(a["pair"] == b["pair"] for a, b in paired)
    ledger = Path("E:/Flagships/_orchestrator/modal-ledger.csv")
    with ledger.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        assert {"project","status","usd_estimate"} <= set(reader.fieldnames)
        costs = [r for r in reader if r["project"].strip().lower() == "interp"]
    actual = [r for r in costs if r["status"].lower() in {"actual", "posted"}]
    report = dict(pilot=fresh["summary"], pilot_correct=sum(margin(r) > 0 for r in trials),
                  pair_correct=sum(margin(a)>0 and margin(b)>0 for a,b in paired),
                  baselines=baselines, modal_rows=costs, modal_actual_usd=sum(float(r["usd_estimate"]) for r in actual))
    (RESULTS / "check.json").write_text(json.dumps(report, indent=2) + "\n")
    print("PASS", report["pilot_correct"], "/", len(trials), "individual;",
          report["pair_correct"], "/", len(paired), "pairs; Modal USD", report["modal_actual_usd"])


if __name__ == "__main__":
    main()
