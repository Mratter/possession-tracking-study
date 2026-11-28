"""Check fixed controls, replay the pilot and summarize available study records."""
import csv
import json
import math
import re
from pathlib import Path
from statistics import mean
import numpy as np

from assay import PILOT, evaluate, family_summary, margin, sha, summary
from family import family_rows
from prompts import LEXICON, copy_controls, examples
from test_resume import check_resume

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
    import torch
    torch.set_num_threads(2)
    check_resume()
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
    family_path = RESULTS / "pilot-family.json"
    family_replay = ROOT / "work/family-replay.json"
    evaluate(PILOT, "pilot", family_replay, "cpu", family=True)
    family = json.loads(family_replay.read_text())
    assert family["summary"] == json.loads(family_path.read_text())["summary"]
    for split in LEXICON:
        items = list(family_rows(split))
        assert len({r["prompt"] for r in items}) == len(items) == 448
        for kind in ("family", "give"):
            group = [r for r in items if r["kind"]==kind]
            for key in ("child_has_toy", "trade", "target"):
                assert sum(r[key] for r in group)*2 == len(group)
    public = {}
    for path in sorted(RESULTS.glob("pythia-*-*.json")):
        record = json.loads(path.read_text())
        weights = ROOT / "work" / f"pythia-{record['seed']}" / "pytorch_model.bin"
        assert sha(weights) == record["sha256"]["pytorch_model.bin"]
        compute = family_summary if record["family"] else summary
        expected = list(family_rows(record["split"])) if record["family"] else [
            *examples(record["split"]), *copy_controls(record["split"])]
        for item, observed in zip(expected,record["rows"],strict=True):
            assert all(observed[key] == value for key,value in item.items())
        assert compute(record["rows"]) == record["summary"]
        if record["split"]=="test":
            public[path.stem] = record["summary"]
    interventions = {}
    for path in sorted((RESULTS/"causal").glob("*/step-*.json")):
        record = json.loads(path.read_text())
        raw_path = path.with_suffix(".npz")
        assert sha(raw_path) == record["raw_sha256"]
        with np.load(raw_path,allow_pickle=False) as archive:
            raw = archive["margins"]
        assert raw.shape == (2+100*len(record["modes"]),384) and np.isfinite(raw).all()
        selection = json.loads((path.parent/"selection.json").read_text())
        assert selection["selected"]==record["selected"]
        discovery = path.parent/"discovery.npz"
        assert sha(discovery)==selection["raw_sha256"]
        with np.load(discovery,allow_pickle=False) as archive:
            screen = archive["margins"]
        np.testing.assert_allclose(screen[-1],screen[1],atol=5e-5,rtol=1e-5)
        drops = (screen[0]-screen[2:-1]).mean(axis=1,dtype=np.float64)
        assert [selection["components"][i] for i in np.argsort(-drops,kind="stable")[:3]]==record["selected"]
        contrast = float((raw[0]-raw[1]).mean(dtype=np.float64))
        assert math.isclose(contrast,record["contrast"])
        for i,mode in enumerate(record["modes"]):
            arr = (raw[0]-raw[2+100*i:102+100*i]).mean(axis=1,dtype=np.float64)
            assert math.isclose(arr[0],record[mode]["selected"])
            np.testing.assert_allclose(arr[1:],record[mode]["random"],rtol=1e-12)
            assert math.isclose(sorted(arr[1:])[94],record[mode]["random95"])
        recovery = record["patch"]["selected"]/contrast if contrast>=0.1 else None
        assert recovery==record["recovery"]
        interventions[f"{path.parent.name}/{record['step']}"] = dict(contrast=contrast,recovery=recovery)
    battery_tiny = [*examples("test"),*copy_controls("test")]
    training = {}
    for seed in (1701,1702,1703):
        out = ROOT / "runs" / str(seed)
        if (out / "history.json").exists():
            history = json.loads((out / "history.json").read_text())
            steps = [r["step"] for r in history]
            assert steps == sorted(set(steps))
            assert all(r["tokens"]==r["step"]*8192 and math.isfinite(r["val_loss"]) for r in history)
            assert all((out / f"step-{s:07}.pt").is_file() for s in steps)
            training[seed] = dict(history=history,last_weights_sha256=sha(out / f"step-{steps[-1]:07}.pt"))
        final = RESULTS/f"train-{seed}.json"
        if final.is_file():
            log = json.loads(final.read_text())
            assert log["completed"] and len(log["weights_sha256"])==22
            assert all(sha(out/name)==digest for name,digest in log["weights_sha256"].items())
            for path in sorted((RESULTS/f"tiny-{seed}").glob("step-*.json")):
                measured = json.loads(path.read_text())
                assert measured["sha256"]==log["weights_sha256"][f"step-{measured['step']:07}.pt"]
                compute = family_summary if path.stem.endswith("-family") else summary
                expected_rows = (family_rows("test") if compute is family_summary else battery_tiny)
                for expected_row, observed in zip(expected_rows,measured["rows"],strict=True):
                    assert all(observed[k]==v for k,v in expected_row.items())
                assert compute(measured["rows"])==measured["summary"]
    scale = {}
    battery = [dict(r,kind="story") for r in examples("test")]
    battery.extend(dict(r,kind="copy") for r in copy_controls("test"))
    for path in sorted((RESULTS/"scale").glob("*.json")):
        record = json.loads(path.read_text())
        assert path.stem == f"{record['model'].split('/')[-1]}-step{record['step']}"
        assert re.fullmatch(r"[0-9a-f]{40}",record["revision"])
        assert record["license"]=="apache-2.0"
        for expected,actual_row in zip(battery,record["rows"],strict=True):
            assert all(actual_row[k]==v for k,v in expected.items())
            assert len(actual_row["logits"])==2 and all(math.isfinite(v) for v in actual_row["logits"])
            assert len(set(actual_row["choices"]))==2 and 0<=actual_row["mass"]<=1
        scale[path.stem]=summary(record["rows"])
    if all((RESULTS/f"tiny-{s}/step-12288.json").exists() for s in (1701,1702,1703)):
        from summarize_behavior import main as summarize_v2
        summarize_v2()
    corpus = json.loads((RESULTS / "corpus-habits.json").read_text())
    assert sha(Path("E:/TinyLM/data/story/train.bin")) == corpus["train_sha256"]
    for role,c in corpus["mentions_and_actions"].items():
        assert all(math.isclose(c[k]*1000/c["mentions"],v) for k,v in corpus["per_1000_role_mentions"][role].items())
    trials = [r for r in fresh["rows"] if r["kind"] == "story"]
    paired = list(zip(trials[::2], trials[1::2]))
    assert all(a["pair"] == b["pair"] for a, b in paired)
    ledger = Path("E:/Flagships/_orchestrator/modal-ledger.csv")
    with ledger.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        assert {"project","status","usd_estimate"} <= set(reader.fieldnames)
        costs = [r for r in reader if r["project"].strip().lower() == "interp"]
    actual = {r["purpose"]:r for r in costs if r["status"].lower() in {"actual","posted"}}.values()
    billing_path = RESULTS/"modal-billing.json"
    if billing_path.exists():
        receipts=json.loads(billing_path.read_text())
        if (RESULTS/"modern/billing.json").exists():
            receipts+=json.loads((RESULTS/"modern/billing.json").read_text())
        posted={r["purpose"]:float(r["usd_estimate"]) for r in actual if r["status"]=="posted"}
        assert {r["purpose"]:float(r["usd"]) for r in receipts} == posted
    if (RESULTS/"modern/summary.json").exists():
        from modern_results import main as check_modern
        check_modern(complete=True)
    modern_report={}
    compilation=RESULTS/"modern/compile.json"
    if compilation.exists():
        from modern_study import selected as selected_boundary
        artifacts=json.loads(compilation.read_text())
        assert artifacts["pdf_sha256"]==sha(ROOT/"paper/main.pdf")
        for name,digest in artifacts["source_sha256"].items():
            assert sha(ROOT/"paper"/name)==digest
        data=json.loads((RESULTS/"modern/summary.json").read_text())
        boundary=selected_boundary()
        assert boundary and set(data["causal"])=={m.split("/")[-1] for m in boundary}
        audit=json.loads((RESULTS/"modern/audit.json").read_text())
        browser=json.loads((RESULTS/"modern/browser.json").read_text())
        assert browser["items"]==len(audit)==20 and all(len(r["choices"])==browser["models_per_item"] for r in audit)
        records=[p for kind in ("behavior","causal") for p in (RESULTS/"modern"/kind).glob("*.json")]
        modern_report=dict(models=len(data["models"]),passed=sum(s["passed"] for s in data["models"].values()),
                           boundary=boundary,causal=data["causal"],browser=browser,
                           model_result_bytes=sum(p.stat().st_size for p in records),
                           largest_model_result_bytes=max(p.stat().st_size for p in records))
    from event_results import summarize as check_event
    event=check_event()
    assert event==json.loads((RESULTS/"event/summary.json").read_text())
    report = dict(event=event,pilot=fresh["summary"], pilot_correct=sum(margin(r) > 0 for r in trials),
                  pair_correct=sum(margin(a)>0 and margin(b)>0 for a,b in paired),
                  same_preferred_object=sum((a["logits"][0]-a["logits"][1])*
                                            (b["logits"][0]-b["logits"][1])>0 for a,b in paired),
                  baselines=baselines, pilot_family=family["summary"], pythia=public, training=training,
                  interventions=interventions, scale=scale, modern=modern_report, modal_rows=costs,
                  modal_actual_usd=sum(float(r["usd_estimate"]) for r in actual))
    (RESULTS / "check.json").write_text(json.dumps(report, indent=2) + "\n")
    print("PASS", report["pilot_correct"], "/", len(trials), "individual;",
          report["pair_correct"], "/", len(paired), "pairs; Modal USD", report["modal_actual_usd"])


if __name__ == "__main__":
    main()
