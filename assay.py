"""Score each fixed continuation and preserve the logits before summarizing."""
import argparse
import hashlib
import json
from itertools import groupby
from pathlib import Path
from statistics import mean

import torch
from tokenizers import Tokenizer

from family import family_rows
from prompts import copy_controls, examples
from tinylm.model import Transformer

PILOT = Path("E:/TinyLM/runs/story/step-0012288.pt")
PILOT_SHA = "2cd62c0cd9ccd1d1c2222d3660b82e50249479caf9491ae1f58a1524deeef419"
ASSETS = Path(__file__).parent / "assets"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encoded(split, tokenizer, context, family=False):
    rows = [dict(r, kind="story") for r in examples(split)]
    rows.extend(dict(r, kind="copy") for r in copy_controls(split))
    if family:
        rows = list(family_rows(split))
    for row in rows:
        p = row["prompt"]
        ids = tokenizer.encode(p).ids
        choices = [tokenizer.encode(" " + w).ids for w in row["objects"]]
        assert len(ids) <= context and all(len(c) == 1 for c in choices)
        assert all(tokenizer.encode(p + " " + w).ids == ids + c
                   for w, c in zip(row["objects"], choices))
        row.update(ids=ids, choices=[c[0] for c in choices])
    return rows


@torch.inference_mode()
def score(net, rows, device):
    ordered = sorted(rows, key=lambda r: len(r["ids"]))
    for _, group in groupby(ordered, key=lambda r: len(r["ids"])):
        same_length = list(group)
        for start in range(0, len(same_length), 24):
            batch = same_length[start:start + 24]
            ids = torch.tensor([r["ids"] for r in batch], device=device)
            choices = torch.tensor([r["choices"] for r in batch], device=device)
            logits = net(ids)[0][:, -1].float()
            selected = logits.gather(1, choices)
            mass = logits.softmax(1).gather(1, choices).sum(1)
            for row, two, prob in zip(batch, selected.tolist(), mass.tolist()):
                row.update(logits=two, mass=prob)


def margin(row):
    a, b = row["logits"]
    return (a - b) * (1 - 2 * row["target"])


def summary(rows):
    stories = [r for r in rows if r["kind"] == "story"]
    copy = [r for r in rows if r["kind"] == "copy"]
    def metrics(group):
        return dict(n=len(group), accuracy=mean(margin(r) > 0 for r in group),
                    margin=mean(map(margin, group)), mass=mean(r["mass"] for r in group))
    by = {k: {str(v): metrics([r for r in stories if r[k] == v])
              for v in sorted({r[k] for r in stories})} for k in ("trade", "delay", "template")}
    pairs = [list(g) for _, g in groupby(sorted(stories, key=lambda r:r["pair"]), key=lambda r:r["pair"])]
    assert all(len(p) == 2 and {r["trade"] for r in p} == {0, 1} and
               p[0]["target"] != p[1]["target"] for p in pairs)
    pair_accuracy = mean(all(margin(r) > 0 for r in p) for p in pairs)
    passed = (pair_accuracy >= 0.40 and all(v["accuracy"] >= 0.60 for v in by["trade"].values())
              and all(v["margin"] > 0 for v in by["template"].values()))
    return dict(**metrics(stories), pairs=len(pairs), both_correct=pair_accuracy, passed=passed,
                copy=metrics(copy), by=by)


def family_summary(rows):
    def accuracy(items):
        return dict(n=len(items), correct=sum(margin(r)>0 for r in items),
                    accuracy=mean(margin(r)>0 for r in items), margin=mean(map(margin,items)))
    result = {}
    for kind in ("family","give"):
        subset = [r for r in rows if r["kind"] == kind]
        result[kind] = dict(overall=accuracy(subset))
        for key in ("child_has_toy","parent","trade"):
            result[kind][key] = {str(v):accuracy([r for r in subset if r[key]==v])
                                 for v in sorted({r[key] for r in subset})}
        if kind == "give":
            result[kind]["giver_on_transfer"] = {
                name:accuracy([r for r in subset if r["trade"] and r["parent_initial"] == parent])
                for name, parent in (("parent",True),("child",False))}
    return result


def evaluate(path, split, out, device, family=False):
    torch.set_num_threads(2)
    checksum = sha(path)
    if split == "pilot":
        assert checksum == PILOT_SHA
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    identity = ck["identity"]
    assert sha(ASSETS / "tokenizer.json") == identity["tokenizer_sha"]
    assert sha(ASSETS / "manifest.json") == identity["data_sha"]
    net = Transformer(identity["config"])
    net.load_state_dict(ck["model"])
    net.eval().to(device)
    rows = encoded(split, Tokenizer.from_file(str(ASSETS / "tokenizer.json")), net.config["context"], family)
    score(net, rows, device)
    record = dict(split=split, seed=net.config["seed"], step=ck["step"], sha256=checksum,
                  tokenizer_sha=identity["tokenizer_sha"], data_sha=identity["data_sha"],
                  parameters=sum(p.numel() for p in net.parameters()), torch=str(torch.__version__),
                  device=device, summary=family_summary(rows) if family else summary(rows), rows=rows)
    out.parent.mkdir(exist_ok=True, parents=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
    tmp.replace(out)
    print(json.dumps(record["summary"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=PILOT)
    parser.add_argument("--split", choices=["pilot", "discovery", "test"], default="pilot")
    parser.add_argument("--out", type=Path, default=Path("results/pilot.json"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--family", action="store_true")
    args = parser.parse_args()
    if args.family and args.out == Path("results/pilot.json"):
        args.out = Path("results/pilot-family.json")
    evaluate(args.checkpoint, args.split, args.out, args.device, args.family)
