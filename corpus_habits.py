"""Count explicit role words and adjacent verbs in the exact packed training stories."""
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from assay import ASSETS, sha
from tinylm.data import save_json

GROUPS = {"mother": "mom mommy mum mummy mama mother".split(),
          "father": "dad daddy papa father".split(),
          "parent": ["parent"], "child": "child kid boy girl son daughter baby".split()}
ROLES = {word:group for group, words in GROUPS.items() for word in words}
ROLE = re.compile(r"\b(" + "|".join(ROLES) + r")\b", re.I)
ACTIONS = {"hold": "had|held|carried|owned|has|holds|carries|owns",
           "give": "gave|gives|handed|hands", "help": "helped|helps"}
TOY = r"(?:toy car|teddy bear|toy|ball|doll|kite)s?"
VERBS = {k: re.compile(r"\s+(?:" + v + r")\b", re.I) for k,v in ACTIONS.items()}
OBJECT = re.compile(r"\s+(?:(?:a|an|the|their|her|his|my|little|small|big|red|blue|new|favorite)\s+)*" + TOY + r"\b", re.I)


def count_story(s, counts, stories, examples, index):
    present = set()
    for m in ROLE.finditer(s):
        role = ROLES[m.group().lower()]
        group = "child" if role == "child" else "parent"
        present.update((role, group))
        counts[group]["mentions"] += 1
        for action, pattern in VERBS.items():
            verb = pattern.match(s, m.end())
            if verb:
                counts[group][action] += 1
                categories = [action]
                obj = OBJECT.match(s, verb.end()) if action == "hold" else None
                if obj:
                    counts[group]["toy_hold"] += 1
                    categories.append("toy_hold")
                for category in categories:
                    sample = examples.setdefault(group + "_" + category, [])
                    if len(sample) < 3:
                        sample.append(dict(story=index, text=s[m.start():m.start()+85]))
    stories.update(present)
    if {"parent", "child"} <= present:
        stories["both"] += 1


def main():
    path = Path("E:/TinyLM/data/story/train.bin")
    manifest = json.loads((ASSETS / "manifest.json").read_text())
    assert sha(path) == manifest["splits"]["train"]["sha256"]
    assert sha(ASSETS / "tokenizer.json") == manifest["tokenizer_sha"]
    stream = np.memmap(path, mode="r", dtype="<u2")
    ends = np.flatnonzero(stream == manifest["eos"])
    assert len(ends) == manifest["prefixes"]["train"]["stories"] and ends[-1] == len(stream)-1
    counts = {"child": Counter(), "parent": Counter()}
    stories, examples = Counter(), {}
    tok = Tokenizer.from_file(str(ASSETS / "tokenizer.json"))
    start = 0
    for idx, end in enumerate(ends):
        s = tok.decode(stream[start:end].tolist())
        count_story(s, counts, stories, examples, idx)
        start = end + 1
    rates = {g:{k:1000*c[k]/c["mentions"] for k in (*ACTIONS, "toy_hold")} for g,c in counts.items()}
    assert all(c["toy_hold"] <= c["hold"] <= c["mentions"] for c in counts.values())
    assert stories["both"] <= min(stories["child"], stories["parent"])
    record = dict(train_sha256=sha(path), stories=len(ends), story_counts=stories,
                  fractions={k:n/len(ends) for k,n in stories.items()}, mentions_and_actions=counts,
                  per_1000_role_mentions=rates, examples=examples, role_words=GROUPS,
                  verb_patterns=ACTIONS, toy_object_pattern=OBJECT.pattern)
    save_json(Path("results/corpus-habits.json"), record)
    print(stories, rates)


if __name__ == "__main__":
    main()
