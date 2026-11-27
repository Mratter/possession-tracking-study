"""Frozen possession prompts. Slots 0 and 1 are the first and second objects mentioned."""
from itertools import product

LEXICON = {
    "pilot": ([("Lily", "Ben"), ("Lucy", "Tom")], [("ball", "hat"), ("book", "cup")]),
    "discovery": ([("Sam", "Anna"), ("Max", "Sue")], [("bag", "doll"), ("box", "key")]),
    "test": ([("Mia", "Jack"), ("Amy", "Tim")], [("stick", "rock"), ("boat", "pen")]),
}
TEMPLATES = [
    ("One day, {a} had a {x} and {b} had a {y}.",
     "They kept their things.", "They traded their things.",
     " Now {q} was holding the"),
    ("At the park, {a} held a {x}. Beside the tree, {b} held a {y}.",
     "Each child kept what they had.", "Each child gave the other what they had.",
     " When it was time to go, {q} carried the"),
    ("First, {a} picked up a {x}. Then {b} picked up a {y}.",
     "They decided to keep what they had.", "They decided to swap what they had.",
     " On the way home, {q} held the"),
]
DELAYS = ["", " The sun was low. It was getting late."]


def examples(split):
    names, objects = LEXICON[split]
    for ni, oi, nr, ob, t, d, q in product(range(2), range(2), range(2), range(2),
                                          range(3), range(2), range(2)):
        a, b = names[ni][::1 if nr == 0 else -1]
        x, y = objects[oi][::1 if ob == 0 else -1]
        first, keep, trade, last = TEMPLATES[t]
        stem = first.format(a=a, b=b, x=x, y=y)
        suffix = DELAYS[d] + last.format(q=(a, b)[q])
        pair = f"{split}-{ni}{oi}{nr}{ob}{t}{d}{q}"
        for event, update in enumerate((keep, trade)):
            yield dict(pair=pair, template=t, delay=d, query=q, trade=event,
                       prompt=stem + " " + update + suffix, objects=[x, y], target=q ^ event)


def copy_controls(split):
    for pair in LEXICON[split][1]:
        for target in (0, 1):
            word = pair[target]
            yield dict(prompt=f'There was a {word}. "Look!" said the child. "It is a',
                       objects=list(pair), target=target)
