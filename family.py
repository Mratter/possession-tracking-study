"""Parent-child controls added after the original neutral-role pilot."""
from itertools import product

from prompts import DELAYS, TEMPLATES

FAMILIES = {"pilot": (("Lily","Lucy"),("Tom","Ben"),("ball","cup")),
            "discovery": (("Anna","Sue"),("Sam","Max"),("doll","key")),
            "test": (("Mia","Amy"),("Jack","Tim"),("toy","pen"))}


def family_rows(split):
    female, male, choices = FAMILIES[split]
    for sex, reverse, parent, order, t, delay, query in product(
            range(2), range(2), range(2), range(2), range(3), range(2), range(2)):
        names = (female, male)[sex][::1 if not reverse else -1]
        pword = ("mother","father")[sex]
        intro = f"At home, {names[parent]} was the {pword} and {names[1-parent]} was the child. "
        objects = choices[::1 if not order else -1]
        setup, keep, swap, end = TEMPLATES[t]
        opening = setup.format(a=names[0], b=names[1], x=objects[0], y=objects[1])
        pair = f"family-{split}-{sex}{reverse}{parent}{order}{t}{delay}{query}"
        for trade, update in enumerate((keep, swap)):
            update = update.replace("Each child", "Each of them")
            toy_final_owner = order ^ trade
            yield dict(kind="family", pair=pair, template=t, delay=delay, trade=trade, query=query,
                       parent=pword, child_has_toy=toy_final_owner != parent,
                       prompt=intro + opening + " " + update + DELAYS[delay] + end.format(q=names[query]),
                       objects=list(objects), target=query ^ trade)

    for sex, reverse, role, initial, delay in product(range(2), repeat=5):
        names = (female, male)[sex][::1 if not reverse else -1]
        pword = ("mother","father")[sex]
        answer_role = ("mom", "dad")[sex]
        roles = ("child", answer_role) if role else (answer_role, "child")
        intro = f"At home, {names[0]} was the {roles[0]} and {names[1]} was the {roles[1]}."
        toy = choices[0]
        stem = f"{intro} At first, {names[initial]} had the {toy}."
        pair = f"give-{split}-{sex}{reverse}{role}{initial}{delay}"
        for trade in (0,1):
            event = (f"{names[initial]} kept it while {names[1-initial]} watched.",
                     f"{names[initial]} gave it to {names[1-initial]}.")[trade]
            holder = initial ^ trade
            yield dict(kind="give", pair=pair, delay=delay, trade=trade, parent=pword,
                       parent_initial=initial == role, child_has_toy=holder != role,
                       prompt=f"{stem} {event}{DELAYS[delay]} Now the {toy} was with the",
                       objects=["child", answer_role], target=int(holder == role))
