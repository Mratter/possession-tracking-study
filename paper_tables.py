"""Write LaTeX tables from the measured final choices and family controls."""
import json
from pathlib import Path

base=Path("results")
data=json.loads((base/"behavior-v2.json").read_text())
parts=[]
def table(caption,labels,rows):
    columns="l"+"r"*(len(labels)-1)
    parts.extend([r"\begin{table}[htbp]\centering\small",r"\caption{"+caption+"}",
                  r"\begin{tabular}{"+columns+"}",r"\hline"])
    for row in (labels,*rows):
        parts.append(" & ".join(map(str,row))+r" \\")
    parts.extend([r"\hline\end{tabular}",r"\end{table}"])
def label(key):
    if key=="pilot.json":
        return "TinyLM 407 (pilot)"
    if key.startswith("tiny-"):
        return "TinyLM "+key.split("/")[0][5:]
    if key.startswith("scale/"):
        return key.split("pythia-")[1].split("-step")[0].upper().replace("-SEED"," / ")
    return "14M / "+key.split("-")[1]
finals=[]
for key,s in data["finals"].items():
    finals.append([label(key),s["correct"],f"{s['keep']*100:.1f}",f"{s['trade']*100:.1f}",
                  s["both"],s["same"],*(f"{s[m]*100:.1f}" for m in ("last","original","lexical"))])
table("Behavior and rule agreement. Correct counts use 384 stories. Both-correct and same-choice counts use 192 pairs. Keep and trade accuracies and the three rule agreements are percentages. Pythia rows give nominal size and seed when numbered. Larger releases use seed 1234.",
      ["Model","Correct","Keep","Trade","Both","Same","Last","Orig.","Lex."],finals)
family=[]
files=[base/"pilot-family.json",*sorted(base.glob("tiny-*/step-12288-family.json")),*sorted(base.glob("pythia-*-test-family.json"))]
for p in files:
    f=json.loads(p.read_text())["summary"]
    held=f["family"]["child_has_toy"]
    give=f["give"]["giver_on_transfer"]
    family.append([label(p.relative_to(base).as_posix().replace("-family","")),held["True"]["correct"],
                   held["False"]["correct"],give["parent"]["correct"],give["child"]["correct"]])
table("Role controls. Object-choice columns count correct responses out of 192 for each final state. Transfer columns give correct recipient-role responses out of 16 per giver.",
      ["Model","Child holds toy","Parent holds toy","Parent gives","Child gives"],family)
Path("paper/tables.tex").write_text("\n".join(parts)+"\n")
