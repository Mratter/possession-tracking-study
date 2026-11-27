"""Regenerate the control and intervention tables from the verified summary."""
import json
from pathlib import Path

def main():
    records=json.loads(Path("results/modern/summary.json").read_text())
    lines=[r"\begin{table}[htbp]\centering\small",r"\begin{tabular}{lrrrrr}\hline",
           r"Final model & Keep & Trade & Both & Min. template $D$ & Pass \\ \hline"]
    for name,s in records["models"].items():
        keep,trade=[round(s["by"]["trade"][str(i)]["accuracy"]*192) for i in (0,1)]
        both=round(192*s["both_correct"])
        minimum=min(g["margin"] for g in s["by"]["template"].values())
        passed="Yes" if s["passed"] else "No"
        lines.append(f"{name} & {keep} & {trade} & {both} & {minimum:.2f} & {passed} "+r"\\")
    lines.extend([r"\hline\end{tabular}",r"\caption{Higher-logit noun choices on identical raw prefixes. Keep, trade and complete pairs each have denominator 192. $D$ is the correct noun's logit minus its alternative's.}\label{tab:controls}\end{table}"])
    if records["causal"]:
        lines.extend([r"\begin{table}[htbp]\centering\small",r"\begin{tabular}{lrrrrrr}\hline",
                      r"Model & Donor & Patch & Random$_{95}$ & Zero & Random$_{95}$ & Recovery \\ \hline"])
        for name,c in records["causal"].items():
            recovery="--" if c["recovery"] is None else f"{c['recovery']:.1%}".replace("%",r"\%")
            lines.append(name+" & "+" & ".join(f"{c[k]:.2f}" for k in ("contrast","patch","patch95","zero","zero95"))+
                         " & "+recovery+r" \\")
        lines.extend([r"\hline\end{tabular}",r"\caption{Joint interventions on three discovery-selected components at the final token. Effects and random 95th percentiles are in logits on held-out stories.}\label{tab:causal}\end{table}"])
    Path("paper/modern.tex").write_text("\n".join(lines)+"\n")

if __name__=="__main__":
    main()
