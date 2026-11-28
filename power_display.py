"""Paper table and explorer section for the powered search, from results/power/summary.json."""
from html import escape
import json
from event_results import ROOT

S = json.loads((ROOT/"results/power/summary.json").read_text())
WORD = {"0":"traded","2":"swap"}
LABEL = {"verb_edge":"Verb-edge circuit, registered route","strict_verb":"Verb-edge senders, strict route",
         "strict_all":"Same, all-context senders","extended":"Extended circuit (+8 heads), strict route"}


def ci(r, tex=False):
    pct = r"\%" if tex else "%"
    return f"{100*r['value']:.1f}{pct} [{100*r['ci'][0]:.1f}, {100*r['ci'][1]:.1f}]"


def rows(tex):
    out = []
    for t,c in S["circuits"].items():
        for k in LABEL:
            r = c[k]
            cells = [LABEL[k],WORD[t],ci(r["recovery"],tex),ci(r["remaining"],tex),
                     f"{r['effect']:.2f} / {r['effect95']:.2f}",f"{r['removed']:.2f} / {r['removed95']:.2f}"]
            out.append(cells)
    return out


def long_rows(tex):
    out = []
    for cell,r in S["long"].items():
        t,d = cell.split("-")
        out.append([f"Template {t}" + (" + delay" if d=="1" else ""),str(r["pairs"]),ci(r["recovery"],tex),ci(r["remaining"],tex),
                    f"{r['effect']:.2f} / {r['effect95']:.2f}",f"{r['removed']:.2f} / {r['removed95']:.2f}"])
    return out


def paper():
    n = S["circuits"]
    lines = [r"\begin{table}[htbp]\centering\footnotesize\begin{tabular}{llllll}\hline",
             r"Circuit and route & Verb & Recovery [95\% CI] & Remaining [95\% CI] & Effect / $R_{95}$ & Removed / $R_{95}$ \\ \hline"]
    lines += [" & ".join(r)+r" \\" for r in rows(True)]
    lines += [r"\hline\end{tabular}",
              r"\caption{Circuits on the larger fresh set (128 keep/trade pairs per template, 16 name and noun groups). Intervals are 95\% bootstrap intervals over pairs. Effects and removed contrast are in logits; $R_{95}$ is the 95th percentile of 39 matched random circuits.}\label{tab:power}\end{table}",
              r"\begin{table}[htbp]\centering\footnotesize\begin{tabular}{llllll}\hline",
              r"Story & Pairs & Recovery [95\% CI] & Remaining [95\% CI] & Effect / $R_{95}$ & Removed / $R_{95}$ \\ \hline"]
    lines += [" & ".join(r)+r" \\" for r in long_rows(True)]
    lines += [r"\hline\end{tabular}",
              rf"\caption{{Final-position activation patch of the {len(S['union'])} union units from the full opposite-event story, on four fresh groups. Template 1 is the long \emph{{park}} story; the delay adds two sentences. This patch carries everything computed before the final position, so it is weaker evidence than a route.}}\label{{tab:long}}\end{{table}}"]
    (ROOT/"paper/power.tex").write_text("\n".join(lines)+"\n")


def html_section():
    def table(head, body):
        return ("<div class=scroll><table><thead><tr>"+"".join(f"<th>{escape(h)}</th>" for h in head)+"</tr></thead><tbody>"+
                "".join("<tr>"+"".join(f"<td>{escape(c)}</td>" for c in r)+"</tr>" for r in body)+"</tbody></table></div>")
    joint = []
    for t,j in S["joint"].items():
        runs, prev = [], None
        for l,name in enumerate(j["smallest"]):
            if runs and runs[-1][2]==name:
                runs[-1][1] = l
            else:
                runs.append([l,l,name])
        joint.append([WORD[t],"; ".join(f"blocks {a}–{b}: {n or 'none'}" for a,b,n in runs)])
    m = S["maps"]
    return ("<section><h2>Does the circuit hold on a larger fresh set?</h2>"
            f"<p>The four verb-reading heads and their receivers were retested on 128 fresh keep/trade pairs per template. Maps and joint-position patches used the {len(S['map_groups'])} fresh groups that completed ({', '.join(str(v['pairs']) for v in m.values())} pairs). Brackets give 95% bootstrap intervals over pairs.</p>"
            + table(["Circuit and route","Verb","Recovery","Remaining","Effect / random 95th","Removed / random 95th"],rows(False))
            + "<h3>Smallest sufficient set of positions, by block</h3>"
            + table(["Verb","Smallest qualifying set"],joint)
            + "<h3>Longer stories (activation patch of the union circuit)</h3>"
            + table(["Story","Pairs","Recovery","Remaining","Effect / random 95th","Removed / random 95th"],long_rows(False))
            + "</section>")


if __name__=="__main__":
    paper()
