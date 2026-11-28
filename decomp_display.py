"""Paper table and explorer section for the final-position decomposition, from results/decomp/summary.json."""
from html import escape
import json
from event_results import ROOT

S = json.loads((ROOT/"results/decomp/summary.json").read_text())
WORD = {"0":"traded","2":"swap"}


def p(x, tex):
    return f"{100*x:.1f}" + (r"\%" if tex else "%")


def rows(tex):
    out = []
    for t,r in S["templates"].items():
        for c in r["curve"]:
            out.append([WORD[t],str(c["k"]),
                        f"{p(c['recovery'],tex)} [{100*c['recovery_ci'][0]:.1f}, {100*c['recovery_ci'][1]:.1f}]",
                        f"{p(c['random_median'],tex)} / {p(c['random95'],tex)}",
                        f"{p(c['remaining'],tex)} [{100*c['remaining_ci'][0]:.1f}, {100*c['remaining_ci'][1]:.1f}]",
                        f"{p(c['random_remaining_median'],tex)} / {p(c['random_remaining_best5'],tex)}"])
    return out


def paper():
    lines = [r"\begin{table}[htbp]\centering\footnotesize\begin{tabular}{llllll}\hline",
             r"Verb & $k$ & Top-$k$ sufficiency [95\% CI] & Random median / 95th & Top-$k$ remaining [95\% CI] & Random median / best 5\% \\ \hline"]
    lines += [" & ".join(r)+r" \\" for r in rows(True)]
    lines += [r"\hline\end{tabular}",
              rf"\caption{{How many final-position components carry the trade. Units are the 221 attention heads and MLPs at the final token in blocks 11--27, ranked on discovery pairs. Sufficiency: in keep stories, the top-$k$ outputs are taken from the trade story and the rest of the model is recomputed. Remaining: in trade stories, the top-$k$ outputs are taken from the keep story. Fresh words, {S['pairs']} pairs per template; intervals are bootstrap over pairs. Random columns summarize 39 random $k$-sets from the same pool.}}\label{{tab:decomp}}\end{{table}}"]
    (ROOT/"paper/decomp.tex").write_text("\n".join(lines)+"\n")


def html_section():
    head = ["Verb","k","Top-k sufficiency [95% CI]","Random median / 95th","Top-k remaining [95% CI]","Random median / best 5%"]
    body = "".join("<tr>"+"".join(f"<td>{escape(c)}</td>" for c in r)+"</tr>" for r in rows(False))
    notes = []
    for t,r in S["templates"].items():
        notes.append(f"{WORD[t]}: 50% sufficiency at k = {r['k50']} (random median {r['k50_random_median']}), "
                     f"at most 20% remaining at k = {r['k20']} (random median {r['k20_random_median']})")
    return ("<section><h2>How many components carry the trade?</h2>"
            "<p>The 221 attention heads and MLPs at the final token in blocks 11–27 were ranked on discovery pairs by their single patch effect, "
            "then patched in groups of k on fresh pairs, with the rest of the model recomputed. " + escape("; ".join(notes)) + ".</p>"
            "<div class=scroll><table><thead><tr>"+"".join(f"<th>{escape(h)}</th>" for h in head)+"</tr></thead><tbody>"+body+
            "</tbody></table></div></section>")


if __name__=="__main__":
    paper()
