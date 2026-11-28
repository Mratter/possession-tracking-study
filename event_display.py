"""Build offline maps and the paper figure from item-level interventions."""
from html import escape
import json
import numpy as np
from event_results import FOLDER, ROOT, PRIMARY, SMALL, OTHER, array, baseline, read


def palette(x):
    endpoint = (163,68,33) if x<0 else (12,102,106)
    v = min(abs(x),1)
    return tuple(round(a+v*(b-a)) for a,b in zip((249,247,239),endpoint))


def pct(x):
    return "undefined" if x is None else f"{100*x:.1f}%"


def map_views():
    views = []
    for model,split in ((PRIMARY,"discovery"),(PRIMARY,"fresh"),(SMALL,"fresh"),(OTHER,"fresh")):
        event=read(model,"map",split)["templates"]
        controls=event if model==OTHER else read(model,"edge",split)["templates"]
        for template,row in event.items():
            clean,B = baseline(row)
            effects = (clean-array(row["raw"])).mean(2)
            views.append(dict(model=model,split=split,word="traded" if template=="0" else "swap",template=template,
                tokens=[w.replace("Ġ","").replace("▁","") for w in row["tokens"][0]],verb=row["verb"],query=row["name"],
                layers=row["layers"],anchor=row["anchor"],B=B,effects=effects.tolist(),
                query_effects=(clean-array(controls[template]["query_raw"])).mean(2).tolist(),
                noun_final=(clean-array(controls[template]["noun_final_raw"])).mean(1).tolist(),
                prompt=row["rows"][0]["prompt"]))
    return views


def power_note():
    path = ROOT/"results/power/summary.json"
    if not path.exists():
        return ""
    c = json.loads(path.read_text())["circuits"]
    return ", and "+" and ".join(f"{100*c[t]['verb_edge']['recovery']['value']:.1f}%" for t in ("0","2"))+" on 128 fresh pairs per template (next section)"


def html_section():
    summary=json.loads((FOLDER/"summary.json").read_text())
    table=[]
    identity=[]
    for label,key in (("Interior site","paths"),("Verb to final head","edges")):
        for m,templates in summary[key].items():
            raw=read(m,"paths" if key=="paths" else "edge","fresh")["templates"]
            for t,r in templates.items():
                def describe(units):
                    return ", ".join(f"B{l} "+("MLP" if h==raw[t]["heads"] else f"H{h}")+f" at token {p}" for l,p,h in units)
                identity.append(f"<tr><th>{escape(m)}</th><td>{label} · {'traded' if t=='0' else 'swap'}</td>"
                                f"<td>{describe(r['senders'])}</td><td>{describe(r['receivers'])}</td></tr>")
                table.append(f"<tr><th>{escape(m)}</th><td>{label}</td><td>{'traded' if t=='0' else 'swap'}</td>"
                    f"<td>{pct(r['recovery'])}</td><td>{pct(r['remaining'])}</td>"
                    f"<td>{r['path_effect']:.2f} / {r['path95']:.2f}</td><td>{r['removed']:.2f} / {r['removed95']:.2f}</td></tr>")
    fresh=summary["maps"][PRIMARY+" fresh"]
    def span(blocks):
        return f"{blocks[0]}–{blocks[-1]}"
    lead=("<p><b>What the maps show.</b> In Qwen2.5-1.5B on fresh words, the event is sufficient at the verb in blocks "+
          " and ".join(f"{span(r['verb_blocks'])} ({'traded' if t=='0' else 'swap'})" for t,r in fresh.items())+
          ", and at the final token from block "+" and ".join(str(r['final_blocks'][0]) for r in fresh.values())+
          f". No token in between carries half the effect in any map. A donor with the initial nouns reversed first suffices at the final token from block "+
          " and ".join(str(r['readout']['by_donor']['noun'][0]) for r in fresh.values())+
          ". Neither frozen route met its criterion on fresh words: the best, four verb-reading heads in blocks 15 and 16, recovered "+
          " and ".join(pct(r['recovery']) for r in summary['edges'][PRIMARY].values())+
          " of the event contrast against a required 50% on 8 pairs per template"+power_note()+". The mechanism is localised in depth and position but not resolved into components.</p>")
    maps=map_views()
    options="".join(f'<option value="{i}">{v["model"]} · {v["split"]} words · {v["word"]}</option>' for i,v in enumerate(maps))
    html="""<section><h2>Where does the trade change the answer?</h2>
<p>Each cell replaces one token’s residual stream after one block. Choose a donor that changes the event or the queried child. Teal moves the margin toward the donor’s expected answer and rust moves it away. White is zero. Color saturates at a shift of one whole-story contrast. Below the 0.10-logit floor the color scale uses one logit.</p>
<label>Model and story <select id=mapChoice>OPTIONS</select></label>
<label>Donor <select id=donorChoice><option value=effects>Opposite event</option><option value=query_effects>Opposite queried child</option></select></label>
<p id=mapStory></p><div class=scroll><canvas id=heat width=810 height=300 aria-label="Event patch map by block and token" style="width:810px;height:300px"></canvas></div>
<label>Block <select id=blockChoice></select></label><label>Token <select id=tokenChoice></select></label>
<output id=cellInfo aria-live=polite></output>
<p>The outlined cell is the site frozen on discovery words, or its relative-depth counterpart. Use the menus to read any cell. The vertical lines mark the event verb and queried name.</p>
<h3>Do the selected paths explain the effect on fresh words?</h3>
<p>Recovery measures how much of the event contrast passes through the selected route. Remaining measures how much survives after clamping those component outputs to the same values in both stories. The last two columns give the selected effect and matched random 95th percentile in logits.</p>
<div class=scroll><table><thead><tr><th>Model</th><th>Route</th><th>Trade word</th><th>Recovery</th><th>Remaining</th><th>Path / random</th><th>Removed / random</th></tr></thead><tbody>ROWS</tbody></table></div>
<details><summary>Selected heads and MLPs by block and token</summary><div class=scroll><table><thead><tr><th>Model</th><th>Route and trade word</th><th>Senders</th><th>Receivers</th></tr></thead><tbody>IDENTITIES</tbody></table></div></details></section>
<script>(()=>{const maps=MAPJSON;
function options(el,labels){el.replaceChildren(...labels.map((label,i)=>new Option(label,i)))}
function draw(){const m=maps[+mapChoice.value],ctx=heat.getContext('2d');const left=40,top=12,w=750/m.tokens.length,h=248/m.layers;
ctx.clearRect(0,0,810,300);
const effects=m[donorChoice.value];effects.forEach((row,l)=>row.forEach((effect,p)=>{const frac=effect/(m.B>=.1?m.B:1),end=frac<0?[163,68,33]:[12,102,106],v=Math.min(1,Math.abs(frac));
ctx.fillStyle='rgb('+[249,247,239].map((c,i)=>Math.round(c+v*(end[i]-c))).join(',')+')';
ctx.fillRect(left+p*w,top+(m.layers-1-l)*h,w+.25,h+.25)}));
ctx.font='12px system-ui';ctx.fillStyle='#173741';ctx.fillText('Block',0,10);
for(let l=0;l<m.layers;l++){if(l%5===0||l===m.layers-1)ctx.fillText(l,8,top+(m.layers-l-.25)*h)}
for(let p=0;p<m.tokens.length;p+=4)ctx.fillText(p,left+p*w,280);ctx.fillText('Token position',357,298);
ctx.strokeStyle='#5c676d';ctx.setLineDash([3,4]);for(const p of [m.verb,m.query]){ctx.beginPath();ctx.moveTo(left+(p+.5)*w,top);ctx.lineTo(left+(p+.5)*w,260);ctx.stroke()}ctx.setLineDash([]);
const [a,b]=m.anchor;ctx.lineWidth=2;ctx.strokeStyle='#172226';ctx.strokeRect(left+b*w+1,top+(m.layers-1-a)*h+1,w-2,h-2);ctx.lineWidth=1;
const l=+blockChoice.value,p=+tokenChoice.value,d=effects[l][p];cellInfo.textContent='Block '+l+' · token '+p+' (“'+m.tokens[p]+'”) · margin shift '+d.toFixed(3)+' logits · whole-story contrast '+m.B.toFixed(3)+' logits · recovery '+(m.B>=.1?(100*d/m.B).toFixed(1)+'%':'undefined below contrast floor')+'.'+(p===m.tokens.length-1?' Reversing the initial nouns here shifts the margin by '+m.noun_final[l].toFixed(3)+' logits.':'');}
function selectMap(){const m=maps[+mapChoice.value];mapStory.textContent=m.prompt+' ____';options(blockChoice,m.effects.map((_,l)=>l));options(tokenChoice,m.tokens.map((w,p)=>p+' · '+w));blockChoice.value=m.anchor[0];tokenChoice.value=m.anchor[1];draw()}
mapChoice.onchange=selectMap;donorChoice.onchange=blockChoice.onchange=tokenChoice.onchange=draw;selectMap();
})()</script>"""
    html=html.replace("<h2>Where does the trade change the answer?</h2>","<h2>Where does the trade change the answer?</h2>"+lead,1)
    return html.replace("OPTIONS",options).replace("ROWS","".join(table)).replace("IDENTITIES","".join(identity)).replace("MAPJSON",json.dumps(maps,separators=(",",":")))


def panel(v):
    B=v["B"]
    rows=np.array(v["effects"])/B
    L,T=rows.shape
    sx,sy=168/T,93/L
    lines=[r"\setlength{\unitlength}{1pt}\begin{picture}(192,120)",
           rf"\put(12,107){{\small\strut \textit{{{v['word']}}}}}"]
    for l,row in enumerate(rows):
        for p,x in enumerate(row):
            c=tuple(z/255 for z in palette(round(x*32)/32))
            lines.append(rf"\put({14+p*sx:.2f},{12+l*sy:.2f}){{\color[rgb]{{{c[0]:.3f},{c[1]:.3f},{c[2]:.3f}}}\rule{{{sx+.04:.2f}pt}}{{{sy+.04:.2f}pt}}}}")
    for l in (0,L//2,L-1):
        lines.append(rf"\put(11,{12+(l+.5)*sy:.2f}){{\makebox(0,0)[r]{{\tiny {l}}}}}")
    for p in sorted({0,v["verb"],T-1}):
        lines.append(rf"\put({14+(p+.5)*sx:.2f},6){{\makebox(0,0){{\tiny {p}}}}}")
    l,p=v["anchor"]
    lines.append(rf"\put({14+p*sx:.2f},{12+l*sy:.2f}){{\framebox({sx:.2f},{sy:.2f}){{}}}}")
    lines.append(r"\end{picture}")
    return "\n".join(lines)


def paper():
    s=json.loads((FOLDER/"summary.json").read_text())
    views=[v for v in map_views() if v["model"]==PRIMARY and v["split"]=="fresh"]
    fig=[r"\begin{figure}[htbp]\centering",*(panel(v) for v in views),
         r"\caption{Qwen2.5-1.5B on fresh words. Columns run from the first token (left) to the final article (right). The middle tick labels the event verb. Rows run from the first block (bottom) to the last (top). Color shows the fraction of the keep/trade margin contrast recovered by patching one cell. Cream is zero, dark teal is 100\% or more, and rust is a shift in the opposite direction. The outline marks the strongest interior site on discovery words. The explorer gives numeric values for all cells and all three models.}\label{fig:event}\end{figure}"]
    table=[r"\begin{table}[htbp]\centering\small\begin{tabular}{llrrrrr}\hline",
           r"Qwen size & Route & Verb & Recovery & Remaining & Path / $R_{95}$ & Removed / $R_{95}$ \\ \hline"]
    for model in (PRIMARY,SMALL):
        for label,key in (("Interior","paths"),("Direct","edges")):
            for t,r in s[key][model].items():
                table.append(f"{model.split('-')[-1]} & {label} & {'traded' if t=='0' else 'swap'} & "
                             f"{pct(r['recovery'])} & {pct(r['remaining'])} & {r['path_effect']:.2f} / {r['path95']:.2f} & "
                             f"{r['removed']:.2f} / {r['removed95']:.2f} ".replace("%",r"\%")+r"\\")
    table=[line.replace("undefined","--").replace("%",r"\%").replace(r"\\%",r"\%") for line in table]
    table.extend([r"\hline\end{tabular}",
        r"\caption{Frozen paths on fresh words. Recovery is the fraction of the whole-event contrast routed through the selected components. Remaining is the signed fraction after a common clamp on those components in both stories. The last two columns give margin shifts in logits and their matched random thresholds ($R_{95}$). A dash marks a contrast below the denominator floor.}\label{tab:eventpaths}\end{table}"])
    (ROOT/"paper/event.tex").write_text("\n".join(fig+table)+"\n")


if __name__=="__main__":
    paper()
