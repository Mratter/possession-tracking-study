"""Build the offline explorer from the verified scores."""
import json
from pathlib import Path
from html import escape

root = Path(__file__).resolve().parent
r = root/"results"
d = json.loads((r/"behavior-v2.json").read_text())
for seed, trajectory in d["tiny"].items():
    for point in trajectory["points"]:
        p = r/f"causal/tiny-{seed}"/f"step-{point['step']}.json"
        if p.exists():
            s=json.loads(p.read_text())
            point.update(contrast=s["contrast"],recovery=s["recovery"])
        f=json.loads((r/f"tiny-{seed}"/f"step-{point['step']}-family.json").read_text())["summary"]["family"]
        point["child"]=f["child_has_toy"]["True"]["accuracy"]
        point["parent"]=f["child_has_toy"]["False"]["accuracy"]
def name(key):
    return key.replace("scale/","").replace("/step-12288","").replace("-step143000","").replace(".json","")
rows=[]
for key,s in d["finals"].items():
    rows.append("<tr><th>"+escape(name(key))+"</th><td>"+str(s["correct"])+"</td><td>"+str(s["both"])+"</td>"+
                "".join(f"<td>{s[k]:.1%}</td>" for k in ("last","original","lexical"))+"</tr>")
audit=json.loads((r/"modern/audit.json").read_text())
modern=json.loads((r/"modern/summary.json").read_text())
options="".join(f'<option value="{i}">Pair {i//2+1} · {"Trade" if item["trade"] else "Keep"}</option>'
                for i,item in enumerate(audit))
control_rows=[]
for model,stats in modern["models"].items():
    counts=[round(stats["by"]["trade"][str(i)]["accuracy"]*192) for i in (0,1)]
    counts.append(round(stats["both_correct"]*192))
    cells="".join(f"<td>{count}</td>" for count in counts)
    control_rows.append(f"<tr><th>{escape(model)}</th>{cells}<td>{'Pass' if stats['passed'] else 'Fail'}</td></tr>")
causal_rows=[]
update_notes=[]
for model,c in modern["causal"].items():
    recovery="Undefined" if c["recovery"] is None else f'{c["recovery"]:.1%}'
    e=c["event"]
    z=c["after_zero"]
    update_notes.append(f'<p><strong>{escape(model)}</strong> When only the keep/trade sentence changed in the donor, '
        f'patching the same three components shifted the margin by {e["patch"]:.2f} logits '
        f'(random 95th percentile {e["random95"]:.2f}, whole-donor contrast {e["contrast"]:.2f}). '
        f'After zeroing the components, the original model still solved {z["both"]} of 192 pairs.</p>')
    causal_rows.append(f'<tr><th>{escape(model)}</th><td>{", ".join(c["selected"])}</td><td>{recovery}</td>'
        f'<td>{c["patch"]:.2f} / {c["patch95"]:.2f}</td><td>{c["zero"]:.2f} / {c["zero95"]:.2f}</td>'
        f'<td>{"Pass" if c["supported"] else "Fail"}</td></tr>')
html="""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Possession after a trade</title><style>
:root{font:17px/1.55 system-ui;color:#173741;background:#fbfaf6}body{max-width:900px;margin:4vw auto;padding:0 20px}h1,h2{font-family:Georgia,serif;line-height:1.12}h1{font-size:clamp(2.6rem,6vw,4rem)}h2{margin-top:2rem}label{display:inline-block;margin:.4em 1em .4em 0}input{width:min(280px,60vw);vertical-align:middle}output{display:block;padding:1em;background:#e1eeeb}table{border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{padding:.45em .7em;border-bottom:1px solid #becdca;text-align:right}th:first-child{text-align:left}.scroll{overflow:auto}canvas{width:100%;max-width:800px;height:200px}
</style><main><h1>Possession after a trade</h1><p>Two children start with different objects. Changing one sentence makes them trade. Can the model choose the right noun for the same child in both stories?</p>
<h2>Does the same test work for stronger models?</h2>
<p>Each column counts successes out of 192. A complete pair requires the right answer after both updates. Passing requires at least 60% on each event, 40% on pairs and a positive mean logit margin on each template.</p>
<div class=scroll><table><thead><tr><th>Model</th><th>Keep</th><th>Trade</th><th>Complete pairs</th><th>Criterion</th></tr></thead><tbody>CONTROLROWS</tbody></table></div>
<h2>Read twenty test items</h2><label>Story <select id=itemselect>AUDITOPTIONS</select></label>
<blockquote id=story></blockquote><p id=answer></p><details open><summary>Each final model’s choice</summary>
<div class=scroll><table><thead><tr><th>Model</th><th>Preferred noun</th><th>Correct?</th></tr></thead><tbody id=choices></tbody></table></div></details>
<h2>What changes when three components are replaced?</h2><p>Layers and heads are numbered from zero. Recovery is the fraction of the donor effect reproduced by the joint patch. The patch and zero columns give the selected effect and the matched random 95th percentile, in logits.</p>
<div class=scroll><table><thead><tr><th>Model</th><th>Selected components</th><th>Recovery</th><th>Patch / random</th><th>Zero / random</th><th>Causal criterion</th></tr></thead><tbody>CAUSALROWS</tbody></table></div>UPDATEEFFECTS
<h2>Follow a TinyLM seed</h2><label>Seed <select id=seed><option>1701<option>1702<option>1703</select></label>
<label>Checkpoint <input id=step type=range min=0 max=21 value=21></label><output id=readout aria-live=polite></output>
<p>Individual accuracy (teal) and complete pairs (purple), by training step.</p><canvas id=chart width=1000 height=240 aria-label="Behavior over training"></canvas>
<p>Validation loss (nats per token) at the same checkpoints.</p><canvas id=lossplot width=1000 height=240 aria-label="Validation loss over training"></canvas><p id=detail></p><h2>Which shortcuts match the final choices?</h2><p>Each row covers 384 items and 192 keep/trade pairs. The last three columns show how often a rule predicts the model's choice. The lexical rule learns one preferred word per noun pair on two templates and predicts the third.</p><div class=scroll><table><thead><tr><th>Model</th><th>Correct /384</th><th>Both /192</th><th>Last mention</th><th>Original</th><th>Lexical</th></tr></thead><tbody>TABLE</tbody></table></div></main>
<script>const data=DATA;const pct=x=>(100*x).toFixed(1)+'%';
function render(){const points=data[seed.value].points,p=points[+step.value];
readout.textContent='Step '+p.step.toLocaleString()+' · '+pct(p.accuracy)+' individual · '+pct(p.pair)+' complete pairs · validation loss '+p.loss.toFixed(3)+' nats/token';
detail.textContent='Child holds toy: '+pct(p.child)+'. Parent holds toy: '+pct(p.parent)+'. '+(p.contrast===undefined?'No intervention measured here.':'Donor contrast '+p.contrast.toFixed(4)+' logits. Recovery '+(p.recovery===null?'undefined below the 0.10 contrast floor.':pct(p.recovery)+'.'));
const c=chart.getContext('2d');c.clearRect(0,0,1000,240);const x=q=>65+915*q.step/12288,y=v=>205-182*v;
c.font='17px system-ui';for(const v of [0,.5,1]){c.fillStyle='#173741';c.fillText(pct(v),0,y(v)+4);c.strokeStyle='#c3cdca';c.beginPath();c.moveTo(65,y(v));c.lineTo(980,y(v));c.stroke()}
for(const [key,color] of [['accuracy','#007d75'],['pair','#795292']]){c.beginPath();c.strokeStyle=color;c.lineWidth=3;points.forEach((q,i)=>i?c.lineTo(x(q),y(q[key])):c.moveTo(x(q),y(q[key])));c.stroke();c.fillStyle=color;c.beginPath();c.arc(x(p),y(p[key]),6,0,7);c.fill()} c.fillStyle='#173741';c.fillText('0',65,234);c.fillText('12,288',920,234);
const l=lossplot.getContext('2d');l.clearRect(0,0,1000,240);l.font='17px system-ui';
const ly=v=>205-182*v/8;for(const v of [0,4,8]){l.fillStyle='#173741';l.fillText(v,20,ly(v)+4);l.strokeStyle='#c3cdca';l.beginPath();l.moveTo(65,ly(v));l.lineTo(980,ly(v));l.stroke()}
l.beginPath();l.strokeStyle='#a04b0d';l.lineWidth=3;points.forEach((q,i)=>i?l.lineTo(x(q),ly(q.loss)):l.moveTo(x(q),ly(q.loss)));l.stroke();l.fillStyle='#a04b0d';l.beginPath();l.arc(x(p),ly(p.loss),6,0,7);l.fill();l.fillStyle='#173741';l.fillText('0',65,234);l.fillText('12,288',920,234)}
const items=AUDITJSON;
function showItem(){const r=items[Number(itemselect.value)],gold=r.objects[r.target];
story.textContent=r.prompt+' ____';answer.textContent='Candidates: '+r.objects.join(' or ')+'. Expected answer: '+gold+'.';
choices.replaceChildren(...Object.entries(r.choices).map(([model,word])=>{const tr=document.createElement('tr');
for(const [i,value] of [model,word,word===gold?'Yes':'No'].entries()){const cell=document.createElement(i?'td':'th');cell.textContent=value;tr.append(cell)}return tr}));}
itemselect.onchange=showItem;showItem();seed.onchange=step.oninput=render;render()</script></html>"""
from event_display import html_section
from power_display import html_section as power_section
from decomp_display import html_section as decomp_section
html=html.replace("<h2>What changes when three components",html_section()+power_section()+decomp_section()+"<h2>What changes when three components")
(root/"explorer.html").write_text(html.replace("UPDATEEFFECTS","".join(update_notes)).replace("AUDITOPTIONS",options).replace("AUDITJSON",json.dumps(audit)).replace("CONTROLROWS","".join(control_rows)).replace("CAUSALROWS","".join(causal_rows)).replace("TABLE","".join(rows)).replace("DATA",json.dumps(d["tiny"])),encoding="utf-8")
