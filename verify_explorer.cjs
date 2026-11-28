const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const assert = require('node:assert/strict');
(async()=>{
  const profile=process.argv[2];
  const port=fs.readFileSync(path.join(profile,'DevToolsActivePort'),'utf8').split(/\s+/)[0];
  const pages=await (await fetch('http://127.0.0.1:'+port+'/json/list')).json();
  const socket=new WebSocket(pages.find(p=>p.type==='page').webSocketDebuggerUrl);
  await new Promise(resolve=>socket.onopen=resolve);
  const pending=new Map();
  let id=0;
  socket.onmessage=e=>{const r=JSON.parse(e.data);if(pending.has(r.id)){pending.get(r.id)(r);pending.delete(r.id)}};
  const call=(method,params={})=>new Promise(resolve=>{
    pending.set(++id,resolve);socket.send(JSON.stringify({id,method,params}));
  });
  const evaluate=async expression=>(await call('Runtime.evaluate',{expression,returnByValue:true})).result.result.value;
  await call('Page.navigate',{url:pathToFileURL(path.resolve('explorer.html')).href});
  try {
    for(let i=0;i<100 && !await evaluate("document.querySelector('#choices tr')?.innerText");i++)
      await new Promise(resolve=>setTimeout(resolve,100));
    const audit=JSON.parse(fs.readFileSync('results/modern/audit.json','utf8'));
    assert.equal(await evaluate('itemselect.options.length'),20);
    for(let i=0;i<audit.length;i++) {
      const shown=await evaluate(`(()=>{itemselect.value=${i};itemselect.dispatchEvent(new Event('change'));
        return {story:story.textContent,rows:[...choices.rows].map(r=>[...r.cells].map(c=>c.textContent))}})()`);
      const item=audit[i], gold=item.objects[item.target];
      assert.equal(shown.story,item.prompt+' ____');
      assert.deepEqual(shown.rows,Object.entries(item.choices).map(([model,word])=>[model,word,word===gold?'Yes':'No']));
    }
    const readout=await evaluate("seed.value='1703';step.value=0;step.dispatchEvent(new Event('input'));readout.textContent");
    assert.match(readout,/^Step 0 /);
    const maps=JSON.parse(fs.readFileSync('results/event/summary.json','utf8')).maps;
    let mapCount=0;
    for(const [model,group] of Object.entries(maps)){
      for(const [template,r] of Object.entries(group)){
        const shown=await evaluate(`(()=>{mapChoice.value=${mapCount};mapChoice.dispatchEvent(new Event('change'));
          return [mapChoice.selectedOptions[0].text,Number(blockChoice.value),Number(tokenChoice.value),cellInfo.textContent]})()`);
        const [family,split]=model.split(' ');
        assert.ok(shown[0].includes(family)&&shown[0].includes(split)&&shown[0].includes(template==='0'?'traded':'swap'));
        assert.deepEqual(shown.slice(1,3),r.anchor);
        assert.ok(shown[3].includes(r.mean_effect.toFixed(3)+' logits'));
        const queryValue=await evaluate("donorChoice.value='query_effects';donorChoice.dispatchEvent(new Event('change'));cellInfo.textContent");
        assert.ok(queryValue.includes(r.query_effect.toFixed(3)+' logits')||
                  Math.abs(r.query_effect)<0.0005 && queryValue.includes('0.000 logits'));
        await evaluate("donorChoice.value='effects';donorChoice.dispatchEvent(new Event('change'))");
        const endpoint=await evaluate("blockChoice.selectedIndex=blockChoice.length-1;tokenChoice.selectedIndex=tokenChoice.length-1;tokenChoice.dispatchEvent(new Event('change'));cellInfo.textContent");
        assert.ok(endpoint.includes(r.contrast>=.1?'100.0%':'undefined'));
        mapCount++;
      }
    }
    const result={items:audit.length,models_per_item:Object.keys(audit[0].choices).length,maps:mapCount,readout};
    fs.writeFileSync('results/modern/browser.json',JSON.stringify(result,null,2)+'\n');
    console.log(result);
  } finally {await call('Browser.close');socket.close();}
})().catch(e=>{console.error(e);process.exit(1)});
