(()=>{
  const root=document.querySelector('[data-bi-key]');
  if(!root)return;
  const key=root.dataset.biKey, host=root.querySelector('.opening'), original=host.querySelector('.showcase');
  const panel=document.createElement('div');
  panel.className='bi-view';
  const controls=document.createElement('div');
  controls.className='bi-switch';
  const button=(txt,fn)=>{const b=document.createElement('button');b.type='button';b.textContent=txt;b.onclick=fn;return b};
  const chart=button('Data view',()=>display(true)), snap=button('Original preview',()=>display(false));
  const note=document.createElement('div');note.className='bi-caption';note.setAttribute('role','status');
  controls.append(chart,snap);
  let active=true,index=0,record,cache='',error='',timer;
  const number=n=>n.toLocaleString('en-US',{maximumFractionDigits:2});
  function display(on){
    active=on;
    panel.hidden=!on;original.hidden=on;
    chart.setAttribute('aria-pressed',on);snap.setAttribute('aria-pressed',!on);
    note.textContent=error||(on?record.context:'Static preview · original report filters');
  }
  const elem=(tag,text)=>{const e=document.createElement(tag);e.textContent=text;return e};
  function render(){
    const s=record.series[index],pts=s.points,max=Math.max(1,...pts.map(p=>p.value));
    const title=elem('div','');title.className='bi-heading';
    title.append(elem('span',s.metric));
    if(record.series.length>1){
      const menu=elem('select','');menu.setAttribute('aria-label','Metric');
      record.series.forEach((s,i)=>menu.add(new Option(s.metric,i)));
      menu.value=index;menu.onchange=()=>{index=Number(menu.value);render()};title.replaceChildren(menu);
    }
    const bars=elem('div','');bars.className='bi-bars';
    for(const pt of pts.slice(-4)){
      const row=elem('div',''),track=elem('div',''),fill=elem('i','');
      track.className='bi-track';fill.style.width=(100*pt.value/max)+'%';track.append(fill);
      const n=number(pt.value)+(s.unit&&!['K','M','%','K USD'].includes(s.unit)?' ':'')+s.unit;
      row.append(elem('span',pt.category),elem('b',n),track);bars.append(row);
    }
    const foot=elem('div',pts.length>4?'Latest four observations · '+record.context:record.context);
    foot.className='bi-foot';panel.replaceChildren(title,bars,foot);
    if(key==='enrollment'){
      const vals=pts.map(p=>p.value),total=vals.reduce((a,b)=>a+b,0);
      const buttons=[...root.querySelectorAll('[data-chart="education"] .plothead button')];
      function update(j){
        buttons.forEach((b,k)=>b.setAttribute('aria-pressed',String(k===j)));
        root.querySelectorAll('[data-chart="education"] .plot > div').forEach((row,k)=>{
          const pct=100*vals[k]/total;
          row.querySelector('i').style.setProperty('--size',pct+'%');
          row.querySelector('b').textContent=j?number(vals[k]):pct.toFixed(1)+'%';
        });
      }
      const selected=buttons.findIndex(b=>b.getAttribute('aria-pressed')==='true');
      buttons.forEach((b,j)=>b.onclick=()=>update(j));update(Math.max(0,selected));
      const first=root.querySelector('.fact b');if(first)first.textContent=number(total);
      const label=root.querySelector('[data-chart="education"] .source');if(label)label.textContent='Saudi higher education · 2013–2020 · '+number(total)+' records';
    }
  }
  function apply(data){
    const x=data[key];
    if(!x||!Array.isArray(x.series)||!x.series.length||!x.series.every(s=>typeof s.metric==='string'&&typeof s.unit==='string'&&Array.isArray(s.points)&&s.points.length&&s.points.every(p=>typeof p.category==='string'&&Number.isFinite(p.value)&&p.value>=0&&(s.unit!=='%'||p.value<=100))))throw Error('Invalid data');
    if(key==='enrollment'&&(x.series[0].points.map(p=>p.category).join()!=='Universities,Colleges,Institutes'||!x.series[0].points.some(p=>p.value>0)))throw Error('Invalid categories');
    error='';
    if(JSON.stringify(x)===cache){display(active);return}
    record=x;index=Math.min(index,x.series.length-1);
    if(!panel.isConnected){original.before(panel);host.querySelector('.summary').append(controls,note)}
    render();display(active);cache=JSON.stringify(x);
    window.dispatchEvent(new CustomEvent('bi-loaded',{detail:x}));
  }
  async function refresh(){
    try{
      const r=await fetch('/assets/bi/metrics.json',{cache:'no-store',signal:AbortSignal.timeout(12000)});
      if(!r.ok)throw Error();apply(await r.json());
    }catch{
      error='Data unavailable · '+(cache?'showing last loaded values':'showing original preview');
      if(!note.isConnected)host.querySelector('.summary').append(note);
      note.textContent=error;
    }
  }
  if(window.previewData){
    apply(window.previewData);
    window.addEventListener('bi-test',e=>apply(e.detail));
  }else{
    refresh();
    timer=setInterval(()=>{if(!document.hidden)refresh()},300000);
    document.addEventListener('visibilitychange',()=>{if(!document.hidden)refresh()});
  }
})();
