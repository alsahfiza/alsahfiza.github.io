(()=>{
function bind(report){
const series=report.series[0].points.map((point,i)=>{
 const [pct,total,female,male,estimate]=report.series.map(s=>s.points[i].value);
 return [Number(point.category),total,pct,100-pct,female,male,estimate];
});
const last=series.at(-1),prior=series.find(row=>row[0]===last[0]-1);
const numbers=[last[1].toLocaleString('en-US'),last[6].toLocaleString('en-US'),last[2].toFixed(2)+'%',prior?((last[1]/prior[1]-1)*100).toFixed(2)+'%':'—'];
document.querySelectorAll('.facts .fact b').forEach((node,i)=>node.textContent=numbers[i]);

const el=id=>document.getElementById(id),fmt=x=>x.toLocaleString('en-US'),pct=x=>x.toFixed(2)+'%',signed=x=>(x>0?'+':'')+x.toFixed(2),lookup=y=>series.find(r=>r[0]===+y);
let selected=last[0];
const chart=()=>{
const col=+el('metric').value, max=Math.max(...series.map(r=>r[col]),({2:10,6:200000,1:2400000,4:1200000,5:1200000})[col]),show=x=>col===2?pct(x):fmt(x);
el('scale27').innerHTML=[max,max*0.75,max*0.5,max*0.25,0].map(v=>'<span>'+(col===2?v+'%':v>=1000000?(v/1000000)+'M':v?v/1000+'k':'0')+'</span>').join('');
el('trend').innerHTML=Array.from({length:last[0]-2012},(_,i)=>{
 const y=2013+i,r=lookup(y),label=String(y).slice(-2);
 return r?'<button title="'+y+' · '+show(r[col])+'" aria-label="'+y+', '+show(r[col])+'" aria-pressed="'+(selected===y)+'" data-y="'+y+'"><i style="height:'+184*r[col]/max+'px"></i>'+label+'</button>':'<span title="2023 unavailable">–<br>23</span>'
}).join('');
const r=lookup(selected),p=lookup(selected-1);
el('readout').innerHTML='<b>'+selected+' · '+show(r[col])+'</b><span>'+(!p?'Prior year unavailable':(col===2?signed(r[col]-p[col])+' pp':signed(100*(r[col]/p[col]-1))+'%')+' vs. '+p[0])+'</span>';
};
el('trend').onclick=e=>{const b=e.target.closest('button');if(!b)return;selected=+b.dataset.y;chart();el('trend').querySelector('[aria-pressed=true]').focus({preventScroll:true})};
el('metric').onchange=chart;chart();
el('years').innerHTML=series.filter(r=>lookup(r[0]-1)).reverse().map(r=>'<option value="'+r[0]+'">'+(r[0]-1)+' → '+r[0]+'</option>').join('');
function calc(){
 const y=+el('years').value,a=lookup(y-1)[6],b=lookup(y)[6],n=el('base').valueAsNumber,m=el('actual').valueAsNumber;
 el('first').textContent=(y-1)+' enrollment';el('second').textContent=y+' enrollment';
 el('base').max=a;el('actual').max=b;
 if(!el('base').validity.valid||!el('actual').validity.valid){el('answer').textContent='Enter whole numbers from 1 to '+fmt(a)+' for '+(y-1)+' and 0 to '+fmt(b)+' for '+y+'.';return}
 const goal=Math.ceil(n*b/a),diff=m-goal;
 el('answer').innerHTML='Enrollment needed to hold share in '+y+'<b>'+fmt(goal)+' students</b>Private market share &nbsp; '+pct(n/a*100)+' → '+pct(m/b*100)+'<br>'+(!diff?'At the benchmark':fmt(Math.abs(diff))+' students '+(diff<0?'below':'above')+' the benchmark')+'.';
}
['base','actual','years'].forEach(id=>el(id).oninput=calc);el('reset27').onclick=()=>{el('years').value=2025;el('base').value=5000;el('actual').value=5500;calc()};calc();
el('rows27').innerHTML=series.slice().reverse().map(r=>'<tr><td>'+r[0]+'</td><td>'+fmt(r[1])+'</td><td>'+pct(r[2])+'</td><td>'+fmt(r[6])+'</td></tr>').join('');
}
window.addEventListener('bi-loaded',e=>bind(e.detail));
if(window.previewData)bind(window.previewData['saudi-market']);
})();