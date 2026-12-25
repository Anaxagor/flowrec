// Curves follow the preference grid. Domination is computed separately over the visible points.
function frontier(points,x){
  return points.filter(a=>!points.some(b=>b[x]>=a[x] && b.ndcg>=a.ndcg && (b[x]>a[x] || b.ndcg>a.ndcg)))
    .sort((a,b)=>a[x]-b[x])
}
function aggregate(rows,mode){
  const wanted=mode==='mean'?[42,43,44]:[Number(mode)]
  const chosen=rows.filter(p=>wanted.includes(p.seed))
  if(chosen.length!==wanted.length || new Set(chosen.map(p=>p.seed)).size!==wanted.length)return null
  const p={w:chosen[0].w,epochs:chosen.map(r=>r.seed+' → '+r.epoch).join(' · ')}
  for(const k of ['ndcg','novelty','coverage']){
    if(chosen.every(r=>Number.isFinite(r[k])))p[k]=chosen.reduce((s,r)=>s+r[k],0)/wanted.length
  }
  return p
}
function scale(values,start,end,n,percent=false){
  const min=Math.min(...values),max=Math.max(...values)
  const pad=(max-min || Math.max(.001, max*.08))*.1
  const lo=Math.max(0,min-pad),hi=Math.min(1,max+pad)
  const raw=(hi-lo)/n,unit=10**Math.floor(Math.log10(raw))
  const step=[1,2,2.5,5,10].find(i=>unit*i>=raw)*unit
  const ticks=[]
  for(let i=Math.ceil(lo/step);i*step<=hi+step*1e-8;i++){
    const v=i*step*(percent?100:1)
    ticks.push([i*step, v.toFixed(Math.min(10,Math.max(0,-Math.floor(Math.log10(step*(percent?100:1)))+(Math.abs(step/unit-2.5)<1e-8?1:0))))+(percent?'%':'')])
  }
  return {ticks,at:v=>start+(v-lo)/(hi-lo)*(end-start)}
}
function paretoArms(all){
  return all.filter(([key])=>!['classic','ray','integrated'].includes(key))
}
if(typeof module!=='undefined')module.exports={frontier,aggregate,scale,paretoArms}
if(typeof window!=='undefined')(()=>{
const el=id=>document.getElementById(id)
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'})[c])
const losses=['Prefix CE','DB','TB'], short=['CE','DB','TB']
const plotArms=paretoArms(arms)
const ws=[0,.25,.5,.75,1]
const tones=[
  ['#b34c2d','#305cb0','#985198'], ['#007c76','#c67a13','#357d42'],
  ['#ac4467','#22678a','#6955ae'], ['#8c5c34','#21938f','#7d863a'],
  ['#b0444a','#37648e','#53602c'], ['#50756b','#ab577d','#8f7027'],
  ['#097d9c','#be5928','#583b7c'], ['#4f7934','#91444a','#66649d']
]
const names=['Fixed ω',...plotArms.slice(5).map(a=>a[1])]
const id=(i,j)=>i+'/'+j
const choices=plotArms.flatMap((_,i)=>losses.map((_,j)=>id(i,j)))
const selected=new Set(choices)
const refs=new Set(['tiger'])
const storageKey='flowrec.beauty.eligible108.references.v1'
let source=[],baselines=[],custom=[],split='validation',focus='',current=[],currentLegend=[]
try{custom=JSON.parse(localStorage.getItem(storageKey)||'[]').filter(p=>p.manual&&/^ref-\d+$/.test(p.model))}catch{}
const toggle=(keys,on=!keys.every(k=>selected.has(k)))=>{
  keys.forEach(k=>on?selected.add(k):selected.delete(k))
  redraw()
}
const pick=el('pickers')
pick.innerHTML='<small>Лосс</small>'+short.map((k,j)=>'<button class="col" style="color:'+colors[j]+'" title="'+losses[j]+' · весь столбец">'+k+'</button>').join('')+
  plotArms.map(([arm,title],i)=>(i===5?'<div class="line"></div>':'')+'<button class="arm" title="Вся строка">'+title+'</button>'+
    losses.map((loss,j)=>'<label style="--tone:'+colors[j]+'"><input type="checkbox" aria-label="'+title+' · '+loss+'" value="'+id(i,j)+'"></label>').join('')).join('')
pick.querySelectorAll('.col').forEach((b,j)=>b.onclick=()=>toggle(plotArms.map((_,i)=>id(i,j))))
pick.querySelectorAll('.arm').forEach((b,i)=>b.onclick=()=>toggle(losses.map((_,j)=>id(i,j))))
pick.onchange=e=>toggle([e.target.value],e.target.checked)
el('pickAll').onclick=()=>toggle(choices,true)
el('pickNone').onclick=()=>{refs.clear();el('refFront').checked=false;toggle(choices,false)}
const axis=()=>el('axis').querySelector('.selected').dataset.axis, mode=()=>el('seedMode').value
const xName=()=>axis()==='coverage'?'Coverage@10':'Novelty@10'
const splitName=()=>split==='validation'?'Валидация · Beam 10':'Тест · Beam 20'
const format=(v,k)=>!Number.isFinite(v)?'—':k==='coverage'?(100*v).toFixed(2)+'%':v.toFixed(6)
function redraw(){focus='';draw()}
el('splits').onclick=e=>{
  if(!e.target.dataset.split||split===e.target.dataset.split)return
  split=e.target.dataset.split
  syncSplit();redraw()
}
function syncSplit(){
  for(const b of el('splits').children)b.classList.toggle('selected',b.dataset.split===split)
}
syncSplit()
el('axis').onclick=e=>{
  if(!e.target.dataset.axis||axis()===e.target.dataset.axis)return
  for(const b of el('axis').children){
    b.classList.toggle('selected',b===e.target)
    b.setAttribute('aria-pressed',String(b===e.target))
  }
  redraw()
}
el('seedMode').onchange=el('unzoom').onclick=redraw
el('refFront').onchange=el('showW').onchange=el('showFront').onchange=draw
const form=el('baseForm')
el('addBase').onclick=()=>{
  form.reset()
  el('baseProtocol').textContent='Beauty 2014 · '+splitName()+' · 22 363 пользователя'
  for(const k of ['coverage','novelty'])form.elements[k].required=axis()===k
  el('baseDialog').showModal()
}
el('dismissBase').onclick=()=>el('baseDialog').close()
function storeRefs(){try{localStorage.setItem(storageKey,JSON.stringify(custom))}catch{}}
form.onsubmit=e=>{
  e.preventDefault()
  const label=form.elements.title.value.trim()
  if(!label){form.elements.title.focus();return}
  const p={model:'ref-'+Date.now(),label,manual:true,split,ndcg:form.elements.ndcg.valueAsNumber}
  if(form.elements.novelty.value)p.novelty=form.elements.novelty.valueAsNumber
  if(form.elements.coverage.value)p.coverage=form.elements.coverage.valueAsNumber/100
  custom.push(p);refs.add(p.model);storeRefs();el('baseDialog').close();redraw()
}
function referenceList(){
  const list=[...baselines,...custom].filter(b=>b.split===split)
  const title=b=>b.manual?b.label+' · вручную':b.model==='tiger'?'TIGER θ₀':'SASRec'
  el('baselineList').innerHTML=list.map(b=>{
    const missing=!Number.isFinite(b[axis()])
    return '<div class="bitem"><label><input type="checkbox" value="'+esc(b.model)+'" '+(refs.has(b.model)&&!missing?'checked ':'')+(missing?'disabled':'')+'>'+esc(title(b))+(missing?' · нет '+xName():'')+'</label>'+
      (b.manual?'<button aria-label="Удалить бейзлайн" data-remove="'+b.model+'">×</button>':'')+'</div>'
  }).join('')
  return list.filter(b=>refs.has(b.model)&&Number.isFinite(b[axis()])).map((b,i)=>({
    key:b.model,title:title(b),reference:true,shape:b.model==='sasrec'?4:3,
    color:b.model==='sasrec'?'#7949a5':b.manual?['#714b30','#487a38','#964975'][i%3]:'#213449',
    points:[{...b,w:null}]
  }))
}
el('baselineList').onchange=e=>{const b=e.target;b.checked?refs.add(b.value):refs.delete(b.value);redraw()}
el('baselineList').onclick=e=>{
  const k=e.target.dataset.remove
  if(k){custom=custom.filter(b=>b.model!==k);refs.delete(k);storeRefs();redraw()}
}
function series(){
  const groups=new Map(), ready=new Set()
  const boxes=pick.querySelectorAll('input')
  const rows=source.map(d=>(d.points||[]).filter(p=>p.split===split))
  for(let i=0;i<plotArms.length;i++)for(let j=0;j<3;j++){
    const k=id(i,j), box=boxes[i*3+j], arm=plotArms[i][0], g=Math.max(0,i-4)
    const cell=(rows[j]||[]).filter(p=>p.arm===arm)
    const weights=i<5?[ws[i]]:ws
    const points=weights.map(w=>aggregate(cell.filter(r=>r.w===w),mode())).filter(p=>p&&Number.isFinite(p[axis()]))
    const n=new Set(cell.filter(p=>Number.isFinite(p[axis()])).map(p=>p.seed)).size
    box.checked=selected.has(k)
    box.parentElement.classList.toggle('later',points.length<weights.length)
    box.parentElement.title=losses[j]+' · '+plotArms[i][1]+' · сидов с данными '+n+'/3'
    if(!points.length||!box.checked)continue
    ready.add(k)
    const key=id(g,j)
    if(!groups.has(key))groups.set(key,{key,title:losses[j]+' · '+names[g],shape:j,color:tones[g][j],points:[]})
    groups.get(key).points.push(...points)
  }
  el('selectionNote').textContent='С данными '+ready.size+' из '+selected.size+' выбранных. Бледные клетки ждут результатов.'
  return [...groups.values(),...referenceList()]
}
function marker(j,x,y,c,r=5){
  const attr=' fill="'+c+'" stroke="white" stroke-width="1.25"'
  if(j===0)return '<circle cx="'+x+'" cy="'+y+'" r="'+r+'"'+attr+'/>'
  const coords=[[],[[-1,-1],[1,-1],[1,1],[-1,1]],[[0,-1.3],[1.2,1],[-1.2,1]],[[0,-1.45],[1.35,0],[0,1.45],[-1.35,0]],
    Array.from({length:10},(_,i)=>[Math.sin(i*Math.PI/5)*(i%2?.7:1.55),-Math.cos(i*Math.PI/5)*(i%2?.7:1.55)])][j]
  return '<polygon points="'+coords.map(([a,b])=>[x+a*r,y+b*r].join(',')).join(' ')+'"'+attr+'/>'
}
function symbol(s){
  const line='<path d="M1 9H31" stroke="'+s.color+'" stroke-width="2" '+(s.front?'stroke-dasharray="4 4"':'')+'/>'
  return (s.reference?'':line)+(s.front?'':marker(s.shape,16,9,s.color,4.6))
}
const tag=(x,y,t,attrs='')=>'<text x="'+x+'" y="'+y+'" '+attrs+'>'+esc(t)+'</text>'
function labels(pts,width,height){
  // Allocate label boxes around each mark, reserving room for nearby symbols.
  const overlaps=(a,b)=>Math.abs(a.x-b.x)<a.w+b.w && Math.abs(a.y-b.y)<a.h+b.h
  const boxes=pts.map(p=>({x:p.x,y:p.y,w:7,h:7}))
  let html=''
  for(const p of pts.slice().sort((a,b)=>Number(b.on)-Number(a.on))){
    if(p.w===null||!el('showW').checked)continue
    const t=String(p.w),w=3.6*t.length+2
    for(const [dx,dy] of [[0,-16],[0,16],[w+9,0],[-w-9,0],[w+5,-15],[-w-5,15],[w+5,15],[-w-5,-15],[0,-30],[0,30]]){
      const x=p.x+dx,y=p.y+dy
      const box={x,y,w,h:7}
      if(x-w<76||x+w>width-4||y<8||y>height-49||boxes.some(b=>overlaps(b,box)))continue
      boxes.push(box)
      if(Math.abs(dy)>18)html+='<path d="M'+p.x+' '+(p.y+Math.sign(dy)*8)+'V'+(y-Math.sign(dy)*7)+'" stroke="'+p.color+'" opacity=".45"/>'
      html+=tag(x,y+4,t,'fill="'+p.color+'" text-anchor="middle" font-weight="650" font-size="12" stroke="white" stroke-width="3" paint-order="stroke"')
      break
    }
  }
  return html
}
const plot=el('plot'),tip=el('pTip')
function draw(){
  if(el('pareto').hidden)return
  const all=series(), metric=axis(), frontOn=el('showFront').checked
  const visible=focus?all.filter(s=>s.key===focus):all
  el('unzoom').hidden=!focus
  const W=Math.max(330,Math.floor(plot.clientWidth)), H=Math.min(483,Math.max(350,Math.round(W*.51)))
  const pts=visible.flatMap(({key,title,color,shape,points})=>points.map(p=>({...p,key,title,color,shape})))
  const contextual=pts.filter(p=>p.key==='sasrec'||p.manual)
  el('includeRefs').hidden=!frontOn||!contextual.length
  const includeRefs=el('refFront').checked&&contextual.length
  const front=frontier(includeRefs?pts:pts.filter(p=>!contextual.includes(p)),metric)
  const models=pts.filter(p=>p.w!==null)
  current=pts
  currentLegend=visible.slice()
  if(frontOn&&front.length)currentLegend.push({title:includeRefs?'Фронт с ориентирами':'Парето-фронт',front:true,color:'#39495c'})
  el('pTitle').textContent=focus&&visible.length?visible[0].title:'NDCG@10 × '+xName()
  el('pSubtitle').textContent=splitName()+'   /   '+el('seedMode').selectedOptions[0].text+'   /   точек '+pts.length+(frontOn?'   /   на фронте '+front.length:'')
  el('pLegend').innerHTML=currentLegend.map((s,i)=>{
    const content='<svg width="32" height="18" aria-hidden="true">'+symbol(s)+'</svg>'+esc(s.title)
    return s.front||s.reference?'<span class="entry">'+content+'</span>':'<button class="entry" data-index="'+i+'" title="Показать отдельно">'+content+'</button>'
  }).join('')
  tip.hidden=true
  el('saveSvg').disabled=!pts.length
  const notes=[]
  if(!models.length&&selected.size&&!focus)notes.push(split==='test'?'Тестовые точки появятся после обучения и оценки выбранных моделей.':'Пока нет выбранных моделей с полным набором результатов. Можно выбрать отдельный сид.')
  if(models.length)notes.push('Линии следуют росту ω. Нажмите на название кривой в легенде, чтобы увеличить её.')
  if(metric==='coverage'){
    const pending=source.flatMap((d,j)=>(d.points||[]).filter(p=>
      p.split===split && !Number.isFinite(p.coverage) && (mode()==='mean'||Number(mode())===p.seed)
      && selected.has(id(plotArms.findIndex(([arm])=>arm===p.arm),j))))
    if(pending.length)notes.unshift('Ждут расчёта Coverage@10 · '+pending.length+' замеров по сидам.')
    notes.push('Охват — доля каталога из 12 101 товара, попавшая в топ-10 хотя бы одного пользователя.')
  }
  if(contextual.length){
    if(pts.some(p=>p.key==='sasrec'))notes.push('SASRec ранжирует весь каталог напрямую.')
    if(frontOn)notes.push(includeRefs?'Ориентиры включены в общий фронт.':'Ориентиры не входят в расчёт фронта.')
  }
  el('notes').textContent=notes.join(' ')
  el('numbers').hidden=!pts.length
  el('pHead').innerHTML='<tr><th>Модель</th><th>ω</th><th>NDCG@10</th><th>'+xName()+'</th><th>Сид → эпоха</th></tr>'
  el('pRows').innerHTML=pts.map(p=>'<tr><td>'+esc(p.title)+(frontOn&&front.includes(p)?' ◉':'')+'</td><td>'+(p.w??'—')+'</td><td>'+format(p.ndcg)+'</td><td>'+format(p[metric],metric)+'</td><td>'+esc(p.epochs||'—')+'</td></tr>').join('')
  if(!pts.length){
    plot.innerHTML='<div class="empty" style="margin:70px 0">'+(selected.size?'Нет точек для этого среза':'Выберите постановки или бейзлайны')+'</div>'
    return
  }
  const left=87,right=W-23,bottom=H-62,top=24
  const X=scale(pts.map(p=>p[metric]),left,right,Math.max(2,Math.floor((right-left)/93)),metric==='coverage')
  const Y=scale(pts.map(p=>p.ndcg),bottom,top,7)
  const grid='stroke="#e2e8ed" stroke-width="1"'
  let svg='<rect width="100%" height="100%" fill="white"/><g fill="#516679" font-size="12">'
  for(const [v,t] of X.ticks){
    const x=X.at(v)
    svg+='<path d="M'+x+' '+top+'V'+bottom+'" '+grid+'/>'+tag(x,bottom+23,t,'text-anchor="middle"')
  }
  for(const [v,t] of Y.ticks){
    const y=Y.at(v)
    svg+='<path d="M'+left+' '+y+'H'+right+'" '+grid+'/>'+tag(left-10,y+4,t,'text-anchor="end"')
  }
  svg+='</g><g font-size="14" font-weight="550" fill="#1e394d" text-anchor="middle">'+
    tag((left+right)/2,H-10,xName())+tag(0,0,'NDCG@10','transform="translate(14 '+(bottom+top)/2+') rotate(-90)"')+'</g>'
  pts.forEach(p=>{p.x=X.at(p[metric]);p.y=Y.at(p.ndcg);p.on=frontOn&&front.includes(p)})
  const line=(list,c,style='')=>list.length<2?'':'<polyline points="'+list.map(p=>p.x+','+p.y).join(' ')+'" fill="none" stroke="'+c+'" stroke-linejoin="round" stroke-width="2.1" '+style+'/>'
  for(const s of visible){
    let prev=null
    for(const p of pts.filter(p=>p.key===s.key)){
      if(prev&&p.w-prev.w===.25)svg+=line([prev,p],s.color,'opacity=".86"')
      prev=p
    }
  }
  if(frontOn)svg+=line(front,'#39495c','stroke-dasharray="5 6"')
  svg+='<g pointer-events="none">'+labels(pts,W,H)+'</g>'
  pts.forEach((p,i)=>{
    const label=p.title+(p.w===null?'':' · ω '+p.w)+' · NDCG '+format(p.ndcg)+' · '+xName()+' '+format(p[metric],metric)
    svg+='<g data-point="'+i+'" tabindex="0" role="img" aria-label="'+esc(label)+'"><circle class="halo" cx="'+p.x+'" cy="'+p.y+'" r="11" fill="'+p.color+'" opacity="0"/>'
    if(p.on)svg+='<circle cx="'+p.x+'" cy="'+p.y+'" r="8" fill="white" stroke="#39495c" stroke-width="1.5"/>'
    svg+=marker(p.shape,p.x,p.y,p.color,p.w===null?6.3:5.1)+'</g>'
  })
  plot.innerHTML='<svg xmlns="http://www.w3.org/2000/svg" width="'+W+'" height="'+H+'" viewBox="0 0 '+W+' '+H+'" font-family="Arial, sans-serif">'+svg+'</svg>'
}
el('pLegend').onclick=e=>{
  const button=e.target.closest('button')
  if(button){const k=currentLegend[button.dataset.index].key;focus=focus===k?'':k;draw()}
}
function showPoint(e){
  const node=e.target.closest('[data-point]')
  if(!node){tip.hidden=true;return}
  const p=current[node.dataset.point]
  tip.innerHTML='<b>'+esc(p.title)+(p.w===null?'':' · ω = '+p.w)+'</b><span>NDCG@10 &nbsp; '+format(p.ndcg)+'</span><span>'+xName()+' &nbsp; '+format(p[axis()],axis())+'</span>'+
    (p.epochs?'<span>Сид → эпоха &nbsp; '+esc(p.epochs)+'</span>':'')+(p.on?'На Парето-фронте':'')
  tip.hidden=false
  tip.style.left=Math.max(0,Math.min(p.x+12,plot.clientWidth-tip.offsetWidth))+'px'
  tip.style.top=(p.y>tip.offsetHeight+12?p.y-tip.offsetHeight-9:p.y+12)+'px'
}
plot.onpointerover=plot.onfocusin=plot.onclick=showPoint
plot.onpointerleave=plot.onfocusout=()=>tip.hidden=true
el('saveSvg').onclick=()=>{
  const svg=plot.querySelector('svg')
  if(!svg)return
  const width=svg.width.baseVal.value, height=svg.height.baseVal.value
  let x=20,y=83
  let header=tag(20,30,'Beauty 2014   /   '+el('pTitle').textContent,'font-size="19" font-weight="bold"')+
    tag(20,53,el('pSubtitle').textContent,'fill="#56697a" font-size="13"')
  for(const s of currentLegend){
    const size=s.title.length*7.6+60
    if(x>20&&x+size>width){y+=24;x=20}
    header+='<g transform="translate('+x+' '+(y-12)+')">'+symbol(s)+tag(37,13,s.title,'font-size="12"')+'</g>'
    x+=size
  }
  const full=height+y+24
  const out='<svg xmlns="http://www.w3.org/2000/svg" width="'+width+'" height="'+full+'" viewBox="0 0 '+width+' '+full+'" font-family="Arial,sans-serif" fill="#182f44"><rect width="100%" height="100%" fill="white"/>'+header+'<g transform="translate(0 '+(y+12)+')">'+svg.innerHTML+'</g></svg>'
  const link=document.createElement('a')
  link.download='beauty-'+split+'-'+axis()+'-'+mode()+'.svg'
  link.href=URL.createObjectURL(new Blob([out],{type:'image/svg+xml'}));link.click()
  setTimeout(()=>URL.revokeObjectURL(link.href),1000)
}
new ResizeObserver(()=>{if(!el('pareto').hidden&&Math.max(330,Math.floor(plot.clientWidth))!==Number(plot.querySelector('svg')?.getAttribute('width'))&&current.length)draw()}).observe(el('canvas'))
source=report.series
baselines=report.baselines
draw()
})()
