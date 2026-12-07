'use strict';
(async function stateViewer(){
 const find=id=>document.getElementById(id),mouse=find('state-mouse'),session=find('state-session'),slider=find('state-trial'),summary=find('state-summary');
 try{
  const response=await fetch('states.json');if(!response.ok)throw Error('State sequences could not load. Please reload.');
  const dataset=await response.json(),colors=['#440154','#21918c','#c5aa00'];let current,boundaries=[],start=0,end=0,scaleX,scaleY,cursor,selected;
  mouse.replaceChildren(...Object.keys(dataset.mice).map(id=>new Option(id,id)));mouse.value='GS029';mouse.disabled=false;session.disabled=false;slider.disabled=false;
  function inspect(value){
   const trial=Math.max(start,Math.min(end,Math.round(value))),state=current.states[trial],sessionIndex=d3.bisectRight(boundaries,trial);
   slider.value=trial;find('state-trial-value').textContent=trial.toLocaleString();
   find('state-detail').textContent=`Trial ${trial.toLocaleString()} · Session ${sessionIndex+1} · State ${state} · Posterior probability ${(100*current.confidence[trial]).toFixed(1)}%`;
   cursor.attr('x1',scaleX(trial)).attr('x2',scaleX(trial));selected.attr('cx',scaleX(trial)).attr('cy',scaleY(current.confidence[trial])).attr('stroke',colors[state-1]);
  }
  function draw(){
   const which=session.value,all=which==='all',i=all?0:Number(which);start=all?0:(i?boundaries[i-1]:0);end=all?current.n-1:(boundaries[i]??current.n)-1;
   slider.min=start;slider.max=end;
   summary.textContent=all?`${current.n.toLocaleString()} trials · ${current.sessions.length} sessions`:`${(end-start+1).toLocaleString()} trials · Session ${i+1} of ${current.sessions.length}`;
   find('state-title').textContent=`${current.mouse}: inferred state sequence`;
   const el=find('state-chart'),w=Math.max(260,el.clientWidth),h=el.clientHeight,m={l:62,r:16,t:16,b:44},svg=d3.select(el);
   svg.selectAll('*').remove();svg.attr('viewBox',`0 0 ${w} ${h}`).attr('aria-label',`${current.mouse}: inferred states for trials ${start}–${end}`);
   svg.append('title').text(`${current.mouse}: inferred GLM-HMM states`);svg.append('desc').text(`Trials ${start} to ${end}. State 1, 2 or 3 is the most probable state on each trial. Use Inspect trial to read individual values.`);
   const band=[m.t,m.t+46],trace=[band[1]+22,h-m.b],muted='#5d666b',axis='#9aa2a6';
   scaleX=d3.scaleLinear().domain([start-.5,end+.5]).range([m.l,w-m.r]);scaleY=d3.scaleLinear().domain([0,1]).range([trace[1],trace[0]]);
   svg.append('g').attr('transform',`translate(${m.l},0)`).call(d3.axisLeft(scaleY).tickValues([0,.5,1]).tickFormat(d3.format('.0%')).tickSize(-(w-m.l-m.r))).call(g=>g.select('.domain').remove()).call(g=>g.selectAll('.tick line').attr('stroke','#eceeef'));
   svg.append('g').attr('transform',`translate(0,${h-m.b})`).call(d3.axisBottom(scaleX).ticks(w<500?4:8).tickFormat(d3.format(',d')).tickSizeOuter(0)).call(g=>g.selectAll('.domain,.tick line').attr('stroke',axis));
   const runs=[];for(let t=start;t<=end;t++){const last=runs[runs.length-1];if(last&&last.state===current.states[t])last.to=t;else runs.push({state:current.states[t],from:t,to:t});}
   svg.append('g').selectAll('rect').data(runs).join('rect').attr('class','state-run').attr('data-state',r=>r.state).attr('x',r=>scaleX(r.from-.5)).attr('width',r=>Math.max(.6,scaleX(r.to+.5)-scaleX(r.from-.5))).attr('y',band[0]).attr('height',band[1]-band[0]).attr('fill',r=>colors[r.state-1]);
   const inside=boundaries.filter(t=>t>start&&t<=end);
   svg.append('g').selectAll('line').data(inside).join('line').attr('class','session-boundary').attr('x1',t=>scaleX(t-.5)).attr('x2',t=>scaleX(t-.5)).attr('y1',trace[0]).attr('y2',trace[1]).attr('stroke','#d9dcde');
   svg.append('g').selectAll('line').data(inside).join('line').attr('x1',t=>scaleX(t-.5)).attr('x2',t=>scaleX(t-.5)).attr('y1',band[0]).attr('y2',band[1]).attr('stroke','#fff').attr('stroke-width',1);
   const columns=Math.max(1,Math.min(end-start+1,Math.round(w-m.l-m.r))),size=(end-start+1)/columns,binned=d3.range(columns).map(i=>{const from=start+Math.floor(i*size),to=Math.max(from+1,start+Math.floor((i+1)*size));return{x:(from+to-1)/2,y:d3.mean(current.confidence.slice(from,to))};});
   svg.append('path').datum(binned).attr('d',d3.line().x(p=>scaleX(p.x)).y(p=>scaleY(p.y))).attr('fill','none').attr('stroke','#1b1f22').attr('stroke-width',1);
   svg.selectAll('text').attr('font-size',12).attr('fill',muted);
   svg.append('text').attr('x',m.l-9).attr('y',(band[0]+band[1])/2+4).attr('text-anchor','end').attr('font-size',12).attr('fill',muted).text('State');
   svg.append('text').attr('x',(m.l+w-m.r)/2).attr('y',h-9).attr('text-anchor','middle').attr('font-size',12).attr('fill',muted).text('Training trial');
   svg.append('text').attr('transform',`translate(12,${(trace[0]+trace[1])/2}) rotate(-90)`).attr('text-anchor','middle').attr('font-size',12).attr('fill',muted).text('Posterior');
   cursor=svg.append('line').attr('class','state-cursor').attr('y1',band[0]-6).attr('y2',h-m.b).attr('stroke','#1b1f22');
   selected=svg.append('circle').attr('class','state-cursor').attr('r',4.5).attr('fill','white').attr('stroke-width',2);
   svg.append('rect').attr('x',m.l).attr('y',band[0]).attr('width',w-m.l-m.r).attr('height',h-m.b-band[0]).attr('fill','transparent').on('pointermove',event=>{if(event.pointerType!=='touch')inspect(scaleX.invert(d3.pointer(event,el)[0]));}).on('click',event=>inspect(scaleX.invert(d3.pointer(event,el)[0])));
   inspect(Number(slider.value));
  }
  function chooseMouse(){
   current=dataset.mice[mouse.value];boundaries=d3.cumsum(current.sessions).slice(0,-1);
   session.replaceChildren(new Option('All sessions','all'),...current.sessions.map((_,i)=>new Option(`Session ${i+1}`,i)));slider.min=0;slider.max=current.n-1;slider.value=0;
   find('state-fit').textContent=current.mouse==='GS029'?'GS029 reproduces the individual notebook figure: the saved winning initialization (seed 301), 100 EM iterations, selected from 10 starts. Its likelihood, weights and occupancy match the saved notebook output at the reported precision.':'This sequence reproduces the saved 19-mouse batch fit: 75 EM iterations, using its recorded winning initialization from 3 starts. Likelihood, weights, transition probabilities and occupancy were checked against the saved results (absolute tolerance 0.000001).';
   draw();
  }
  mouse.onchange=chooseMouse;session.onchange=()=>{slider.min=0;slider.value=0;draw();};slider.oninput=()=>inspect(Number(slider.value));
  let resize;window.addEventListener('resize',()=>{clearTimeout(resize);resize=setTimeout(draw,120);});chooseMouse();
 }catch(error){summary.textContent=error.message;summary.setAttribute('role','alert');console.error(error);}
})();
