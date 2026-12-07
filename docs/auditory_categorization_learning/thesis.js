'use strict';
// Figures for the thesis results. Uses $, plot, tooltip, blue, orange and gray from app.js.
(async function thesisFigures(){
 const ink='#1b1f22',muted='#5d666b',axis='#9aa2a6',grid='#eceeef',faint='#b9bfc2';
 const pct=g=>100*(Math.exp(g)-1),fmt=(v,d=2)=>(v<0?'−':'')+Math.abs(v).toFixed(d),mean=a=>d3.mean(a),median=a=>d3.median(a);
 const tip=(event,lines)=>{tooltip.replaceChildren(...lines.map(t=>{const e=document.createElement('div');e.textContent=t;return e;}));tooltip.hidden=false;tooltip.style.left=Math.min(event.clientX+12,window.innerWidth-270)+'px';tooltip.style.top=Math.max(8,event.clientY-20-18*lines.length)+'px';};
 const untip=()=>{tooltip.hidden=true;};
 const options=(id,values,selected)=>{const el=$(id);el.replaceChildren(...values.map(v=>Array.isArray(v)?new Option(v[1],v[0]):new Option(v,v)));if(selected!==undefined)el.value=selected;return el;};
 let data;
 try{const response=await fetch('thesis.json');if(!response.ok)throw Error('The thesis results could not load.');data=await response.json();}
 catch(error){document.querySelectorAll('#static-summary,#drift-summary,#ladder-summary,#sim-summary,#track-summary,#recovery-summary').forEach(e=>{e.textContent=error.message;});console.error(error);return;}
 const mice=data.mice,group=data.groups,jitter=i=>((i*7)%19)/18-.5;

 // Columns of dots, one dot per mouse. columns: [{label, values}], values aligned with mice.
 function strip(id,columns,{yLabel,unit='',digits=2,connect=false,style}={}){
  const el=$(id),w=Math.max(260,el.clientWidth),h=el.clientHeight,m={l:62,r:16,t:14,b:columns.some(c=>c.label.includes('\n'))?52:36},svg=d3.select(el);svg.selectAll('*').remove();svg.attr('viewBox',`0 0 ${w} ${h}`);
  const all=columns.flatMap(c=>c.values),ext=d3.extent([...all,0]),pad=(ext[1]-ext[0])*.07,y=d3.scaleLinear().domain([ext[0]-pad,ext[1]+pad]).range([h-m.b,m.t]).nice(),x=d3.scalePoint().domain(columns.map((_,i)=>i)).range([m.l,w-m.r]).padding(.6),spread=Math.min(34,x.step()*.22);
  svg.append('g').attr('transform',`translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5).tickSize(-(w-m.l-m.r))).call(g=>g.select('.domain').remove()).call(g=>g.selectAll('.tick line').attr('stroke',grid));
  svg.append('line').attr('x1',m.l).attr('x2',w-m.r).attr('y1',y(0)).attr('y2',y(0)).attr('stroke',axis);
  if(connect)mice.forEach((_,i)=>svg.append('path').attr('d',d3.line()(columns.map((c,k)=>[x(k)+jitter(i)*spread,y(c.values[i])]))).attr('fill','none').attr('stroke','#d9dcde'));
  columns.forEach((c,k)=>{
   c.label.split('\n').forEach((line,j)=>svg.append('text').attr('x',x(k)).attr('y',h-m.b+19+15*j).attr('text-anchor','middle').text(x.step()<64?line.replace('vs. ','– '):line));
   svg.append('line').attr('x1',x(k)-spread-7).attr('x2',x(k)+spread+7).attr('y1',y(mean(c.values))).attr('y2',y(mean(c.values))).attr('stroke',ink).attr('stroke-width',2);
   c.values.forEach((v,i)=>{const s=style?style(i):{fill:blue,stroke:'#fff'};svg.append('circle').attr('cx',x(k)+jitter(i)*spread).attr('cy',y(v)).attr('r',3.6).attr('fill',s.fill).attr('stroke',s.stroke).attr('stroke-width',1.2).on('pointermove',event=>tip(event,[`${mice[i]} (${group[mice[i]]})`,`${c.label.replace('\n',' ')}: ${fmt(v,digits)}${unit}`])).on('pointerleave',untip);});
  });
  svg.selectAll('text').attr('font-size',12).attr('fill',muted);
  svg.append('text').attr('transform',`translate(12,${(m.t+h-m.b)/2}) rotate(-90)`).attr('text-anchor','middle').attr('font-size',12).attr('fill',muted).text(yLabel);
 }
 const byGroup=i=>({drifting:{fill:ink,stroke:'#fff'},stationary:{fill:'#fff',stroke:ink},unclassified:{fill:faint,stroke:'#fff'}})[group[mice[i]]];

 // Static GLM
 function staticFigure(){
  const view=$('#static-view').value,st=data.static;
  if(view==='gains'){
   strip('#static-chart',st.gains.map(g=>({label:g.label,values:g.values.map(pct)})),{yLabel:'Held-out improvement (% per trial)',unit:'%',digits:3});
   $('#static-summary').textContent='Stimulus vs. bias only: +'+mean(st.stimulusGain.map(pct)).toFixed(0)+'% per trial (not shown)';
   $('#static-caption').textContent='Improvement in held-out prediction on the testing sessions when each change is made to the stimulus + bias model. Dots are mice; the bar marks the mean.';
  }else{
   strip('#static-chart',st.weights.map(wt=>({label:wt.label,values:wt[view]})),{yLabel:'Weight (logit)'});
   const stim=st.weights.find(wt=>wt.key==='stimulus')[view];
   $('#static-summary').textContent=`Median stimulus weight ${median(stim).toFixed(2)} · 19 mice`;
   $('#static-caption').textContent=`Weights of the full static GLM fit to the ${view} sessions. Dots are mice; the bar marks the mean.`;
  }
 }

 // PsyTrack trajectories and gains
 function driftFigure(){
  const id=$('#drift-mouse').value,t=data.psytrack.trajectories[id],series=k=>t.x.map((x,i)=>({x,y:t[k][i]}));
  $('#drift-summary').textContent=`${group[id]} · ${t.n.toLocaleString()} trials · bias from ${fmt(t.biasRange[0])} to ${fmt(t.biasRange[1])} · ${t.bin}-trial bins`;
  plot('#drift-chart',[{name:'Low-evidence weight',color:blue,width:1.5,values:series('low')},{name:'High-evidence weight',color:orange,width:1.5,values:series('high')},{name:'Bias',color:ink,values:series('bias')}],{xDomain:[0,t.n],yDomain:null,yLabel:'Weight (logit)',percent:false,vlines:t.sessions,hline:0});
 }
 function driftGains(){
  strip('#drift-gain-chart',[{label:'Training sessions',values:data.psytrack.gainTraining.map(pct)},{label:'Testing sessions',values:data.psytrack.gainTesting.map(pct)}],{yLabel:'PsyTrack vs. static (% per trial)',unit:'%',connect:true,style:byGroup});
 }

 // Ranking of the 18 models
 function ladderFigure(){
  const L=data.ladder,models=L.models,n=mice.length,best=mice.map((_,i)=>d3.min(models,m=>L.cv[m][i])),worse=Object.fromEntries(models.map(m=>[m,L.cv[m].map((v,i)=>pct(v-best[i]))]));
  const order=[...models].sort((a,b)=>median(worse[a])-median(worse[b])),wins=Object.fromEntries(models.map(m=>[m,L.cv[m].filter((v,i)=>v===best[i]).length])),chosen=mice.indexOf($('#ladder-mouse').value);
  const el=$('#ladder-chart'),w=Math.max(260,el.clientWidth),h=el.clientHeight,m={l:78,r:w<520?16:92,t:10,b:44},svg=d3.select(el);svg.selectAll('*').remove();svg.attr('viewBox',`0 0 ${w} ${h}`);
  const x=d3.scaleSymlog().constant(1).domain([0,d3.max(models.flatMap(k=>worse[k]))*1.05]).range([m.l,w-m.r]),y=d3.scalePoint().domain(order).range([m.t,h-m.b]).padding(.6),ticks=[0,.5,1,2,5,10,20,40].filter(t=>t<=x.domain()[1]);
  ticks.forEach(t=>{svg.append('line').attr('x1',x(t)).attr('x2',x(t)).attr('y1',m.t).attr('y2',h-m.b).attr('stroke',t?grid:axis);svg.append('text').attr('x',x(t)).attr('y',h-m.b+17).attr('text-anchor','middle').text(t);});
  order.forEach(k=>{
   const hasC=k.endsWith('C');svg.append('text').attr('x',m.l-12).attr('y',y(k)+4).attr('text-anchor','end').attr('fill',hasC?blue:muted).attr('data-keep',1).text(k);
   worse[k].forEach((v,i)=>{if(i!==chosen)svg.append('circle').attr('cx',x(v)).attr('cy',y(k)+jitter(i)*y.step()*.5).attr('r',2.2).attr('fill',faint).on('pointermove',event=>tip(event,[`${mice[i]} · ${k}`,`${v.toFixed(2)}% worse than its best model`])).on('pointerleave',untip);});
   svg.append('circle').attr('cx',x(median(worse[k]))).attr('cy',y(k)).attr('r',5).attr('fill',hasC?blue:ink).attr('stroke','#fff').attr('stroke-width',1.2).on('pointermove',event=>tip(event,[k,`Median ${median(worse[k]).toFixed(2)}% worse than each mouse’s best`])).on('pointerleave',untip);
   if(chosen>=0)svg.append('circle').attr('cx',x(worse[k][chosen])).attr('cy',y(k)).attr('r',4).attr('fill','#fff').attr('stroke',orange).attr('stroke-width',2).on('pointermove',event=>tip(event,[`${mice[chosen]} · ${k}`,`${worse[k][chosen].toFixed(2)}% worse than its best model`])).on('pointerleave',untip);
   if(wins[k]&&w>=520)svg.append('text').attr('x',w-m.r+10).attr('y',y(k)+4).text(`best in ${wins[k]}/${n}`);
  });
  svg.selectAll('text').attr('font-size',12).filter(function(){return !this.dataset.keep;}).attr('fill',muted);
  svg.append('text').attr('x',(m.l+w-m.r)/2).attr('y',h-6).attr('text-anchor','middle').attr('font-size',12).attr('fill',muted).text(w<520?'% worse than the mouse’s best model':'Worse than each mouse’s best model (% per trial, held-out)');
  const withC=order.filter(k=>k.endsWith('C')),top=order.slice(0,withC.length);
  $('#ladder-summary').textContent=chosen>=0?`${mice[chosen]} (${group[mice[chosen]]}): best model ${models.find(k=>L.cv[k][chosen]===best[chosen])}`:`Top ${top.length} by median: ${top.every(k=>k.endsWith('C'))?'all':top.filter(k=>k.endsWith('C')).length} include C`;
 }
 function moduleFigure(){
  const cv=data.ladder.cv,pairs=[['S+C','S0'],['A+C','A0'],['B+C','B0'],['S+F','S0'],['A+F','A0'],['B+F','B0'],['S+R','S0'],['B0','A0']];
  strip('#module-chart',pairs.map(([a,b])=>({label:`${a}\nvs. ${b}`,values:cv[b].map((v,i)=>pct(v-cv[a][i]))})),{yLabel:'Held-out improvement (% per trial)',unit:'%',digits:3,style:byGroup});
 }

 // Real against simulated session accuracy
 function simFigure(){
  const id=$('#sim-mouse').value,S=data.simulations[id],sessions=S.real.high.length,xs=d3.range(1,sessions+1),best=Object.keys(S.models).find(k=>S.models[k].dBic===0);
  ['a','b'].forEach(side=>{
   const name=$('#sim-model-'+side).value,M=S.models[name],line=k=>xs.map((x,i)=>({x,y:M[k][i]})),band=k=>xs.map((x,i)=>({x,lo:M[k][0][i],hi:M[k][1][i]}));
   $('#sim-title-'+side).textContent=`${name} · error ${M.mae.toFixed(3)} · ${M.dBic===0?'best BIC':'ΔBIC +'+M.dBic.toFixed(0)}`;
   plot('#sim-chart-'+side,[{name:'Simulated, low sounds',color:blue,values:line('low')},{name:'Simulated, high sounds',color:orange,values:line('high')},{name:'Mouse, low sounds',color:blue,points:true,values:xs.map((x,i)=>({x,y:S.real.low[i]}))},{name:'Mouse, high sounds',color:orange,points:true,values:xs.map((x,i)=>({x,y:S.real.high[i]}))}],{xDomain:[.5,sessions+.5],yDomain:[0,1],xLabel:'Training session',yLabel:'Accuracy',unit:'session',xFormat:'d',bands:[{values:band('lowBand'),color:blue},{values:band('highBand'),color:orange}]});
  });
  const errors=Object.entries(S.models).filter(([k])=>k!=='M1'&&k!=='M2').sort((a,b)=>a[1].mae-b[1].mae);
  $('#sim-summary').textContent=`${id}: best BIC ${best} · closest curves ${errors[0][0]} (error ${errors[0][1].mae.toFixed(3)})`;
 }

 // Choice-kernel term against the PsyTrack bias
 function trackFigure(){
  const id=$('#track-mouse').value,t=data.comparison[id],series=k=>t.x.map((x,i)=>({x,y:t[k][i]}));
  $('#track-summary').textContent=`${group[id]} · r = ${fmt(t.r)} (between sessions ${fmt(t.rBetween)}, within ${fmt(t.rWithin)}) · ${t.bin}-trial bins`;
  plot('#track-chart',[{name:'Bias of A0 (no C)',color:gray,width:1.5,values:series('a0')},{name:'Choice-kernel term of A+C',color:blue,width:1.5,values:series('cterm')},{name:'PsyTrack bias',color:ink,values:series('psytrack')}],{xDomain:[0,t.n],yDomain:null,yLabel:'Logit',percent:false,vlines:t.sessions,hline:0});
 }
 function trackCorrelations(){
  strip('#track-corr-chart',[['All trials','r'],['Between sessions','rBetween'],['Within sessions','rWithin']].map(([label,k])=>({label,values:mice.map(m=>data.comparison[m][k])})),{yLabel:'Correlation with PsyTrack bias',connect:true,style:byGroup});
 }

 // Model recovery
 function recoveryFigure(){
  const R=data.recovery,models=R.models,n=models.length,el=$('#recovery-chart'),w=Math.max(260,el.clientWidth),m={l:74,t:74},size=Math.min(w-m.l-8,560),cell=size/n,h=m.t+size+34,svg=d3.select(el);
  el.style.height=h+'px';svg.selectAll('*').remove();svg.attr('viewBox',`0 0 ${w} ${h}`);
  const shade=d3.interpolateRgb('#ffffff',ink);
  R.counts.forEach((row,i)=>{const total=d3.sum(row);row.forEach((count,j)=>{const f=count/total;
   svg.append('rect').attr('x',m.l+j*cell).attr('y',m.t+i*cell).attr('width',cell).attr('height',cell).attr('fill',shade(f)).attr('stroke',grid).on('pointermove',event=>tip(event,[`Generated by ${models[i]}`,`Selected ${models[j]}: ${count} of ${total} (${(100*f).toFixed(0)}%)`])).on('pointerleave',untip);
   if(f>=.1&&cell>=24)svg.append('text').attr('x',m.l+(j+.5)*cell).attr('y',m.t+(i+.5)*cell+4).attr('text-anchor','middle').attr('font-size',10.5).attr('fill',f>.5?'#fff':ink).attr('pointer-events','none').text(f===1?'1':f.toFixed(2).slice(1));});});
  models.forEach((k,i)=>{svg.append('text').attr('x',m.l-8).attr('y',m.t+(i+.5)*cell+4).attr('text-anchor','end').attr('font-size',11.5).attr('fill',muted).text(k);svg.append('text').attr('transform',`translate(${m.l+(i+.5)*cell+4},${m.t-8}) rotate(-90)`).attr('font-size',11.5).attr('fill',muted).text(k);});
  [2,10,14].forEach(b=>{svg.append('line').attr('x1',m.l+b*cell).attr('x2',m.l+b*cell).attr('y1',m.t).attr('y2',m.t+size).attr('stroke',ink);svg.append('line').attr('y1',m.t+b*cell).attr('y2',m.t+b*cell).attr('x1',m.l).attr('x2',m.l+size).attr('stroke',ink);});
  svg.append('rect').attr('x',m.l).attr('y',m.t).attr('width',size).attr('height',size).attr('fill','none').attr('stroke',ink);
  svg.append('text').attr('x',m.l+size/2).attr('y',h-10).attr('text-anchor','middle').attr('font-size',12).attr('fill',muted).text(w<520?'Rows: generated · Columns: selected':'Rows: generating model · Columns: model with the lowest BIC');
  const policy=$('#recovery-policy').value,rate=k=>R.detection.find(d=>d.policy===policy&&d.module===k),show=k=>{const d=rate(k);return `${k} found ${(100*d.hit_rate).toFixed(0)}%, false alarms ${(100*d.false_alarm_rate).toFixed(1)}%`;};
  $('#recovery-summary').textContent=['C','F','R'].map(show).join(' · ');
 }

 options('#drift-mouse',mice,'GS029').onchange=driftFigure;
 options('#ladder-mouse',[['','None'],...mice.map(m=>[m,m])],'').onchange=ladderFigure;
 options('#sim-mouse',mice,'JC059').onchange=simFigure;
 options('#sim-model-a',data.ladder.models,'A+C').onchange=simFigure;
 options('#sim-model-b',data.ladder.models,'A0').onchange=simFigure;
 options('#track-mouse',mice,'GS029').onchange=trackFigure;
 $('#static-view').onchange=staticFigure;$('#recovery-policy').onchange=recoveryFigure;
 const draw=()=>{staticFigure();driftFigure();driftGains();ladderFigure();moduleFigure();simFigure();trackFigure();trackCorrelations();recoveryFigure();};
 window.redrawThesis=draw;draw();
})();
