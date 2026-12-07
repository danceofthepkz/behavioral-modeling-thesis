'use strict';
(function contents(){
 const links=[...document.querySelectorAll('.masthead nav a')],sections=links.map(a=>document.getElementById(a.hash.slice(1)));
 let queued=false,active;
 function mark(){
  queued=false;let current=null;
  sections.forEach((section,i)=>{if(section&&section.getBoundingClientRect().top<=140)current=links[i];});
  if(current===active)return;active=current;
  links.forEach(a=>a===current?a.setAttribute('aria-current','true'):a.removeAttribute('aria-current'));
  const bar=links[0].parentElement;if(current&&bar.scrollWidth>bar.clientWidth)bar.scrollLeft=current.offsetLeft-bar.offsetLeft-18;
 }
 window.addEventListener('scroll',()=>{if(!queued){queued=true;requestAnimationFrame(mark);}},{passive:true});mark();
})();
