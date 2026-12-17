const assert=require('assert'),fs=require('fs'),path=require('path');
const rubric=require('./rubric.json'),jump=require('./jump.json').data;
function assess(src,idx){
 const modes=Object.values(src),{control:c,speed:r,finish:f}=src,a=c.screen,b=r.screen;
 const events=modes.flatMap(x=>x.events),has=k=>events.some(e=>e.k===k);
 assert(modes.length===6 && modes.every(x=>!x.errors.length && x.hash===jump[2*idx].hash));
 const last=f.marks.at(-1),retry=src.retry.screen;
 const restarted=(old,reset)=>['playing','play'].includes(reset.phase)&&reset.points===0&&reset.x<100&&reset.x+50<old.x;
 let evidence={
 directions:a.walk.at(-1).x>a.start.x&&a.left.at(-1).x<a.release.at(-1).x&&a.left.at(-1).v<0,
 space:a.jump.some(x=>x.y<a.pre.y)&&a.jump.at(-1).gr,
 run:b.run.at(-1).x-b.start.x>a.walk.at(-1).x-a.start.x,
 accel:b.run[0].v>0&&b.run[0].v<b.run[1].v&&b.run[1].v<b.run[3].v,
 inertia:a.release[0].x>a.walk.at(-1).x&&a.release[0].v>0&&a.release[0].v<a.walk.at(-1).v,
 variable:jump[2*idx+1].peak>jump[2*idx].peak,
 stomp:events.some(e=>e.k==='stomp'&&e.preVy>0&&e.vy<0&&e.points>e.prior),
 block:events.some(e=>e.k.startsWith('block-')&&e.points>e.prior),
 pickup:has('pickup')||has('letter'),
 fall:events.some(e=>e.k==='fall'&&e.dead),
 power:has('powerup')&&has('extra-jump'),
 scroll:modes.some(x=>x.scroll>1),
 score:modes.some(x=>x.best>0),
 life:modes.some(x=>x.lives.some(([a,b,h])=>a>b&&h.replaceAll(/\s/g,'').includes('♥'+b))),
 goal:['win','finish'].includes(last.phase),
 retry:restarted(last,f.screen.reset)||restarted(retry.beforeR,retry.reset),
 offline:c.errors.length===0&&['play','playing'].includes(a.start.phase)&&a.walk.at(-1).x!==a.start.x,
 audio:a.audio>0,
 guide:/이동/.test(c.guide)&&/점프/.test(c.guide)
 };
 if(!idx){
  // In this build entities are cleared in initGame. Verify absence in every test, and continuous ground from spawn to goal.
  assert(modes.every(x=>x.actMax===0&&x.best===0));
  assert(c.ground[0][0]===0&&c.ground.at(-1)[1]>=last.x&&c.ground.every(([x,y],i)=>i===0||c.ground[i-1][1]===x));
 }
 assert.deepEqual(Object.keys(evidence),rubric.flatMap(g=>g[1].map(x=>x[0])));
 return evidence
}
const base=assess(require('./base.json'),0),study=assess(require('./research.json'),1);
const combined=rubric.map(([title,rows])=>({title,base:rows.filter(x=>base[x[0]]).length,study:rows.filter(x=>study[x[0]]).length,outOf:rows.length,rows:rows.map(([id,name,rule])=>({id,name,rule,base:base[id],study:study[id]}))}));
const n=key=>combined.reduce((a,b)=>a+b[key],0);
const report={base:n('base'),study:n('study'),outOf:n('outOf'),groups:combined};
assert.deepStrictEqual(report,require('./results.json'));
const internal=require('./internal.json');
let initial=0,final=0;
for(const {first,final:retest} of Object.values(internal.checks)){
 assert.deepStrictEqual(first.map(x=>x.id),retest.map(x=>x.id));
 for(const [i,item]of first.entries()){
  initial+=Number(item.ok);final+=Number(retest[i].ok);
  assert(!item.ok||retest[i].ok);
 }
}
assert(initial===18&&final===55);
assert.equal(internal.play.length,2);
for(const play of internal.play){
 assert(play.passed&&play.courses.length===3&&!play.errors.length);
 assert(play.courses.at(-1).caption.includes('9 / 9     12,400'));
}
console.table([...report.groups.map(({title,base,study,outOf})=>({title,base,study,outOf})),{title:'전체',base:report.base,study:report.study,outOf:report.outOf}]);
for(const i of [0,2]){
 let peak=v=>Math.max(...v.points);
 for(const shot of jump.slice(i,i+2))assert.strictEqual(peak(shot),shot.peak);
 console.log(jump[i].game,'long / short =',(peak(jump[i+1])/peak(jump[i])).toFixed(2));
}
console.log('Internal checks',initial,'->',final,'| two 3-course runs with 9 letters and 12,400 points');
