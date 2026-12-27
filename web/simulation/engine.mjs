// All cell arrays are x-fastest; hard data are -1 (unknown), 0 (shale), 1 (sand).
export function createEngine(){
 function rng(seed){let a=seed>>>0;return()=>{a=(a+0x6D2B79F5)>>>0;let t=a;t=Math.imul(t^t>>>15,t|1);t^=t+Math.imul(t^t>>>7,t|61);return((t^t>>>14)>>>0)/4294967296}}
 const idx=(x,y,z,nx,ny)=>x+nx*(y+ny*z);
 function training(nx,ny,nz,style,seed=91){
  const random=rng(seed),a=new Uint8Array(nx*ny*nz),phase=random()*6.28;
  for(let z=0;z<nz;z++){
   const layer=Math.floor(z/3),amp=style==='braided'?ny*.12:ny*.18;
   for(let x=0;x<nx;x++){
    const c=ny*(.26+.23*(layer%3))+amp*Math.sin(x/nx*6.8+phase+layer*.75);
    const c2=ny*.73+amp*.6*Math.sin(x/nx*7.1+layer*.8);
    for(let y=0;y<ny;y++){
     const w=ny*(style==='sheet'?.25:.14)*(1+.22*Math.sin(x*.22+layer));
     const sand=style==='sheet'?Math.abs(y-c)<w:Math.abs(y-c)<w||(style==='braided'&&Math.abs(y-c2)<w*.8);
     a[idx(x,y,z,nx,ny)]=+(sand&&(z%7!==6));
    }
   }
  }return {a,nx,ny,nz};
 }
 function demoWells(nx,ny,nz){
  const positions=[[.14,.25],[.47,.56],[.82,.32],[.63,.82]];
  return positions.map(([u,v],i)=>({name:'FL-0'+(i+1),x:Math.round(u*(nx-1)),y:Math.round(v*(ny-1)),facies:Array.from({length:nz},(_,z)=>+((z>=Math.floor(nz*.23)+i%2&&z<Math.floor(nz*.55)+i%2)||(i%2===0&&z>=Math.floor(nz*.78))))}));
 }
 function hardData(wells,nx,ny,nz){
  const a=new Int8Array(nx*ny*nz).fill(-1);
  for(const w of wells){
   if(!Number.isInteger(w.x)||!Number.isInteger(w.y)||w.x<0||w.x>=nx||w.y<0||w.y>=ny||w.facies.length!==nz)throw Error('Invalid well geometry or incomplete cell data.');
   for(let z=0;z<nz;z++){const v=w.facies[z];if(v!==0&&v!==1&&v!==-1)throw Error('Facies must be 0, 1 or -1.');if(v<0)continue;const i=idx(w.x,w.y,z,nx,ny);if(a[i]>=0&&a[i]!==v)throw Error('Conflicting hard data at one cell.');a[i]=v}
  }return a;
 }
 function simulate(cfg,ti,hard,seed,progress=()=>{}){
  const {nx,ny,nz,candidates=40,neighbors=16,verticalWeight=1.5}=cfg,random=rng(seed),a=Int8Array.from(hard),path=[];
  const [tx,ty,tz]=[ti.nx,ti.ny,ti.nz],t=ti.a,offsets=[];
  // Axis-aligned multi-scale stencil, sorted by weighted distance. No toroidal wrapping.
  for(let dz=-3;dz<=3;dz++)for(let dy=-5;dy<=5;dy++)for(let dx=-5;dx<=5;dx++){
   if((!dx&&!dy&&!dz)||(tz===1&&dz)||dx*dx+dy*dy+dz*dz>25)continue;
   const d=Math.hypot(dx,dy,dz*1.35);offsets.push({dx,dy,dz,d,weight:(dz?verticalWeight:1)/(1+d*.24)})
  }
  offsets.sort((a,b)=>a.d-b.d);
  for(let i=0;i<a.length;i++)if(a[i]<0)path.push(i);
  for(let i=path.length-1;i>0;i--){const j=Math.floor(random()*(i+1));[path[i],path[j]]=[path[j],path[i]]}
  let loss=0,observedSand=0,observedCount=0;
  const target=t.reduce((s,v)=>s+v,0)/t.length;
  for(const v of a)if(v>=0){observedCount++;observedSand+=v}
  for(let n=0;n<path.length;n++){
   const i=path[n],x=i%nx,y=Math.floor(i/nx)%ny,z=Math.floor(i/(nx*ny)),event=[];
   for(const o of offsets){
    const X=x+o.dx,Y=y+o.dy,Z=z+o.dz;
    if(X<0||X>=nx||Y<0||Y>=ny||Z<0||Z>=nz)continue;
    const k=idx(X,Y,Z,nx,ny);if(a[k]>=0){event.push({...o,val:a[k]});if(event.length>=neighbors)break;}
   }
   // Search valid candidate centres only, avoiding edge rejection bias.
   const lo=[0,0,0],hi=[tx-1,ty-1,tz-1];
   for(const o of event){lo[0]=Math.max(lo[0],-o.dx);lo[1]=Math.max(lo[1],-o.dy);lo[2]=Math.max(lo[2],-o.dz);hi[0]=Math.min(hi[0],tx-1-o.dx);hi[1]=Math.min(hi[1],ty-1-o.dy);hi[2]=Math.min(hi[2],tz-1-o.dz)}
   if(!lo.every((v,k)=>v<=hi[k]))throw Error('Training image too small for stencil.');
   const bestBy=[Infinity,Infinity];
   for(let k=0;k<candidates;k++){
    const [X,Y,Z]=lo.map((v,j)=>v+Math.floor(random()*(hi[j]-v+1)));
    let err=0,weight=0;
    for(const o of event){weight+=o.weight;err+=(t[idx(X+o.dx,Y+o.dy,Z+o.dz,tx,ty)]!==o.val)*o.weight}
    const v=t[idx(X,Y,Z,tx,ty)],score=weight?err/weight:0;
    if(score<bestBy[v])bestBy[v]=score;
   }
   // A soft proportion prior counters finite-search minority-facies depletion.
   // The selected facies still must occur among sampled training candidates.
   const fraction=(observedSand+target*20)/(observedCount+20);
   const penalty=Math.max(-.22,Math.min(.22,(fraction-target)*1.6));
   const s0=Number.isFinite(bestBy[0])?Math.exp(-(bestBy[0]-penalty)/.045)*(1-target):0;
   const s1=Number.isFinite(bestBy[1])?Math.exp(-(bestBy[1]+penalty)/.045)*target:0;
   const best=+(random()*(s0+s1)<s1),bestLoss=bestBy[best];
   observedSand+=best;observedCount++;
   a[i]=best;loss+=bestLoss;
   if(n%1400===0)progress(n/path.length);
  }
  progress(1);return {a,meanMismatch:path.length?loss/path.length:0};
 }
 function connectivity(a,nx,ny,nz,wells){
  const labels=new Int32Array(a.length).fill(-1),sizes=[];const q=new Int32Array(a.length);let sand=0;
  for(let i=0;i<a.length;i++){
   if(!a[i])continue;sand++;if(labels[i]>=0)continue;
   const id=sizes.length;let head=0,tail=1;q[0]=i;labels[i]=id;
   while(head<tail){
    const j=q[head++],x=j%nx,y=Math.floor(j/nx)%ny,z=Math.floor(j/(nx*ny));
    for(const k of [x>0?j-1:-1,x<nx-1?j+1:-1,y>0?j-nx:-1,y<ny-1?j+nx:-1,z>0?j-nx*ny:-1,z<nz-1?j+nx*ny:-1]){
     if(k>=0&&a[k]===1&&labels[k]<0){labels[k]=id;q[tail++]=k}
    }
   }sizes.push(tail);
  }
  let largest=-1;for(let i=0;i<sizes.length;i++)if(largest<0||sizes[i]>sizes[largest])largest=i;
  const components=wells.map(w=>new Set(w.facies.flatMap((v,z)=>v===1?[labels[idx(w.x,w.y,z,nx,ny)]]:[]).filter(v=>v>=0)));
  const pairs=[];for(let i=0;i<wells.length;i++)for(let j=i+1;j<wells.length;j++)pairs.push({a:wells[i].name,b:wells[j].name,connected:[...components[i]].some(v=>components[j].has(v)),eligible:components[i].size>0&&components[j].size>0});
  return {labels,sizes,largest,sand,largestFraction:sand?sizes[largest]/sand:0,pairs};
 }
 return {rng,idx,training,demoWells,hardData,simulate,connectivity};
}
