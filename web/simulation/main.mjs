import * as T from 'three';
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js';
import {createEngine} from './engine.mjs';
const E=createEngine(),$=id=>document.getElementById(id),fmt=v=>(v*100).toFixed(1)+'%',sand='#bd985a',shale='#70878c',colors=['#bd985a','#537e80','#cc8d52','#6578a2','#9b718d','#729665','#c8b26e'];
let cfg,ti,wells,imported=null,imageData=null,models=[],current=0,worker,mode='plan',clusterMode=false,isolateMode=false,shaleMode=false,showWells=true,playMode=false,compareTimer=null,recorder=null,geo,world,vscale=8,active=false,job=0,animationId=0,displayMode='volume',refIndex=1,refGeo,sectionMesh=null,sectionBorder=null,scanLast=-1,focusMode='pair',focusPair=0;
function settings(){const [nx,ny,nz]=$('grid').value.split(',').map(Number);const obj={nx,ny,nz,seed:Number($('seed').value),dxy:Number($('dxy').value),dz:Number($('dz').value),depth:Number($('depth').value),candidates:Number($('candidates').value),neighbors:Number($('neighbors').value),verticalWeight:Number($('vertical').value)};
 if(!Number.isInteger(obj.seed)||obj.seed<0||obj.seed>4294967295||!Number.isFinite(obj.dxy)||obj.dxy<1||obj.dxy>1000||!Number.isFinite(obj.dz)||obj.dz<.1||obj.dz>100||!Number.isFinite(obj.depth)||obj.depth<0||obj.depth>15000)throw Error('Check seed, cell dimensions and top depth.');return obj}
function draw(c,arr,w,h,prob=false){const ctx=c.getContext('2d'),tmp=document.createElement('canvas');tmp.width=w;tmp.height=h;const t=tmp.getContext('2d'),im=t.createImageData(w,h);
 for(let i=0;i<arr.length;i++){const p=i*4,v=arr[i],rgb=prob?[Math.round(238-93*v),Math.round(243-95*v),Math.round(239-163*v)]:v?[189,152,90]:[112,135,140];im.data.set([...rgb,255],p)}
 t.putImageData(im,0,0);ctx.imageSmoothingEnabled=false;ctx.clearRect(0,0,c.width,c.height);ctx.drawImage(tmp,0,0,c.width,c.height)}
function makeTI(){const kind=$('style').value;if(kind==='image'){if(!imageData)throw Error('Upload a training image first.');const {data,width,height}=imageData,a=new Uint8Array(width*height),thr=Number($('threshold').value),light=$('polarity').value==='light';for(let i=0;i<a.length;i++){const k=i*4,lum=.2126*data[k]+.7152*data[k+1]+.0722*data[k+2];a[i]=+(light?lum>=thr:lum<thr)}if(a.every(v=>v===a[0]))throw Error('Training image must contain both facies. Adjust threshold.');return {a,nx:width,ny:height,nz:1}}return E.training(76,60,24,kind)}
function preview(){try{const x=makeTI(),i=Math.floor(x.nz/2)*x.nx*x.ny;draw($('training'),x.a.slice(i,i+x.nx*x.ny),x.nx,x.ny);const n=x.a.reduce((a,b)=>a+b,0);const stats=$('tiStats');stats.replaceChildren();for(const [k,v] of [['Training grid',x.nx+' × '+x.ny+' × '+x.nz],['Sand proportion',fmt(n/x.a.length)]]){const tr=document.createElement('tr');for(const t of [k,v]){const td=document.createElement('td');td.textContent=t;tr.append(td)}stats.append(tr)}$('tiNote').textContent=x.nz===1?'Horizontal 2D training pattern; no vertical pattern matching.':'Synthetic 3D training volume; mid-layer plan slice.';$('error').textContent=''}catch(e){$('error').textContent=e.message}}
$('image').onchange=async()=>{const file=$('image').files[0];if(!file)return;try{if(file.size>12e6)throw Error('Maximum image size 12 MB.');const bm=await createImageBitmap(file),c=document.createElement('canvas');c.width=76;c.height=60;const ctx=c.getContext('2d');ctx.drawImage(bm,0,0,76,60);imageData=ctx.getImageData(0,0,76,60);bm.close();$('style').value='image';preview()}catch(e){$('error').textContent=e.message}};
for(const id of ['threshold','polarity','style'])$(id).oninput=()=>{$('thrVal').textContent=$('threshold').value;preview();pending()};
for(const [a,b] of [['candidates','cval'],['neighbors','nval'],['vertical','vval']])$(a).oninput=()=>{$(b).textContent=$(a).value;pending()};
function pending(){if(models.length)$('busy').textContent='Settings changed · generate to apply'}
for(const id of ['seed','grid','dxy','dz','depth'])$(id).onchange=pending;
function csvDownload(name,text,mime='text/csv'){const url=URL.createObjectURL(new Blob([text],{type:mime}));const a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1500)}
function wellCsv(ws){return 'Well,I,J,K,Facies\n'+ws.flatMap(w=>w.facies.flatMap((v,k)=>v<0?[]:[w.name+','+[w.x,w.y,k,v].join(',')])).join('\n')}
$('template').onclick=()=>{const c=settings();csvDownload('facieslab_well_cells.csv',wellCsv(E.demoWells(c.nx,c.ny,c.nz)))};
$('demo').onclick=()=>{imported=null;$('wellfile').value='';$('dataset').textContent='Synthetic wells · same hard data, alternative geometries';pending()};
$('wellfile').onchange=async()=>{try{const f=$('wellfile').files[0];if(!f)return;if(f.size>2e6)throw Error('CSV exceeds 2 MB.');const txt=(await f.text()).trim().replace(/^\uFEFF/,'');const rows=txt.split(/\r?\n/);if(rows.shift().replace(/\s/g,'').toLowerCase()!=='well,i,j,k,facies')throw Error('CSV header must be Well,I,J,K,Facies.');const c=settings(),map=new Map();for(const row of rows){if(!row.trim())continue;const parts=row.split(',').map(x=>x.trim());if(parts.length!==5||!parts[0]||!/^[\w .-]{1,40}$/.test(parts[0])||parts.slice(1).some(v=>v===''))throw Error('Invalid CSV row.');const [name,...vals]=parts,[x,y,z,v]=vals.map(Number);if(![x,y,z,v].every(Number.isInteger)||x<0||x>=c.nx||y<0||y>=c.ny||z<0||z>=c.nz||![0,1].includes(v))throw Error('Cell indexes or facies outside grid.');if(!map.has(name))map.set(name,{name,x,y,facies:Array(c.nz).fill(-1)});const w=map.get(name);if(w.x!==x||w.y!==y||(w.facies[z]>=0&&w.facies[z]!==v))throw Error('Conflicting well locations or facies.');w.facies[z]=v}
const ws=[...map.values()];if(ws.length<2||ws.length>16)throw Error('Import 2–16 wells.');E.hardData(ws,c.nx,c.ny,c.nz);imported={ws,dims:[c.nx,c.ny,c.nz].join(',')};$('dataset').textContent='Imported well-cell constraints · regenerate to apply';$('error').textContent='';pending()}catch(e){$('error').textContent=e.message}};
function run(){if(active)return;try{const next=settings(),train=makeTI();if(imported&&imported.dims!==[next.nx,next.ny,next.nz].join(','))throw Error('Imported cell coordinates require the original grid size. Restore demo or reimport.');let ws=imported?imported.ws:E.demoWells(next.nx,next.ny,next.nz);const hard=E.hardData(ws,next.nx,next.ny,next.nz);stopPlay();stopCompare();if(displayMode==='compare')setDisplay('volume');cfg=next;ti=train;wells=ws;models=[];current=0;focusPair=0;active=true;$('run').disabled=true;$('runDock').disabled=true;$('error').textContent='';$('busy').textContent='Simulating realization 1 / 3';$('condition').textContent='Conditioning in progress';$('progress').style.width='0%';$('dataset').textContent=imported?'Imported well cells · fixed hard data':'Synthetic wells · same hard data, alternative geometries';
const source='const E=('+createEngine.toString()+')();onmessage=e=>{const {cfg,ti,hard,wells}=e.data;try{for(let k=0;k<3;k++){const seed=(cfg.seed+k*104729)>>>0;const r=E.simulate(cfg,ti,hard,seed,p=>postMessage({progress:(k+p)/3,k}));const c=E.connectivity(r.a,cfg.nx,cfg.ny,cfg.nz,wells);postMessage({model:{...r,...c,seed},k})}postMessage({done:true})}catch(e){postMessage({error:e.message})}}';
const url=URL.createObjectURL(new Blob([source],{type:'text/javascript'}));worker=new Worker(url);URL.revokeObjectURL(url);worker.onmessage=e=>{const d=e.data;if(d.progress!==undefined){$('progress').style.width=Math.round(d.progress*100)+'%';$('busy').textContent='Simulating realization '+(d.k+1)+' / 3'}if(d.model){models.push(d.model);if(models.length===1){$('reveal').max=cfg.nz;$('reveal').value=cfg.nz;setSliceRange();fit();selectModel(0)}else renderCards()}if(d.done){if(displayMode==='compare')meshModel();updateCompareLabels();active=false;$('run').disabled=false;$('runDock').disabled=false;$('busy').textContent='3 realizations complete';$('progress').style.width='100%';worker.terminate();refreshStats();renderCards();renderSlice()}if(d.error)fail(d.error)};worker.onerror=e=>fail(e.message);worker.postMessage({cfg,ti,hard,wells})}catch(e){$('error').textContent=e.message}}
function fail(msg){active=false;$('run').disabled=false;$('runDock').disabled=false;$('busy').textContent='Simulation stopped';$('error').textContent=msg;worker?.terminate()}
$('run').onclick=run;$('runDock').onclick=run;
// WebGL scene, world coordinates scaled to grid extent. Display depth increases downwards.
const host=$('view'),scene=new T.Scene();scene.background=new T.Color('#e9edf1');scene.add(new T.HemisphereLight(0xf8fbff,0x909baa,1.85));const sun=new T.DirectionalLight(0xfff3de,2.7);sun.position.set(-8,12,8);scene.add(sun);const fill=new T.DirectionalLight(0xd8e5f6,1.0);fill.position.set(8,3,-7);scene.add(fill);
let renderer,camera,controls,cap,cutFrame,capLayer=-1,cameraMove=null,elapsed=0,lastTick=0,orbitStart=null;const clip=new T.Plane(new T.Vector3(0,1,0),0);
try{renderer=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});renderer.setPixelRatio(Math.min(devicePixelRatio,1.8));renderer.outputColorSpace=T.SRGBColorSpace;renderer.localClippingEnabled=true;renderer.toneMapping=T.ACESFilmicToneMapping;renderer.toneMappingExposure=.98;host.prepend(renderer.domElement);camera=new T.PerspectiveCamera(39,1,.02,120);controls=new OrbitControls(camera,renderer.domElement);controls.enableDamping=true;controls.dampingFactor=.1;controls.addEventListener('start',()=>{cameraMove=null;if(playMode&&$('animation').value!=='sweep')stopPlay()});controls.minDistance=3;controls.maxDistance=60;world=new T.Group();scene.add(world);geo=new T.Group();world.add(geo);refGeo=new T.Group();refGeo.visible=false;world.add(refGeo);new ResizeObserver(()=>{const w=host.clientWidth,h=host.clientHeight;if(w>0&&h>0){renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix()}}).observe(host)}catch(e){$('viewnote').textContent='WebGL unavailable. Use 2D sections and exports.'}
function scale(){return 10/Math.max(cfg.nx*cfg.dxy,cfg.ny*cfg.dxy)}
function dims(){const f=scale();return [cfg.nx*cfg.dxy*f,cfg.ny*cfg.dxy*f,cfg.nz*cfg.dz*f*vscale]}
function pos(x,y,z){const [X,Y,Z]=dims();return new T.Vector3(x/cfg.nx*X-X/2,Z/2-z/cfg.nz*Z,y/cfg.ny*Y-Y/2)}
function clearGroup(group){if(!group)return;for(const child of [...group.children]){child.traverse(o=>{o.geometry?.dispose();if(o.material){o.material.map?.dispose();o.material.dispose()}});group.remove(child)}}
function textSprite(text,scaleX=1.45){const c=document.createElement('canvas');c.width=320;c.height=64;const ctx=c.getContext('2d');ctx.fillStyle='#f8fafc';ctx.fillRect(1,5,318,54);ctx.strokeStyle='#b8c3ce';ctx.strokeRect(1,5,318,54);ctx.fillStyle='#34495c';ctx.font='600 35px Segoe UI, Arial';ctx.textAlign='center';ctx.fillText(text,160,40);const tex=new T.CanvasTexture(c);tex.colorSpace=T.SRGBColorSpace;const sprite=new T.Sprite(new T.SpriteMaterial({map:tex,depthTest:false,toneMapped:false}));sprite.scale.set(scaleX,.29,1);return sprite}
function line(a,b,color='#9da9b5'){return new T.Line(new T.BufferGeometry().setFromPoints([a,b]),new T.LineBasicMaterial({color,transparent:true,opacity:.7}))}
function baseAxes(group){const [X,Y,Z]=dims();for(let i=0;i<=4;i++){const x=-X/2+X*i/4,y=-Y/2+Y*i/4;group.add(line(new T.Vector3(x,-Z/2,-Y/2),new T.Vector3(x,-Z/2,Y/2)));group.add(line(new T.Vector3(-X/2,-Z/2,y),new T.Vector3(X/2,-Z/2,y)));if(i%2===0){const a=textSprite(Math.round(cfg.nx*cfg.dxy*i/4)+' m',1.15);a.position.set(x,-Z/2-.22,Y/2+.37);group.add(a);const b=textSprite(Math.round(cfg.ny*cfg.dxy*i/4)+' m',1.15);b.position.set(X/2+.5,-Z/2-.22,y);group.add(b)}}
 for(let i=0;i<=3;i++){const z=Z/2-Z*i/3;group.add(line(new T.Vector3(-X/2,z,-Y/2),new T.Vector3(-X/2,z,Y/2),'#a6b0bc'));const a=textSprite((cfg.depth+cfg.nz*cfg.dz*i/3).toFixed(0)+' m',1.4);a.position.set(-X/2-.75,z,Y/2+.15);group.add(a)}
 const box=new T.Box3(new T.Vector3(-X/2,-Z/2,-Y/2),new T.Vector3(X/2,Z/2,Y/2));group.add(new T.Box3Helper(box,0xa0aebb));
 const a=textSprite('Depth',1.1);a.position.set(-X/2-.75,Z/2+.32,Y/2+.15);group.add(a);
 const b=textSprite('Easting',1.2);b.position.set(0,-Z/2-.5,Y/2+.55);group.add(b);
 const c=textSprite('Northing',1.4);c.position.set(X/2+.8,-Z/2-.5,0);group.add(c)}
const faces=[{d:[-1,0,0],v:[[0,0,0],[0,1,0],[0,1,1],[0,0,1]]},{d:[1,0,0],v:[[1,0,1],[1,1,1],[1,1,0],[1,0,0]]},{d:[0,-1,0],v:[[1,0,0],[0,0,0],[0,0,1],[1,0,1]]},{d:[0,1,0],v:[[0,1,0],[1,1,0],[1,1,1],[0,1,1]]},{d:[0,0,-1],v:[[0,0,0],[1,0,0],[1,1,0],[0,1,0]]},{d:[0,0,1],v:[[0,1,1],[1,1,1],[1,0,1],[0,0,1]]}];
function meshModel(){
 if(!models.length)return;
 if(!renderer){updateCut();return}
 clearGroup(geo);cap=null;cutFrame=null;capLayer=-1;sectionMesh=null;sectionBorder=null;populate(geo,current,true);
 clearGroup(refGeo);if(displayMode==='compare'&&models.length>1){populate(refGeo,referenceIndex(),false)}
 updateCut();updateSection3D();refreshLegend();
}
function referenceIndex(){return models[refIndex]&&refIndex!==current?refIndex:models.findIndex((_,i)=>i!==current)}
function populate(group,index,clipped){baseAxes(group);const m=models[index],filter=bodyFilter(m),{nx,ny,nz}=cfg,L=nz,buf=[],col=[],sbuf=[];const shades=[1,.82,.93,.77,1.09,.73],cache=new Map();
 function color(i,f){const label=m.labels[i];const code=filter.color(label);const key=code+f;if(!cache.has(key)){const c=new T.Color(code);c.multiplyScalar(shades[f]);cache.set(key,c)}return cache.get(key)}
 for(let z=0;z<L;z++)for(let y=0;y<ny;y++)for(let x=0;x<nx;x++){const i=E.idx(x,y,z,nx,ny),isSand=m.a[i]===1;if(isSand&&!filter.visible(m.labels[i]))continue;if(!isSand&&(!shaleMode||focusMode!=='all'))continue;
  for(let f=0;f<6;f++){const face=faces[f],[dx,dy,dz]=face.d,X=x+dx,Y=y+dy,Z=z+dz;const outside=X<0||Y<0||Z<0||X>=nx||Y>=ny||Z>=L;if(!outside&&(!isSand||(m.a[E.idx(X,Y,Z,nx,ny)]===1&&filter.visible(m.labels[E.idx(X,Y,Z,nx,ny)]))))continue;const pts=face.v.map(([a,b,c])=>pos(x+a,y+b,z+c));const target=isSand?buf:sbuf;for(const j of [0,1,2,0,2,3]){target.push(...pts[j].toArray());if(isSand){const c=color(i,f),shade=.96+((i*2654435761>>>24)%9)*.01;col.push(c.r*shade,c.g*shade,c.b*shade)}}}
 }
 function add(values,colors){if(!values.length)return;const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(values,3));if(colors)g.setAttribute('color',new T.Float32BufferAttribute(colors,3));g.computeVertexNormals();const mat=new T.MeshStandardMaterial({vertexColors:!!colors,color:colors?0xffffff:0x849c9d,side:T.DoubleSide,roughness:.94,clippingPlanes:clipped?[clip]:[],transparent:!colors,opacity:colors?1:.14,depthWrite:!!colors});const mesh=new T.Mesh(g,mat);mesh.userData.volume=true;group.add(mesh)}
 add(buf,col);add(sbuf,null);
 if(showWells){for(const w of wells){const selected=focusMode!=='pair'||!filter.pair||[filter.pair.a,filter.pair.b].includes(w.name);const top=pos(w.x+.5,w.y+.5,0),bottom=pos(w.x+.5,w.y+.5,nz),g=new T.CylinderGeometry(selected?.045:.019,selected?.045:.019,top.y-bottom.y,10),p=new T.Mesh(g,new T.MeshStandardMaterial({color:selected?0x1d5e65:0x9daab5}));p.position.copy(top).add(bottom).multiplyScalar(.5);group.add(p);
 for(let z=0;z<nz;z++){if(w.facies[z]<0||!selected)continue;const pt=pos(w.x+.5,w.y+.5,z+.5);const o=new T.Mesh(new T.SphereGeometry(.066,8,7),new T.MeshStandardMaterial({color:w.facies[z]?0xffe0a0:0x385b60}));o.position.copy(pt);group.add(o)}const lbl=textSprite(w.name,1.1);lbl.position.copy(top).add(new T.Vector3(0,.35,0));group.add(lbl)}}
}
function updateCut(){
 if(!cfg||!models.length)return;
 const L=Math.max(0,Math.min(cfg.nz,Number($('reveal').value))),d=cfg.depth+L*cfg.dz;
 $('revealText').textContent=L.toFixed(1)+' / '+cfg.nz;
 $('depthTitle').textContent='MODEL DEPTH';$('cutDepth').textContent=d.toFixed(1)+' m';$('cutNote').textContent=L>=cfg.nz?'Full volume':'Reveal depth';
 if(!renderer)return;
 const [X,Y,Z]=dims(),cutY=Z/2-L/cfg.nz*Z;
 clip.constant=displayMode==='volume'?-cutY:Z/2+1;
 const inside=displayMode==='volume'&&L>0&&L<cfg.nz, layer=Math.min(cfg.nz-1,Math.floor(L));
 if(capLayer!==layer&&inside){
  if(cap){geo.remove(cap);cap.geometry.dispose();cap.material.dispose()}
  const m=models[current],filter=bodyFilter(m),buf=[],col=[],{nx,ny}=cfg,cached=new Map();
  for(let y=0;y<ny;y++)for(let x=0;x<nx;x++){
   const i=E.idx(x,y,layer,nx,ny),sandCell=m.a[i]===1;
   if(!sandCell||!filter.visible(m.labels[i]))continue;
   const code=filter.color(m.labels[i]);
   if(!cached.has(code))cached.set(code,new T.Color(code));const c=cached.get(code);
   const x0=x/nx*X-X/2,x1=(x+1)/nx*X-X/2,y0=y/ny*Y-Y/2,y1=(y+1)/ny*Y-Y/2;
   for(const [a,b] of [[x0,y0],[x1,y0],[x1,y1],[x0,y0],[x1,y1],[x0,y1]]){buf.push(a,0,b);col.push(c.r,c.g,c.b)}
  }
  const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(buf,3));g.setAttribute('color',new T.Float32BufferAttribute(col,3));g.computeVertexNormals();
  cap=new T.Mesh(g,new T.MeshStandardMaterial({vertexColors:true,side:T.DoubleSide,roughness:.88}));geo.add(cap);capLayer=layer;
 }
 if(!cutFrame){const p=[[-X/2,-Y/2],[X/2,-Y/2],[X/2,Y/2],[-X/2,Y/2],[-X/2,-Y/2]].map(([x,z])=>new T.Vector3(x,0,z));cutFrame=new T.Line(new T.BufferGeometry().setFromPoints(p),new T.LineBasicMaterial({color:0x477ca6,transparent:true,opacity:.85,depthTest:false}));cutFrame.renderOrder=5;geo.add(cutFrame)}
 if(cap){cap.visible=inside;cap.position.y=cutY+.001}
 cutFrame.visible=inside;cutFrame.position.y=cutY;
}

function viewTarget(kind){
 const [X,Y,Z]=dims(),dist=Math.max(X,Y,Z)*1.12,aspect=Math.max(.65,Math.min(1.4,(host.clientWidth/(displayMode==='compare'?2:1))/Math.max(1,host.clientHeight))),f=aspect<1?1/aspect:1;
 if(kind==='top')return new T.Vector3(0,dist*1.28*f,.01);
 if(kind==='front')return new T.Vector3(0,0,dist*1.26*f);
 if(kind==='side')return new T.Vector3(dist*1.26*f,0,0);
 return new T.Vector3(dist*.66*f,dist*.61*f,dist*.88*f);
}
function fit(){if(!renderer||!cfg)return;cameraMove=null;camera.position.copy(viewTarget($('cameraView').value));controls.target.set(0,0,0);controls.update()}
$('cameraView').onchange=()=>{if(!renderer||!cfg)return;stopPlay();cameraMove={from:camera.position.clone(),to:viewTarget($('cameraView').value),target:controls.target.clone(),start:performance.now()}};
function frame(now=performance.now()){
 requestAnimationFrame(frame);
 if(cameraMove&&renderer){let t=Math.min(1,(now-cameraMove.start)/650),e=t*t*(3-2*t);const a=new T.Spherical().setFromVector3(cameraMove.from),b=new T.Spherical().setFromVector3(cameraMove.to);let delta=b.theta-a.theta;if(delta>Math.PI)delta-=2*Math.PI;if(delta< -Math.PI)delta+=2*Math.PI;camera.position.setFromSpherical(new T.Spherical(a.radius+(b.radius-a.radius)*e,a.phi+(b.phi-a.phi)*e,a.theta+delta*e));controls.target.copy(cameraMove.target).multiplyScalar(1-e);if(t===1)cameraMove=null}
 if(playMode&&cfg){const dt=Math.min(100,Math.max(0,now-lastTick));lastTick=now;const kind=$('animation').value,duration=kind==='orbit'?14000:10000;elapsed=Math.min(1,elapsed+dt*Number($('speed').value)/duration);
  if(kind==='scan'){const k=Math.round(Number($('sliceRange').max)*elapsed);if(k!==scanLast){scanLast=k;$('sliceRange').value=k;renderSlice()}} else if(kind!=='orbit'){$('reveal').value=(cfg.nz*elapsed).toFixed(2);updateCut()}
  if(renderer&&kind!=='sweep'&&kind!=='scan'&&orbitStart){const a=orbitStart.angle+elapsed*Math.PI*2;camera.position.set(orbitStart.radius*Math.sin(a),orbitStart.height,orbitStart.radius*Math.cos(a));controls.target.set(0,0,0)}
  if(elapsed>=1){stopPlay();if(recorder?.state==='recording')setTimeout(()=>{if(recorder?.state==='recording')recorder.stop()},700)}
 }
 if(renderer){controls.update();renderFrame()}
}frame();
$('reset').onclick=()=>{stopPlay();$('cameraView').value='iso';fit()};$('exag').onchange=()=>{vscale=+($('exag').value);meshModel();fit()};$('clusters').onclick=()=>{focusMode='all';$('coverage').value='all';clusterMode=!clusterMode;$('clusters').classList.toggle('active',clusterMode);meshModel();if(renderer)$('viewnote').textContent=clusterMode?'Teal = largest connected sandstone body':'Drag to orbit · scroll to zoom';refreshLegend()};$('isolate').onclick=()=>{isolateMode=!isolateMode;focusMode=isolateMode?'largest':'all';$('coverage').value=focusMode;$('isolate').classList.toggle('active',isolateMode);meshModel()};$('shale').onclick=()=>{shaleMode=!shaleMode;$('shale').classList.toggle('active',shaleMode);meshModel()};$('wellsBtn').onclick=()=>{showWells=!showWells;$('wellsBtn').classList.toggle('active',showWells);meshModel()};
$('full').onclick=async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else await $('viewpanel').requestFullscreen()}catch{$('viewnote').textContent='Fullscreen unsupported in this frame. Open the Space directly.'}};
function stopPlay(){playMode=false;animationId++;$('play').textContent='▶ Play'}
$('reveal').oninput=()=>{stopPlay();elapsed=cfg?Number($('reveal').value)/cfg.nz:0;updateCut()};
$('animation').onchange=()=>{stopPlay();elapsed=1;if($('animation').value==='scan')setDisplay('section');else if($('animation').value!=='orbit'&&displayMode!=='volume')setDisplay('volume')};
$('play').onclick=()=>{
 if(!models.length)return;if(playMode){playMode=false;$('play').textContent='▶ Resume';return}
 const resume=$('play').textContent.includes('Resume'),kind=$('animation').value;cameraMove=null;stopCompare();
 if(!resume){if(kind==='scan'){scanLast=-1;if(displayMode!=='section')setDisplay('section');$('animation').value='scan'}elapsed=kind==='sweep'&&Number($('reveal').value)<cfg.nz?Number($('reveal').value)/cfg.nz:0;if(kind==='orbit'||kind==='scan')$('reveal').value=cfg.nz;else $('reveal').value=(elapsed*cfg.nz).toFixed(2);updateCut();
  if(renderer&&kind!=='sweep'&&kind!=='scan'){if($('cameraView').value!=='iso'){$('cameraView').value='iso';fit()}const p=camera.position.clone().sub(controls.target);orbitStart={angle:Math.atan2(p.x,p.z),radius:Math.max(5,Math.hypot(p.x,p.z)),height:Math.max(3,p.y)}}
 }
 playMode=true;lastTick=performance.now();$('play').textContent='Ⅱ Pause'
};
$('capture').onclick=()=>{if(!renderer)return;renderFrame();const a=document.createElement('a');a.href=renderer.domElement.toDataURL('image/png');a.download='FaciesLab_realization_'+(current+1)+'.png';a.click()};
$('record').onclick=()=>{if(!renderer||!models.length)return;if(recorder?.state==='recording'){recorder.stop();return}try{const stream=renderer.domElement.captureStream(25),mime=['video/mp4','video/webm;codecs=vp9','video/webm'].find(x=>MediaRecorder.isTypeSupported(x));if(!mime)throw Error('No supported video format');recorder=new MediaRecorder(stream,{mimeType:mime});const chunks=[];recorder.ondataavailable=e=>{if(e.data.size)chunks.push(e.data)};recorder.onstop=()=>{const url=URL.createObjectURL(new Blob(chunks,{type:mime}));const a=document.createElement('a');a.href=url;a.download='FaciesLab_reveal.'+(mime.includes('mp4')?'mp4':'webm');a.click();stream.getTracks().forEach(t=>t.stop());$('record').textContent='Record';setTimeout(()=>URL.revokeObjectURL(url),1000)};recorder.start();$('record').textContent='Stop';if(!playMode){$('play').textContent='▶ Play';$('reveal').value=cfg.nz;$('play').click()}}catch(e){$('modelstatus').textContent=e.message}};
function selectModel(i){if(!models[i])return;current=i;if(displayMode==='compare'&&current===refIndex)refIndex=(current+1)%models.length;updateCompareLabels();stopPlay();elapsed=1;$('reveal').value=cfg.nz;meshModel();updateCut();refreshStats();renderCards();renderSlice()}
function refreshStats(){if(!models.length)return;refreshPair();renderWellTracks();const m=models[current],hard=E.hardData(wells,cfg.nx,cfg.ny,cfg.nz);let total=0,ok=0;hard.forEach((v,i)=>{if(v>=0){total++;ok+=+(v===m.a[i])}});$('sand').textContent=fmt(m.sand/m.a.length);$('largest').textContent=fmt(m.largestFraction);$('bodies').textContent=m.sizes.length;$('honor').textContent=ok+'/'+total;$('condition').textContent=ok===total?'All observed cells honoured':'Conditioning mismatch';$('modelstatus').textContent='Realization '+(current+1)+' · '+cfg.nx+' × '+cfg.ny+' × '+cfg.nz+' cells · seed '+m.seed+' · display reveal, not geological time';
 $('pairs').replaceChildren();for(let j=0;j<m.pairs.length;j++){const p=m.pairs[j],eligible=models.filter(x=>x.pairs[j].eligible),count=eligible.filter(x=>x.pairs[j].connected).length,tr=document.createElement('tr');for(const value of [p.a+' / '+p.b,p.eligible?(p.connected?'Connected':'Separate'):'N/A',eligible.length?count+'/'+eligible.length:'N/A']){const td=document.createElement('td');td.textContent=value;if(value==='Connected')td.className='linked';if(value==='Separate')td.className='unlinked';tr.append(td)}$('pairs').append(tr)}
 $('audit').replaceChildren();for(const [k,v] of [['Grid cells',m.a.length.toLocaleString()],['Cell size',cfg.dxy+' × '+cfg.dxy+' × '+cfg.dz+' m'],['Training',ti.nz===1?'2D image':'3D synthetic'],['Mean match mismatch',fmt(m.meanMismatch)],['Hard data',ok+' / '+total],['Sand volume',(m.sand*cfg.dxy*cfg.dxy*cfg.dz).toLocaleString()+' m³']]){const tr=document.createElement('tr');for(const t of [k,v]){const td=document.createElement('td');td.textContent=t;tr.append(td)}$('audit').append(tr)}}
function renderCards(){const root=$('realcards');root.replaceChildren();models.forEach((m,i)=>{const b=document.createElement('button');b.className='realcard'+(i===current?' active':'');const c=document.createElement('canvas');c.className='mini';c.width=192;c.height=120;const z=Math.floor(cfg.nz/2),offset=z*cfg.nx*cfg.ny;draw(c,m.a.slice(offset,offset+cfg.nx*cfg.ny),cfg.nx,cfg.ny);const title=document.createElement('strong');title.textContent='Realization '+(i+1);const desc=document.createElement('span');desc.textContent=connectionText(m.pairs[focusPair]);b.append(c,title,desc);b.onclick=()=>{stopCompare();selectModel(i)};root.append(b)})}
function stopCompare(){if(compareTimer){clearInterval(compareTimer);compareTimer=null}$('compare').textContent='▶ Cycle'}
$('compare').onclick=()=>{if(models.length<2)return;if(compareTimer){stopCompare();return}$('compare').textContent='Ⅱ Pause';compareTimer=setInterval(()=>selectModel((current+1)%models.length),1600)};
function setSliceRange(){if(!cfg)return;const max=mode==='cross'?cfg.ny-1:mode==='inline'?cfg.nx-1:cfg.nz-1;$('sliceRange').max=max;$('sliceRange').value=Math.floor(max/2)}
function renderSlice(){if(!models.length)return;const {nx,ny,nz,depth,dz,dxy}=cfg,m=models[current],i=+$('sliceRange').value;let a,w,h;if(mode==='inline'){w=ny;h=nz;a=new Uint8Array(w*h);for(let z=0;z<nz;z++)for(let y=0;y<ny;y++)a[y+ny*z]=m.a[E.idx(i,y,z,nx,ny)];$('slicetext').textContent='E '+((i+.5)*dxy).toFixed(0)+' m';$('axislabel').textContent='Northing → · depth ↓';$('sliceNote').textContent='Inline at fixed easting; depth increases downwards.'}else if(mode==='cross'){w=nx;h=nz;a=new Uint8Array(w*h);for(let z=0;z<nz;z++)for(let x=0;x<nx;x++)a[x+nx*z]=m.a[E.idx(x,i,z,nx,ny)];$('slicetext').textContent='N '+((i+.5)*dxy).toFixed(0)+' m';$('axislabel').textContent='Easting → · depth ↓';$('sliceNote').textContent='Crossline at fixed northing; layer height exaggerated in view.'}else{w=nx;h=ny;const o=i*nx*ny;if(mode==='prob'){a=new Float32Array(w*h);for(const model of models)for(let j=0;j<a.length;j++)a[j]+=model.a[o+j]/models.length;$('sliceNote').textContent='Light = 0%; ochre = 100% sand frequency in '+models.length+' realizations.'}else{a=m.a.slice(o,o+nx*ny);$('sliceNote').textContent='Sand / shale at selected grid layer.'}$('axislabel').textContent='Easting → · northing ↓';$('slicetext').textContent=(depth+(i+.5)*dz).toFixed(1)+' m grid depth'}draw($('slice'),a,w,h,mode==='prob');
 if(mode!=='cross'&&mode!=='inline'){const c=$('slice'),ctx=c.getContext('2d');for(const w of wells){const x=(w.x+.5)/nx*c.width,y=(w.y+.5)/ny*c.height;ctx.fillStyle='#ffffff';ctx.strokeStyle='#17585e';ctx.lineWidth=2;ctx.beginPath();ctx.arc(x,y,4,0,Math.PI*2);ctx.fill();ctx.stroke();ctx.font='10px system-ui';ctx.fillStyle='#123f45';ctx.fillText(w.name,x+6,y-4)}}
 updateSection3D();
}
for(const [id,v] of [['plan','plan'],['cross','cross'],['inline','inline'],['prob','prob']])$(id).onclick=()=>{mode=v;for(const k of ['plan','cross','inline','prob'])$(k).classList.toggle('active',k===id);setSliceRange();renderSlice()};$('sliceRange').oninput=renderSlice;
$('download').onclick=()=>{if(!models.length)return;const m=models[current],{nx,ny,nz,dxy,dz,depth}=cfg;let rows=['I,J,K,Easting_m,Northing_m,Depth_m,Facies,Body_id'];for(let z=0;z<nz;z++)for(let y=0;y<ny;y++)for(let x=0;x<nx;x++){const i=E.idx(x,y,z,nx,ny);rows.push([x,y,z,(x+.5)*dxy,(y+.5)*dxy,depth+(z+.5)*dz,m.a[i],m.labels[i]].join(','))}csvDownload('facieslab_realization_'+(current+1)+'.csv',rows.join('\n'))};
$('report').onclick=()=>{if(!models.length)return;csvDownload('facieslab_audit.json',JSON.stringify({method:'Finite candidate categorical pattern sampling; 6-face geometric connectivity only',settings:cfg,wells,training:{dimensions:[ti.nx,ti.ny,ti.nz],facies:Array.from(ti.a)},realizations:models.map(m=>({seed:m.seed,sandFraction:m.sand/m.a.length,largestFraction:m.largestFraction,bodies:m.sizes.length,meanMismatch:m.meanMismatch,pairs:m.pairs}))},null,2),'application/json')};
function openMethod(e){e?.preventDefault();$('method').hidden=false}$('methodBtn').onclick=openMethod;$('methodLink').onclick=openMethod;$('methodClose').onclick=()=>{$('method').hidden=true};

function renderFrame(){
 if(!renderer)return;
 const w=host.clientWidth,h=host.clientHeight;if(!w||!h)return;
 if(displayMode==='compare'&&models.length>1){
  const half=Math.floor(w/2);renderer.setScissorTest(true);camera.aspect=half/h;camera.updateProjectionMatrix();
  geo.visible=true;refGeo.visible=false;renderer.setViewport(0,0,half,h);renderer.setScissor(0,0,half,h);renderer.render(scene,camera);
  geo.visible=false;refGeo.visible=true;renderer.setViewport(half,0,w-half,h);renderer.setScissor(half,0,w-half,h);renderer.render(scene,camera);
  geo.visible=true;refGeo.visible=false;renderer.setScissorTest(false);renderer.setViewport(0,0,w,h);
 }else{
  camera.aspect=w/h;camera.updateProjectionMatrix();renderer.setScissorTest(false);renderer.setViewport(0,0,w,h);geo.visible=true;refGeo.visible=false;renderer.render(scene,camera)
 }
}
function updateCompareLabels(){
 const other=referenceIndex();$('refLabel').hidden=displayMode!=='compare';$('refModel').hidden=displayMode!=='compare';$('compareOverlay').classList.toggle('hidden',displayMode!=='compare'||models.length<2);host.classList.toggle('comparing',displayMode==='compare'&&models.length>1);
 if(other>=0){refIndex=other;$('refModel').value=String(other)}
 for(const opt of $('refModel').options)opt.disabled=+opt.value===current||!models[+opt.value];
 if(models[current])$('compareA').textContent='R'+(current+1)+' · '+connectionText(models[current].pairs[focusPair]);
 if(models[other])$('compareB').textContent='R'+(other+1)+' · '+connectionText(models[other].pairs[focusPair]);
}
function setDisplay(next){
 if(next==='compare'&&models.length<2)return;
 stopPlay();stopCompare();displayMode=next;if(next==='compare'){const state=connectionText(models[current]?.pairs[focusPair]);const other=models.findIndex((m,i)=>i!==current&&connectionText(m.pairs[focusPair])!==state);if(other>=0)refIndex=other}
 for(const [id,v] of [['volumeBtn','volume'],['section3d','section'],['sideCompare','compare']])$(id).classList.toggle('active',v===next);
 $('viewportTitle').textContent=next==='compare'?'Synchronized realization comparison':next==='section'?'Geological section · cell-centred':'3D facies volume';
 $('reveal').disabled=next!=='volume';$('sectionOverlay').disabled=next==='compare';
 if(next==='section'){$('animation').value='scan';$('sectionOverlay').checked=true;showDock('right',true);selectDockTab('right','section');if(mode==='prob'||mode==='plan')$('cross').click()}
 else if(next==='compare'){$('animation').value='orbit';$('sectionOverlay').checked=false}
 else if($('animation').value==='scan'){$('animation').value='sweep';$('sectionOverlay').checked=false}if(next!=='section')selectDockTab('right','connection');$('coverage').disabled=next==='section';refreshLegend()
 if(cfg)$('reveal').value=cfg.nz;
 updateCompareLabels();meshModel();renderSlice();if(renderer&&cfg)fit();
}
function sectionData(){
 const {nx,ny,nz}=cfg,m=models[current],i=+$('sliceRange').value;
 if(mode==='cross'){const a=new Uint8Array(nx*nz);for(let z=0;z<nz;z++)for(let x=0;x<nx;x++)a[x+nx*z]=m.a[E.idx(x,i,z,nx,ny)];return {a,w:nx,h:nz,v:[pos(0,i+.5,0),pos(nx,i+.5,0),pos(nx,i+.5,nz),pos(0,i+.5,nz)]}}
 if(mode==='inline'){const a=new Uint8Array(ny*nz);for(let z=0;z<nz;z++)for(let y=0;y<ny;y++)a[y+ny*z]=m.a[E.idx(i,y,z,nx,ny)];return {a,w:ny,h:nz,v:[pos(i+.5,0,0),pos(i+.5,ny,0),pos(i+.5,ny,nz),pos(i+.5,0,nz)]}}
 const a=mode==='prob'?new Float32Array(nx*ny):m.a.slice(i*nx*ny,(i+1)*nx*ny);
 if(mode==='prob')for(const model of models)for(let j=0;j<a.length;j++)a[j]+=model.a[i*nx*ny+j]/models.length;
 return {a,w:nx,h:ny,v:[pos(0,0,i+.5),pos(nx,0,i+.5),pos(nx,ny,i+.5),pos(0,ny,i+.5)]};
}
function renderWellTracks(){
 const root=$('wellTracks');root.replaceChildren();
 for(const w of wells){const el=document.createElement('div');el.className='welltrack';const c=document.createElement('canvas');c.width=10;c.height=cfg.nz;const ctx=c.getContext('2d');for(let z=0;z<cfg.nz;z++){ctx.fillStyle=w.facies[z]<0?'#e0e5e9':w.facies[z]===1?sand:shale;ctx.fillRect(0,z,10,1)}const lab=document.createElement('span');lab.textContent=w.name;el.append(lab,c);root.append(el)}
}
function updateSection3D(){
 if(displayMode==='section'&&cfg&&models.length){$('depthTitle').textContent='SECTION POSITION';$('cutDepth').textContent=$('slicetext').textContent;$('cutNote').textContent=mode==='inline'?'Inline':mode==='cross'?'Crossline':'Plan layer'}
 if(!renderer||!cfg||!models.length||!geo)return;
 for(const o of [sectionMesh,sectionBorder])if(o){geo.remove(o);o.geometry.dispose();o.material.map?.dispose();o.material.dispose()}sectionMesh=null;sectionBorder=null;
 for(const child of geo.children)if(child.userData.volume)child.visible=displayMode!=='section';
 if(displayMode==='compare'||(! $('sectionOverlay').checked&&displayMode!=='section'))return;
 const {a,w,h,v}=sectionData(),c=document.createElement('canvas');c.width=w;c.height=h;draw(c,a,w,h,mode==='prob');
 const tex=new T.CanvasTexture(c);tex.colorSpace=T.SRGBColorSpace;tex.magFilter=T.NearestFilter;tex.minFilter=T.NearestFilter;
 const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(v.flatMap(x=>x.toArray()),3));g.setAttribute('uv',new T.Float32BufferAttribute([0,1,1,1,1,0,0,0],2));g.setIndex([0,1,2,0,2,3]);g.computeVertexNormals();
 sectionMesh=new T.Mesh(g,new T.MeshBasicMaterial({map:tex,side:T.DoubleSide,transparent:displayMode==='volume',opacity:displayMode==='volume'?.90:1,toneMapped:false}));geo.add(sectionMesh);
 sectionBorder=new T.LineLoop(new T.BufferGeometry().setFromPoints(v),new T.LineBasicMaterial({color:0x37678a,depthTest:false,transparent:true,opacity:.9}));sectionBorder.renderOrder=7;geo.add(sectionBorder);
}
const tabs={left:[['training','trainingTab','trainingPage'],['grid','gridTab','gridPage'],['pattern','patternTab','patternPage']],right:[['section','sectionTab','sectionPage'],['connection','connectionTab','connectionPage'],['audit','auditTab','auditPage']]};
function selectDockTab(side,key){for(const [k,button,page] of tabs[side]){$(button).classList.toggle('active',k===key);$(page).hidden=k!==key}}
for(const side of ['left','right'])for(const [key,id] of tabs[side])$(id).onclick=()=>selectDockTab(side,key);
function showDock(side,visible){$('layout').classList.toggle(side+'closed',!visible);$(side+'Toggle').classList.toggle('active',visible);if(side==='left')$('setupMain').classList.toggle('active',visible)}
for(const side of ['left','right']){$(side+'Toggle').onclick=()=>showDock(side,$('layout').classList.contains(side+'closed'));$(side+'Close').onclick=()=>showDock(side,false)}
$('volumeBtn').onclick=()=>setDisplay('volume');$('section3d').onclick=()=>setDisplay('section');$('sideCompare').onclick=()=>setDisplay('compare');
$('refModel').onchange=()=>{refIndex=+$('refModel').value;updateCompareLabels();meshModel()};
$('sectionOverlay').onchange=()=>{if(displayMode==='section'&&!$('sectionOverlay').checked)setDisplay('volume');else updateSection3D()};
$('workspaceFull').onclick=async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else await $('app').requestFullscreen()}catch{$('viewnote').textContent='Workspace fullscreen unavailable in this frame'}};

function connectionText(p){return !p||!p.eligible?'Not evaluable':p.connected?'Connected':'Separate'}
function bodyFilter(m){
 const pair=m.pairs[focusPair],components=name=>{const w=wells.find(w=>w.name===name);return new Set(w?w.facies.flatMap((v,k)=>v===1?[m.labels[E.idx(w.x,w.y,k,cfg.nx,cfg.ny)]]:[]).filter(x=>x>=0):[])};
 const A=components(pair?.a),B=components(pair?.b),shared=new Set([...A].filter(x=>B.has(x))),visible=focusMode==='pair'?(shared.size?shared:new Set([...A,...B])):null;
 return {pair,A,B,shared,visible:label=>focusMode==='largest'?label===m.largest:focusMode==='pair'?visible.has(label):true,color:label=>focusMode==='pair'&&shared.size===0&&B.has(label)&&!A.has(label)?'#557b9e':focusMode==='all'&&clusterMode?(label===m.largest?'#167776':colors[(label+1)%colors.length]):sand}
}
function refreshLegend(){
 if(!models[current])return;
 const f=bodyFilter(models[current]),p=f.pair;
 const label=displayMode==='section'?'Sandstone':focusMode==='largest'?'Largest sand body':focusMode==='all'?(clusterMode?'Connected-body colours':'All sandstone'):f.shared.size?'Shared sandstone body':p?p.a+' sandstone':'Well sandstone';
 const sw=document.createElement('i');sw.className='sw';sw.style.background='#bd985a';const text=document.createElement('span');text.textContent=label;$('legendSand').replaceChildren(sw,text);
 // Labels come from validated well names (letters, digits, spaces, dot, dash).
 const showB=displayMode!=='section'&&focusMode==='pair'&&(!f.shared.size||displayMode==='compare');
 $('legendB').hidden=!showB;if(showB){const sw=document.createElement('i');sw.className='sw';sw.style.background='#557b9e';const text=document.createElement('span');text.textContent=(p?.b||'Second well')+' sandstone if separate';$('legendB').replaceChildren(sw,text)}
}
function refreshPair(){
 const m=models[current];if(!m)return;
 if(Number($('wellPair').value)!==focusPair||$('wellPair').options.length!==m.pairs.length){
  $('wellPair').replaceChildren();m.pairs.forEach((p,i)=>{const o=document.createElement('option');o.value=i;o.textContent=p.a+' / '+p.b;$('wellPair').append(o)});$('wellPair').value=focusPair;
 }
 const p=m.pairs[focusPair],f=bodyFilter(m),status=connectionText(p);
 $('pairHeadline').textContent=status;$('pairSummary').className='pairsummary '+(status==='Connected'?'':status==='Separate'?'separate':'unknown');
 $('pairExplain').textContent=status==='Connected'?p.a+' and '+p.b+' intersect '+f.shared.size+' common sandstone '+(f.shared.size===1?'body.':'bodies.')+(focusMode==='pair'?' Only shared bodies are displayed.':''):status==='Separate'?'The wells intersect separate sandstone bodies in this model.'+(focusMode==='pair'?' Gold and blue identify the two well-associated groups.':''):'One or both wells lack observed sandstone; connectivity cannot be evaluated.';
 const eligible=models.filter(x=>x.pairs[focusPair]?.eligible),count=eligible.filter(x=>x.pairs[focusPair].connected).length;
 $('pairFrequency').textContent=eligible.length?count+' of '+eligible.length+' models show a connection.':'No evaluable models.';
 const root=$('scenarioList');root.replaceChildren();models.forEach((x,i)=>{const b=document.createElement('button'),name=document.createElement('span'),result=document.createElement('b');const t=connectionText(x.pairs[focusPair]);b.className='scenario'+(i===current?' active':'');name.textContent='Model '+(i+1);result.textContent=t;result.className=t==='Connected'?'linked':t==='Separate'?'unlinked':'';b.append(name,result);b.onclick=()=>{stopCompare();selectModel(i)};root.append(b)});
 refreshLegend()
}
$('wellPair').onchange=()=>{focusPair=Number($('wellPair').value);stopPlay();refreshPair();updateCompareLabels();renderCards();meshModel()};
$('coverage').onchange=()=>{focusMode=$('coverage').value;clusterMode=false;isolateMode=focusMode==='largest';$('clusters').classList.remove?.('active');$('isolate').classList.toggle('active',isolateMode);meshModel();refreshPair()};
$('setupMain').onclick=()=>showDock('left',$('layout').classList.contains('leftclosed'));
$('advancedMain').onclick=()=>{const shown=$('ribbon').classList.contains('open');$('ribbon').classList.toggle('open',!shown);$('advancedMain').classList.toggle('active',!shown)};
preview();run();
