"""Interactive anatomical 3D brain reference for NeuroView.

The brain is generated procedurally in the browser (no remote GLB / atlas download):

* Two cerebral hemispheres with gyri and sulci, a flat medial wall and interhemispheric
  fissure, the lateral (Sylvian) fissure, and a central-sulcus group. Frontal lobe and
  temporal lobes are real regions of the cortical surface and are highlighted on it.
* Cerebellum with folia, and a brainstem (midbrain / pons / medulla).
* Interior structures: lateral ventricles, hippocampi, caudate / putamen / globus pallidus,
  substantia nigra and thalamus. Lower the "Cortex" slider to see them. When any of these has
  a non-zero heatmap overlap the viewer opens with a translucent cortex.

Coordinate system (anatomical): +x = patient's LEFT, +y = superior, +z = anterior.
Region positions are approximate overlays, not patient-specific 3D localization.
"""
import json
import html
from pathlib import Path

# (x, y, z, rx, ry, rz) approximate region centroids / extents in viewer units.
# Used for documentation and as the fallback marker position for regions without a dedicated mesh.
REGION_POSITIONS = {
    "Left Hippocampus": (0.55, -0.25, -0.30, 0.12, 0.12, 0.45),
    "Right Hippocampus": (-0.55, -0.25, -0.30, 0.12, 0.12, 0.45),
    "Left Temporal Lobe": (0.90, -0.45, -0.15, 0.35, 0.28, 0.75),
    "Right Temporal Lobe": (-0.90, -0.45, -0.15, 0.35, 0.28, 0.75),
    "Lateral Ventricles": (0.0, 0.28, -0.10, 0.35, 0.15, 0.70),
    "Frontal Lobe": (0.0, 0.30, 0.95, 0.90, 0.60, 0.55),
    "Basal Ganglia / Substantia Nigra": (0.0, 0.05, 0.20, 0.55, 0.25, 0.30),
}
REGION_INFO = {
    "Left Hippocampus": "Memory formation and spatial navigation.",
    "Right Hippocampus": "Memory formation and spatial navigation.",
    "Left Temporal Lobe": "Auditory processing, language comprehension, and semantic memory.",
    "Right Temporal Lobe": "Auditory and visual memory functions.",
    "Lateral Ventricles": "Cerebrospinal-fluid-filled cavities within the brain.",
    "Frontal Lobe": "Executive function, planning, decision-making, and behavior.",
    "Basal Ganglia / Substantia Nigra": "Movement regulation; the substantia nigra is involved in dopamine pathways.",
}
DEFAULT_NOTE = "Approximate overlap with a 2D Grad-CAM heatmap. This is not anatomical registration or proof of pathology."

_HTML = r'''<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
html,body{margin:0;background:#0b1220;color:#eaf0ff;font:14px system-ui,Arial;overflow:hidden}
#wrap{height:620px;width:100%;position:relative;overflow:hidden;background:radial-gradient(ellipse at 50% 40%,#182a43,#0b1220 72%)}
#brain{width:100%;height:100%;display:block;touch-action:none}
#head{position:absolute;left:14px;top:12px;padding:10px 13px;border:1px solid #344766;border-radius:12px;background:#101d31ef;max-width:55%;}
#head strong{display:block;color:#9de9df;font-size:14px;margin-bottom:3px}#head span{color:#b9c8df;font-size:12px}
#panel{display:none;position:absolute;right:12px;top:12px;width:min(270px,40%);max-height:58%;overflow:auto;padding:13px;border-radius:13px;border:1px solid #49658a;background:#101d31f2;box-shadow:0 12px 35px #0008}
#panel h3{margin:0 0 8px;color:#9de9df;font-size:15px}#panel p{color:#d4deef;line-height:1.45;margin:6px 0;font-size:12px}
#bar{position:absolute;left:12px;right:12px;bottom:10px;display:flex;justify-content:space-between;align-items:flex-end;gap:8px;flex-wrap:wrap;pointer-events:none}
#bar>div{pointer-events:auto}
#legend,#ctrl{padding:8px 10px;border-radius:10px;background:#101d31df;color:#b9c8df;font-size:11px;line-height:1.55}
#legend i{display:inline-block;width:9px;height:9px;border-radius:50%;margin:0 4px 0 9px;vertical-align:-1px}#legend i:first-of-type{margin-left:6px}
#views{display:flex;flex-wrap:wrap;gap:4px}
#views button{background:#1c2e4a;border:1px solid #344766;color:#cfe0ff;border-radius:7px;padding:3px 8px;font-size:11px;cursor:pointer}
#views button:hover{background:#26406a}
#ctrl label{display:flex;align-items:center;gap:8px;margin-top:7px}
#ctrl input{width:120px;accent-color:#9de9df}
#loading{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;color:#9fb4d4;font-size:13px;pointer-events:none}
#fallback{display:none;padding:24px;color:#f0f4ff;line-height:1.5}
</style>
<script type="importmap">{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js","three/addons/":"https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"}}</script>
</head><body><div id="wrap">
<div id="head"><strong>__DISEASE__</strong><span>__SUBTYPE__ · anatomical reference model</span></div>
<div id="panel"></div>
<div id="loading">Building cortex model…</div>
<div id="bar">
 <div id="legend"><b>Overlap</b><i style="background:#ff5964"></i>≥50%<i style="background:#ffae57"></i>20–50%<i style="background:#ffdf65"></i>&lt;20%<i style="background:#64809c"></i>none<br>Drag to rotate · Scroll to zoom · Tap a region for notes</div>
 <div id="ctrl">
  <div id="views"><button data-v="left">Left</button><button data-v="right">Right</button><button data-v="top">Top</button><button data-v="front">Front</button><button data-v="back">Back</button><button data-v="base">Base</button><button data-spin="1" style="opacity:.6">Spin</button></div>
  <label>Cortex <input id="op" type="range" min="10" max="100" value="100"></label>
 </div>
</div>
<canvas id="brain"></canvas></div>
<div id="fallback">The interactive 3D viewer could not start. Check internet access to the Three.js CDN and browser WebGL support. The MRI and model outputs are still available in other sections.</div>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
const data=__DATA__;
// <<GEOM-START>>
const clamp=(x,a,b)=>x<a?a:x>b?b:x;
const lerp=(a,b,t)=>a+(b-a)*t;
const gauss=(x,w)=>Math.exp(-(x/w)*(x/w));
const smoothstep=(e0,e1,x)=>{const t=clamp((x-e0)/(e1-e0),0,1);return t*t*(3-2*t);};
function mulberry32(a){return function(){a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;};}
function makeNoise(seed){
  const rnd=mulberry32(seed),perm=[];for(let i=0;i<256;i++)perm.push(i);
  for(let i=255;i>0;i--){const j=Math.floor(rnd()*(i+1));const t=perm[i];perm[i]=perm[j];perm[j]=t;}
  const p=new Uint8Array(512);for(let i=0;i<512;i++)p[i]=perm[i&255];
  const fade=t=>t*t*t*(t*(t*6-15)+10);
  const grad=(h,x,y,z)=>{h&=15;const u=h<8?x:y,v=h<4?y:(h===12||h===14?x:z);return((h&1)?-u:u)+((h&2)?-v:v);};
  return function(x,y,z){
    const X=Math.floor(x),Y=Math.floor(y),Z=Math.floor(z);x-=X;y-=Y;z-=Z;
    const xi=X&255,yi=Y&255,zi=Z&255,u=fade(x),v=fade(y),w=fade(z);
    const A=p[xi]+yi,AA=p[A]+zi,AB=p[A+1]+zi,B=p[xi+1]+yi,BA=p[B]+zi,BB=p[B+1]+zi;
    return lerp(
      lerp(lerp(grad(p[AA],x,y,z),grad(p[BA],x-1,y,z),u),lerp(grad(p[AB],x,y-1,z),grad(p[BB],x-1,y-1,z),u),v),
      lerp(lerp(grad(p[AA+1],x,y,z-1),grad(p[BA+1],x-1,y,z-1),u),lerp(grad(p[AB+1],x,y-1,z-1),grad(p[BB+1],x-1,y-1,z-1),u),v),w);
  };
}
// Coordinate system: +x = patient's LEFT, +y = superior, +z = anterior (frontal pole at +z).
// Welded cube-sphere: uniform vertex density, no pole pinching, shared indices.
function cubeSphere(N){
  const pos=[],idx=[],map=new Map(),M=N+1;
  const w=t=>Math.tan((t/N*2-1)*Math.PI/4);
  const vid=(a,b,c)=>{const k=(a*M+b)*M+c;let id=map.get(k);
    if(id===undefined){id=pos.length/3;map.set(k,id);const x=w(a),y=w(b),z=w(c),l=Math.hypot(x,y,z);pos.push(x/l,y/l,z/l);}
    return id;};
  for(let axis=0;axis<3;axis++)for(const s of [0,N])for(let i=0;i<N;i++)for(let j=0;j<N;j++){
    const c=(ii,jj)=>{const q=[0,0,0];q[axis]=s;q[(axis+1)%3]=ii;q[(axis+2)%3]=jj;return vid(q[0],q[1],q[2]);};
    const a=c(i,j),b=c(i+1,j),d=c(i+1,j+1),e=c(i,j+1);idx.push(a,b,d,a,d,e);
  }
  for(let t=0;t<idx.length;t+=3){
    const a=idx[t]*3,b=idx[t+1]*3,c=idx[t+2]*3;
    const ux=pos[b]-pos[a],uy=pos[b+1]-pos[a+1],uz=pos[b+2]-pos[a+2],vx=pos[c]-pos[a],vy=pos[c+1]-pos[a+1],vz=pos[c+2]-pos[a+2];
    const nx=uy*vz-uz*vy,ny=uz*vx-ux*vz,nz=ux*vy-uy*vx;
    if(nx*(pos[a]+pos[b]+pos[c])+ny*(pos[a+1]+pos[b+1]+pos[c+1])+nz*(pos[a+2]+pos[b+2]+pos[c+2])<0){const q=idx[t+1];idx[t+1]=idx[t+2];idx[t+2]=q;}
  }
  return {pos:Float32Array.from(pos),idx:Uint32Array.from(idx)};
}
function computeNormals(pos,idx){
  const n=new Float32Array(pos.length);
  for(let t=0;t<idx.length;t+=3){
    const a=idx[t]*3,b=idx[t+1]*3,c=idx[t+2]*3;
    const ux=pos[b]-pos[a],uy=pos[b+1]-pos[a+1],uz=pos[b+2]-pos[a+2],vx=pos[c]-pos[a],vy=pos[c+1]-pos[a+1],vz=pos[c+2]-pos[a+2];
    const nx=uy*vz-uz*vy,ny=uz*vx-ux*vz,nz=ux*vy-uy*vx;
    for(const k of [a,b,c]){n[k]+=nx;n[k+1]+=ny;n[k+2]+=nz;}
  }
  for(let i=0;i<n.length;i+=3){const l=Math.hypot(n[i],n[i+1],n[i+2])||1;n[i]/=l;n[i+1]/=l;n[i+2]/=l;}
  return n;
}
const s2l=c=>c<=0.04045?c/12.92:Math.pow((c+0.055)/1.055,2.4);
const hexLin=h=>[s2l(((h>>16)&255)/255),s2l(((h>>8)&255)/255),s2l((h&255)/255)];

// ---- Anatomical landmark lines shared by the mesh builder, region masks and click-picking ----
const LM=makeNoise(777);
// Lateral (Sylvian) fissure: runs from the orbital surface up and back; separates frontal/parietal from temporal.
const sylY=(ax,z)=>-0.30+(0.75-z)*0.30+0.16*smoothstep(-0.1,-0.95,z)+0.07*LM(z*2.2+1.7,ax*1.5,4.2);
// Signed distance to the central sulcus (positive = anterior = frontal side).
const csS=(ax,y,z)=>z-(-0.17+0.30*(0.92-y)+0.22*ax)+0.13*LM(ax*3.0+50.3,y*3.0,z*3.0)+0.04*LM(ax*7.0+3.3,y*7.0,z*7.0);
function temporalMask(ax,y,z){return smoothstep(0.05,-0.05,y-sylY(ax,z))*smoothstep(0.88,0.70,z)*smoothstep(-1.18,-0.95,z);}
function frontalMask(ax,y,z){return smoothstep(-0.05,0.05,csS(ax,y,z))*(1-temporalMask(ax,y,z));}
function classifyCortex(x,y,z){
  const ax=Math.abs(x);
  if(temporalMask(ax,y,z)>0.5)return x>0?'Left Temporal Lobe':'Right Temporal Lobe';
  if(frontalMask(ax,y,z)>0.5)return 'Frontal Lobe';
  return null;
}

// Pass 1: smooth overall cerebral hemisphere shape (local coords, x>=0 is lateral).
const CX=0.50,RX=0.76,CY=0.10,RY=0.85,RZ=1.55,MX=0.022;
const smax=(a,b,k)=>0.5*(a+b+Math.sqrt((a-b)*(a-b)+k*k));   // soft clamp -> rounded edge on the flat medial wall
function shapePoint(d,out){
  const n=Math.pow(Math.abs(d[0])**2.7+Math.abs(d[1])**2.4+Math.abs(d[2])**2.4,1/2.5);   // superball: domed, flat medial wall
  let x=CX+RX*d[0]/n,y=CY+RY*d[1]/n,z=RZ*d[2]/n;
  const fx=1-0.20*smoothstep(0.2,1.55,z)-0.18*smoothstep(-0.55,-1.55,z);          // narrower frontal & occipital poles
  x=MX+(smax(x,MX,0.16)-MX)*fx;
  const hs=1-0.22*smoothstep(0.0,1.55,z)-0.28*smoothstep(-0.35,-1.55,z);          // lower poles
  y=-0.2+(y+0.2)*hs;
  const lift=0.26*smoothstep(0.25,0.95,z)+0.30*smoothstep(-0.45,-1.15,z)+0.30*(1-smoothstep(0.05,0.7,x));
  y+=lift*smoothstep(0.35,-0.75,y);                                                // orbital/occipital/medial base rises; temporal lobe hangs lowest
  const bump=Math.exp(-(((z+0.15)/0.75)**2+((y+0.4)/0.32)**2));
  x+=0.07*bump*smoothstep(0.4,1.0,x);
  out[0]=x;out[1]=y;out[2]=z;
}
const GYRUS=hexLin(0xe0b0a6),SULCUS=hexLin(0x6a3640);
const gv=(n,w)=>{const t=Math.min(1,Math.abs(n)/w);const u=1-t;return 1-u*u;};   // 0 in the groove -> 1 on the crest
const fo=new Float32Array(2);
// Pass 2: sulci & gyri. Writes [displacement along normal, shade 0..1] into fo.
function foldField(ax,y,z,side,noise){
  const ox=side>0?0.37:23.71,oy=side>0?0.11:11.43,oz=side>0?0.53:5.89;
  const dd=y-sylY(ax,z);
  const lat=smoothstep(0.45,0.85,ax),zr=smoothstep(-0.95,-0.7,z)*(1-smoothstep(0.62,0.8,z));
  const gs=gauss(dd,0.05)*lat*zr,gs2=gauss(dd,0.13)*lat*zr;
  const s=csS(ax,y,z),above=smoothstep(0.05,0.18,dd),wcs=smoothstep(0.12,0.30,ax)*above;
  let gc=0,dc=0;
  const g0=gauss(s,0.03),g1=gauss(s-0.30,0.035),g2=gauss(s+0.30,0.035);
  const brk=smoothstep(-0.15,0.35,LM(ax*3.1+20,y*3.1,z*3.1+8));   // pre/post-central sulci are patchy, not continuous
  gc=Math.max(g0,0.5*g1*brk,0.5*g2*brk)*wcs;dc=(0.09*g0+0.035*g1*brk+0.035*g2*brk)*wcs;
  const tw=smoothstep(0.02,-0.12,dd)*lat;                          // temporal gyri run front-to-back
  const fz=1-0.42*tw,wm=smoothstep(0.03,0.35,ax);
  const w1=noise(ax*1.3+ox,y*1.3+oy,z*1.3+oz+3.1),w2=noise(ax*1.3+ox+7.7,y*1.3+oy+2.3,z*1.3+oz),w3=noise(ax*1.3+ox+1.9,y*1.3+oy+8.1,z*1.3+oz+5.5);
  const qx=ax+0.30*w1,qy=y+0.30*w2,qz=z+0.30*w3;
  const n1=noise(qx*2.7+ox,qy*2.7+oy,qz*2.7*fz+oz);
  const n2=noise(qx*5.6+ox+31.7,qy*5.6+oy+4.3,qz*5.6*fz+oz+11.9);
  const n3=noise(ax*15+ox,y*15+oy,z*15+oz);
  const bk=0.30+0.70*smoothstep(-0.22,0.12,noise(ax*1.7+ox+40,y*1.7+oy,z*1.7+oz+9));   // interrupt grooves -> no closed 'eye' loops
  const p1=1-(1-gv(n1*1.5,0.16))*bk,p2=gv(n2*1.5,0.20);
  const disp=(0.040-0.090*(1-p1)-0.030*(1-p2)*(0.5+0.5*p1)+0.006*n3)*wm-0.11*gs-0.04*gs2-dc;
  const sh=(0.30+0.70*Math.pow(p1,0.7))*(0.72+0.28*p2)*(1-0.85*gs)*(1-0.75*gc);
  fo[0]=disp;fo[1]=clamp(sh,0,1);
}
function buildHemisphere(side,N){           // side +1 = left hemisphere (+x), -1 = right
  const noise=makeNoise(side>0?1337:4242);
  const base=cubeSphere(N),nv=base.pos.length/3,idx=base.idx;
  const P=new Float32Array(nv*3),q=[0,0,0],d=[0,0,0];
  for(let i=0;i<nv;i++){d[0]=base.pos[i*3];d[1]=base.pos[i*3+1];d[2]=base.pos[i*3+2];shapePoint(d,q);P[i*3]=q[0];P[i*3+1]=q[1];P[i*3+2]=q[2];}
  const Nr=computeNormals(P,idx);
  const out=new Float32Array(nv*3),col=new Float32Array(nv*3),shade=new Float32Array(nv),mF=new Float32Array(nv),mT=new Float32Array(nv);
  for(let i=0;i<nv;i++){
    const ax=P[i*3],y=P[i*3+1],z=P[i*3+2];
    foldField(ax,y,z,side,noise);
    const disp=fo[0],sh=fo[1];
    out[i*3]=side*(ax+Nr[i*3]*disp);out[i*3+1]=y+Nr[i*3+1]*disp;out[i*3+2]=z+Nr[i*3+2]*disp;
    shade[i]=sh;mF[i]=frontalMask(ax,y,z);mT[i]=temporalMask(ax,y,z);
    const v=1+0.07*noise(ax*1.6+9,y*1.6,z*1.6+4),t=Math.pow(sh,1.15);
    for(let k=0;k<3;k++)col[i*3+k]=lerp(SULCUS[k],GYRUS[k],t)*v;
  }
  if(side<0)for(let t=0;t<idx.length;t+=3){const q2=idx[t+1];idx[t+1]=idx[t+2];idx[t+2]=q2;}   // mirrored mesh: restore outward winding
  return {pos:out,idx,nrm:computeNormals(out,idx),col,shade,mF,mT,side};
}
const CB_SULCUS=hexLin(0x6f423f),CB_GYRUS=hexLin(0xc99a88);
function buildCerebellum(N){
  const noise=makeNoise(909),base=cubeSphere(N),nv=base.pos.length/3,idx=base.idx;
  const P=new Float32Array(nv*3);
  for(let i=0;i<nv;i++){
    const dx=base.pos[i*3],dy=base.pos[i*3+1],dz=base.pos[i*3+2];
    const n=Math.pow(Math.abs(dx)**2.4+Math.abs(dy)**2.4+Math.abs(dz)**2.4,1/2.4);
    let x=0.80*dx/n,y=-0.70+0.33*dy/n,z=-1.06+0.46*dz/n;
    y+=0.10*smoothstep(0.55,1.0,Math.abs(x)/0.80)*smoothstep(-0.2,-0.6,dy);       // lateral lobes tuck upward
    P[i*3]=x;P[i*3+1]=y;P[i*3+2]=z;
  }
  const Nr=computeNormals(P,idx),out=new Float32Array(nv*3),col=new Float32Array(nv*3);
  for(let i=0;i<nv;i++){
    const x=P[i*3],y=P[i*3+1],z=P[i*3+2];
    const ph=y*135+5.0*noise(x*1.6+5,y*1.1,z*1.6)+1.2*noise(x*6,y*3,z*6),r=0.5+0.5*Math.sin(ph),prof=Math.pow(r,0.55);
    const nb=noise(x*3.2+9,y*3.2,z*3.2+2),pb=gv(nb*1.5,0.16);
    const vermis=gauss(x,0.07)*smoothstep(-0.95,-1.3,z);
    const disp=-0.011*(1-prof)-0.03*(1-pb)-0.06*vermis;
    out[i*3]=x+Nr[i*3]*disp;out[i*3+1]=y+Nr[i*3+1]*disp;out[i*3+2]=z+Nr[i*3+2]*disp;
    const sh=(0.35+0.65*prof)*(0.7+0.3*pb)*(1-0.6*vermis);
    for(let k=0;k<3;k++)col[i*3+k]=lerp(CB_SULCUS[k],CB_GYRUS[k],sh);
  }
  return {pos:out,idx,nrm:computeNormals(out,idx),col};
}
// <<GEOM-END>>

const wrap=document.getElementById('wrap'),canvas=document.getElementById('brain'),panel=document.getElementById('panel'),loading=document.getElementById('loading');
const esc=s=>String(s==null?'':s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
const pctMap={};(data.overlaps||[]).forEach(r=>{const k=String(r.region).trim().toLowerCase();pctMap[k]=Math.max(pctMap[k]||0,Number(r.overlap_pct)||0);});
const pctOf=n=>pctMap[String(n).trim().toLowerCase()]||0;
const heatHex=v=>v>=50?0xff5964:v>=20?0xffae57:v>0?0xffdf65:0x64809c;
const anyDeepHit=['Left Hippocampus','Right Hippocampus','Lateral Ventricles','Basal Ganglia / Substantia Nigra'].some(n=>pctOf(n)>0);
function fail(err){console.error('3D viewer startup error:',err);wrap.style.display='none';document.getElementById('fallback').style.display='block';}

// ---- Interior anatomy (left-hemisphere coordinates; mirrored for the right). Same space as the cortex mesh. ----
const DEEP={
  ventricle:{pts:[[0.10,0.20,0.80],[0.13,0.30,0.50],[0.17,0.38,0.15],[0.23,0.40,-0.25],[0.32,0.33,-0.62],[0.50,0.14,-0.68],[0.65,-0.15,-0.42],[0.72,-0.32,-0.08],[0.72,-0.40,0.20]],r:[0.045,0.055,0.06,0.065,0.09,0.06,0.05,0.04,0.03]},
  hippo:{pts:[[0.62,-0.50,0.22],[0.62,-0.45,-0.05],[0.56,-0.34,-0.38],[0.46,-0.16,-0.66],[0.36,0.02,-0.82]],r:[0.10,0.085,0.07,0.06,0.045]},
  caudate:{pts:[[0.26,0.28,0.55],[0.28,0.40,0.28],[0.32,0.44,-0.05],[0.37,0.38,-0.38]],r:[0.12,0.09,0.06,0.035]},
  putamen:{c:[0.58,0.02,0.22],s:[0.10,0.19,0.30]},
  pallidus:{c:[0.43,-0.02,0.14],s:[0.07,0.11,0.16]},
  thalamus:{c:[0.21,0.05,-0.12],s:[0.14,0.12,0.20]},
  nigra:{c:[0.12,-0.50,-0.27],s:[0.10,0.03,0.10]}
};
const HANDLED=new Set(['Left Hippocampus','Right Hippocampus','Left Temporal Lobe','Right Temporal Lobe','Lateral Ventricles','Frontal Lobe','Basal Ganglia / Substantia Nigra']);

try{
  const renderer=new THREE.WebGLRenderer({canvas,antialias:true,alpha:true});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio||1,2));
  renderer.toneMapping=THREE.ACESFilmicToneMapping;renderer.toneMappingExposure=1.15;
  const scene=new THREE.Scene();scene.background=new THREE.Color(0x0b1220);
  const pmrem=new THREE.PMREMGenerator(renderer);scene.environment=pmrem.fromScene(new RoomEnvironment(),0.04).texture;
  const camera=new THREE.PerspectiveCamera(40,1,.1,100);
  const T=new THREE.Vector3(0,-0.15,-0.1),D=5.6;
  const controls=new OrbitControls(camera,renderer.domElement);
  controls.enableDamping=true;controls.dampingFactor=0.08;controls.minDistance=3.0;controls.maxDistance=10;controls.target.copy(T);controls.autoRotateSpeed=1.4;
  camera.position.copy(T).add(new THREE.Vector3(3.5,1.9,3.7).normalize().multiplyScalar(D));controls.update();
  scene.add(new THREE.HemisphereLight(0xfff0ea,0x1c2940,0.55));
  const key=new THREE.DirectionalLight(0xfff1e6,2.4);key.position.set(4,5,4);scene.add(key);
  const fill=new THREE.DirectionalLight(0x9cc4ff,0.9);fill.position.set(-5,1,2);scene.add(fill);
  const rim=new THREE.DirectionalLight(0x72b9ff,1.4);rim.position.set(-2,3,-5);scene.add(rim);
  const brain=new THREE.Group();scene.add(brain);

  const cortex=[],cortexMeshes=[],pickDeep=[],deepMats={},selectable={};
  let selected=null,opacity=1;
  const ghostMats=[];

  function mkGeo(m,colArr){const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.BufferAttribute(m.pos,3));g.setAttribute('normal',new THREE.BufferAttribute(m.nrm,3));if(colArr)g.setAttribute('color',new THREE.BufferAttribute(colArr,3));g.setIndex(new THREE.BufferAttribute(m.idx,1));g.computeBoundingSphere();return g;}
  const tintK=n=>{const p=pctOf(n),s=selected===n;return p>0?(s?0.92:0.74):(s?0.55:0.15);};
  function applyColors(){
    const kF=tintK('Frontal Lobe'),hF=hexLin(heatHex(pctOf('Frontal Lobe')));
    for(const h of cortex){
      const nt=h.side>0?'Left Temporal Lobe':'Right Temporal Lobe',kT=tintK(nt),hT=hexLin(heatHex(pctOf(nt)));
      const cur=h.cur,col=h.col,sh=h.shade,mF=h.mF,mT=h.mT;
      for(let i=0,n=sh.length;i<n;i++){
        let r=col[i*3],g=col[i*3+1],b=col[i*3+2];const br=0.55+0.45*sh[i];
        let a=kF*mF[i];if(a>0.002){r+=(hF[0]*br-r)*a;g+=(hF[1]*br-g)*a;b+=(hF[2]*br-b)*a;}
        a=kT*mT[i];if(a>0.002){r+=(hT[0]*br-r)*a;g+=(hT[1]*br-g)*a;b+=(hT[2]*br-b)*a;}
        cur[i*3]=r;cur[i*3+1]=g;cur[i*3+2]=b;
      }
      h.mesh.geometry.attributes.color.needsUpdate=true;
    }
  }
  function deepMat(name){
    if(deepMats[name])return deepMats[name];
    const p=pctOf(name),hex=heatHex(p);
    const m=new THREE.MeshStandardMaterial({color:hex,emissive:hex,emissiveIntensity:p>0?0.45:0.06,roughness:0.42,metalness:0.05,transparent:p<=0,opacity:p>0?1:0.62});
    return deepMats[name]=m;
  }
  function refreshDeep(){for(const [n,m] of Object.entries(deepMats)){const p=pctOf(n),s=selected===n;m.emissiveIntensity=p>0?(s?1.0:0.45):(s?0.4:0.06);}}
  function addDeep(name,mesh){mesh.userData.region=name;mesh.renderOrder=1;brain.add(mesh);pickDeep.push(mesh);}
  function blob(c,s,sx,mat){const m=new THREE.Mesh(new THREE.SphereGeometry(1,28,20),mat);m.position.set(sx*c[0],c[1],c[2]);m.scale.set(s[0],s[1],s[2]);return m;}
  // Variable-radius tube with rounded ends (ventricle, hippocampus, caudate).
  function tube(pts,radii,sx,mat){
    const curve=new THREE.CatmullRomCurve3(pts.map(p=>new THREE.Vector3(sx*p[0],p[1],p[2])),false,'centripetal');
    const segs=90,radial=16,fr=curve.computeFrenetFrames(segs,false),pos=[],idx=[],e=0.07;
    const rAt=t=>{const u=t*(radii.length-1),i=Math.min(radii.length-2,Math.floor(u)),f=u-i;const r=lerp(radii[i],radii[i+1],f*f*(3-2*f));const edge=Math.min(t,1-t)/e;return edge>=1?r:r*Math.sqrt(Math.max(0,1-(1-edge)*(1-edge)));};
    for(let i=0;i<=segs;i++){const t=i/segs,P=curve.getPointAt(t),Nn=fr.normals[i],B=fr.binormals[i],r=rAt(t);
      for(let j=0;j<radial;j++){const a=j/radial*Math.PI*2,c=Math.cos(a),s=Math.sin(a);pos.push(P.x+r*(Nn.x*c+B.x*s),P.y+r*(Nn.y*c+B.y*s),P.z+r*(Nn.z*c+B.z*s));}}
    // Frenet frames come from the (already mirrored) curve, so a single winding is outward for both sides.
    for(let i=0;i<segs;i++)for(let j=0;j<radial;j++){const a=i*radial+j,b=i*radial+(j+1)%radial,c=(i+1)*radial+j,d=(i+1)*radial+(j+1)%radial;idx.push(a,b,c,b,d,c);}
    const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(pos,3));g.setIndex(idx);g.computeVertexNormals();
    return new THREE.Mesh(g,mat);
  }

  function build(){
    const N=Math.min(wrap.clientWidth||800,window.innerWidth||800)<520?104:136;
    // Cortex
    const cMat=new THREE.MeshPhysicalMaterial({vertexColors:true,roughness:0.6,metalness:0,clearcoat:0.45,clearcoatRoughness:0.4,envMapIntensity:0.55});
    ghostMats.push(cMat);
    for(const side of [1,-1]){
      const h=buildHemisphere(side,N);h.cur=Float32Array.from(h.col);
      h.mesh=new THREE.Mesh(mkGeo(h,h.cur),cMat);h.mesh.renderOrder=2;h.mesh.userData.side=side;
      brain.add(h.mesh);cortex.push(h);cortexMeshes.push(h.mesh);
    }
    // Cerebellum
    const cb=buildCerebellum(Math.round(N*0.8));
    const cbMat=new THREE.MeshPhysicalMaterial({vertexColors:true,roughness:0.65,clearcoat:0.3,clearcoatRoughness:0.45,envMapIntensity:0.45});ghostMats.push(cbMat);
    const cbMesh=new THREE.Mesh(mkGeo(cb,cb.col),cbMat);cbMesh.renderOrder=2;brain.add(cbMesh);
    // Brainstem (midbrain, pons, medulla)
    const prof=[[0.001,0.10],[0.16,0.08],[0.25,0.0],[0.29,-0.12],[0.30,-0.25],[0.25,-0.42],[0.19,-0.55],[0.16,-0.85],[0.15,-1.15],[0.001,-1.22]].map(p=>new THREE.Vector2(p[0],p[1])).reverse();   // bottom->top so LatheGeometry faces outward
    const stMat=new THREE.MeshStandardMaterial({color:0xd9bcaa,roughness:0.6,envMapIntensity:0.4});ghostMats.push(stMat);
    const stem=new THREE.Mesh(new THREE.LatheGeometry(prof,40),stMat);stem.position.set(0,-0.42,-0.25);stem.rotation.x=0.38;stem.scale.set(1,1,0.85);stem.renderOrder=2;brain.add(stem);
    // Interior structures
    const thMat=new THREE.MeshStandardMaterial({color:0x8794ad,roughness:0.5,transparent:true,opacity:0.55});
    for(const sx of [1,-1]){
      const L=sx>0?'Left':'Right';
      const hip=deepMat(L+' Hippocampus');addDeep(L+' Hippocampus',tube(DEEP.hippo.pts,DEEP.hippo.r,sx,hip));
      const vm=deepMat('Lateral Ventricles');addDeep('Lateral Ventricles',tube(DEEP.ventricle.pts,DEEP.ventricle.r,sx,vm));
      const bm=deepMat('Basal Ganglia / Substantia Nigra');
      addDeep('Basal Ganglia / Substantia Nigra',tube(DEEP.caudate.pts,DEEP.caudate.r,sx,bm));
      addDeep('Basal Ganglia / Substantia Nigra',blob(DEEP.putamen.c,DEEP.putamen.s,sx,bm));
      addDeep('Basal Ganglia / Substantia Nigra',blob(DEEP.pallidus.c,DEEP.pallidus.s,sx,bm));
      addDeep('Basal Ganglia / Substantia Nigra',blob(DEEP.nigra.c,DEEP.nigra.s,sx,bm));
      const th=blob(DEEP.thalamus.c,DEEP.thalamus.s,sx,thMat);th.renderOrder=1;brain.add(th);
    }
    // Any extra atlas region the caller supplies a position for gets a simple marker.
    for(const [name,pos] of Object.entries(data.positions||{})){
      if(HANDLED.has(name))continue;const m=blob([pos[0],pos[1],pos[2]],[Math.max(pos[3],.08),Math.max(pos[4],.08),Math.max(pos[5],.08)],1,deepMat(name));addDeep(name,m);
    }
    applyColors();refreshDeep();
    setOpacity(anyDeepHit?0.30:1);document.getElementById('op').value=Math.round(opacity*100);
    loading.style.display='none';
  }
  function setOpacity(o){opacity=o;const ghost=o<0.995;for(const m of ghostMats){m.transparent=ghost;m.opacity=o;m.depthWrite=!ghost;m.needsUpdate=true;}}

  function resize(){const w=Math.max(wrap.clientWidth,320),h=Math.max(wrap.clientHeight,420);renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix();}
  resize();window.addEventListener('resize',resize);

  // ---- Interaction ----
  const raycaster=new THREE.Raycaster(),mouse=new THREE.Vector2();let down=null;
  function showPanel(name){
    if(!name){selected=null;applyColors();refreshDeep();panel.style.display='none';return;}
    selected=name;applyColors();refreshDeep();
    const pct=pctOf(name);
    panel.innerHTML='<h3>'+esc(name)+'</h3><p><b>Approximate heatmap overlap:</b> '+pct.toFixed(1)+'%</p><p><b>Reference function:</b> '+esc((data.info||{})[name]||'Brain region reference.')+'</p><p>'+esc(data.default_note)+'</p>';
    panel.style.display='block';
  }
  function pick(e){
    const rect=renderer.domElement.getBoundingClientRect();
    mouse.x=((e.clientX-rect.left)/rect.width)*2-1;mouse.y=-((e.clientY-rect.top)/rect.height)*2+1;raycaster.setFromCamera(mouse,camera);
    let name=null;
    if(opacity<0.65){const dh=raycaster.intersectObjects(pickDeep,false);if(dh.length)name=dh[0].object.userData.region;}
    if(!name){const ch=raycaster.intersectObjects(cortexMeshes,false);if(ch.length){const p=ch[0].point;name=classifyCortex(p.x,p.y,p.z);}}
    showPanel(name);
  }
  canvas.addEventListener('pointerdown',e=>{down={x:e.clientX,y:e.clientY};});
  canvas.addEventListener('pointerup',e=>{if(!down)return;const mv=Math.hypot(e.clientX-down.x,e.clientY-down.y);down=null;if(mv<5)pick(e);});

  let anim=null;
  const VIEWS={left:[1,0.12,0],right:[-1,0.12,0],top:[0,1,-0.07],front:[0,0.12,1],back:[0,0.12,-1],base:[0,-1,0.1]};
  document.getElementById('views').addEventListener('click',e=>{
    const b=e.target.closest('button');if(!b)return;
    if(b.dataset.spin){controls.autoRotate=!controls.autoRotate;b.style.opacity=controls.autoRotate?1:.6;return;}
    const v=VIEWS[b.dataset.v];if(!v)return;
    anim={a:camera.position.clone().sub(controls.target).normalize(),b:new THREE.Vector3(v[0],v[1],v[2]).normalize(),t:0,dist:camera.position.distanceTo(controls.target),t0:controls.target.clone()};
  });
  document.getElementById('op').addEventListener('input',e=>setOpacity(Number(e.target.value)/100));

  function animate(){
    requestAnimationFrame(animate);
    if(anim){
      anim.t=Math.min(1,anim.t+0.05);const k=anim.t*anim.t*(3-2*anim.t);
      const q=new THREE.Quaternion().setFromUnitVectors(anim.a,anim.b),qi=new THREE.Quaternion().slerp(q,k);
      controls.target.lerpVectors(anim.t0,T,k);
      camera.position.copy(controls.target).addScaledVector(anim.a.clone().applyQuaternion(qi),lerp(anim.dist,D,k));
      camera.lookAt(controls.target);if(anim.t>=1)anim=null;
    }
    controls.update();renderer.render(scene,camera);
  }
  animate();
  setTimeout(()=>{try{build();}catch(err){fail(err);}},40);   // let the loading label paint before the ~1s mesh build
}catch(err){fail(err);}

</script></body></html>'''


def render_brain_html(atlas_regions, disease="Brain MRI", subtype="Model attention reference"):
    """Return HTML for an interactive anatomical 3D reference brain.

    atlas_regions must be a list of {region, overlap_pct} records from localization.py.
    """
    if isinstance(atlas_regions, dict):
        atlas_regions = [{"region": str(k), "overlap_pct": float(v)} for k, v in atlas_regions.items()]
    safe_regions = []
    for row in atlas_regions or []:
        if not isinstance(row, dict) or not row.get("region"):
            continue
        try:
            pct = max(0.0, min(100.0, float(row.get("overlap_pct", 0))))
        except (TypeError, ValueError):
            pct = 0.0
        safe_regions.append({"region": str(row["region"]), "overlap_pct": pct})
    payload = {"positions": REGION_POSITIONS, "overlaps": safe_regions, "info": REGION_INFO, "default_note": DEFAULT_NOTE}
    html_doc = _HTML.replace("__DATA__", json.dumps(payload, ensure_ascii=False).replace("</", "<\\/"))
    html_doc = html_doc.replace("__DISEASE__", html.escape(str(disease))).replace("__SUBTYPE__", html.escape(str(subtype)))
    return html_doc


def render_brain_viewer(atlas_regions=None, disease="Brain MRI", subtype="Model attention reference", height=660):
    """Render the interactive 3D reference inside a Streamlit page.

    Requires Streamlit. Import this function in the NeuroView app and call it from
    the 3D Reference page. `atlas_regions` should be the output of localization.py.
    The overlap values are approximate 2D heatmap/template overlaps, not 3D
    patient-specific anatomical localization.
    """
    try:
        import streamlit.components.v1 as components
    except ImportError as exc:
        raise RuntimeError("Install Streamlit with `pip install streamlit` to embed the viewer.") from exc

    document = render_brain_html(atlas_regions or [], disease=disease, subtype=subtype)
    components.html(document, height=int(height), scrolling=False)


def save_standalone_demo(path="brain_3d_demo.html"):
    """Write a self-contained HTML page (Three.js is loaded from its CDN)."""
    sample = [
        {"region": "Left Hippocampus", "overlap_pct": 68.0},
        {"region": "Frontal Lobe", "overlap_pct": 22.0},
        {"region": "Right Temporal Lobe", "overlap_pct": 9.0},
    ]
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_brain_html(sample, "Demo MRI", "Example Grad-CAM"), encoding="utf-8")
    return str(output)


if __name__ == "__main__":
    print("Wrote demo:", save_standalone_demo())
