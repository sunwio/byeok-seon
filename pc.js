/* 벽 속의 선 — 노트북(서피스) 전용 확장 (?pc 일 때만 불러옴)
   1) OpenCV.js  : 특징점 수백 개를 따라가는 광류(LK) 추적 → 흔들어도 선이 덜 어긋남
   2) Depth Anything : 카메라 한 대로 깊이(거리) 추정 → '깊이 보기'
   3) MediaPipe Hands : 손가락으로 전등을 가리키고 잠깐 멈추면 등록
   어느 하나가 실패해도 나머지와 기존 기능은 그대로 동작 */
(function(){
const X=window.PCX,v=X.v;
const LOCAL=new URLSearchParams(location.search).has("localai"),ORIG=location.origin;
const CV_URL=LOCAL?ORIG+"/cvlib/opencv.js":"https://cdn.jsdelivr.net/npm/@techstark/opencv-js@4.10.0-release.1/dist/opencv.js";
const TJS=LOCAL?ORIG+"/tjsweb/transformers.min.js":"https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.0.2";
const MP="https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
const Q=new URLSearchParams(location.search);const PCS={cv:"준비 중",depth:"준비 중",hand:"준비 중"};window.__PCS=PCS;

/* 상태 칩 + 버튼 */
const bar=document.getElementById("bar"),chip=document.createElement("span");
chip.style.cssText="display:inline-block;margin:4px 0 0 6px;font:700 13px 'Noto Sans KR';padding:4px 10px;border-radius:99px;background:#ffffff1a;color:#e8e2d8";
document.getElementById("hud").appendChild(chip);
const upd=()=>{chip.textContent=`OpenCV ${PCS.cv} · 깊이AI ${PCS.depth} · 손인식 ${PCS.hand}`};upd();
function btn(txt,on){const b=document.createElement("button");b.textContent=txt;b.hidden=true;const sp=bar.querySelector(".sp");bar.insertBefore(b,sp);b.onclick=on;return b}
let showDepth=false,handOn=true;
const bDep=btn("깊이 보기",()=>{showDepth=!showDepth;bDep.classList.toggle("act",showDepth)});
const bHand=btn("손가락 등록",()=>{handOn=!handOn;bHand.classList.toggle("act",handOn)});bHand.classList.add("act");

/* ── 1) OpenCV.js 광류 추적 ── */
let cvOK=false,prev=null,pts=null,lastInit=0;const cc=document.createElement("canvas"),cx=cc.getContext("2d",{willReadFrequently:true});const CW=320;
function loadScript(src){return new Promise((ok,no)=>{const s=document.createElement("script");s.src=src;s.async=true;s.onload=ok;s.onerror=no;document.head.appendChild(s)})}
(Q.has("nocv")?Promise.reject():loadScript(CV_URL)).then(async()=>{/* (Emscripten 모듈은 await하면 무한 반복 → 준비될 때까지 기다리기만) */
  for(let i=0;i<300&&!(window.cv&&window.cv.Mat&&window.cv.calcOpticalFlowPyrLK);i++)await new Promise(r=>setTimeout(r,100));
  if(!(window.cv&&window.cv.Mat))throw 0;cvOK=true;PCS.cv="켜짐";upd()}).catch(()=>{PCS.cv="실패(기존 추적)";upd()});
function initPts(g){if(pts)pts.delete();pts=new cv.Mat();const none=new cv.Mat();cv.goodFeaturesToTrack(g,pts,300,.01,7,none,5);none.delete();lastInit=performance.now()}
window.PCtrack=function(){
  if(!cvOK)return false;
  try{
  const CH=Math.max(2,Math.round(CW*(v.videoHeight||720)/(v.videoWidth||1280)));
  if(cc.width!==CW||cc.height!==CH){cc.width=CW;cc.height=CH;if(prev){prev.delete();prev=null}}
  cx.drawImage(v,0,0,CW,CH);const src=cv.imread(cc),g=new cv.Mat();cv.cvtColor(src,g,cv.COLOR_RGBA2GRAY);src.delete();
  const m=cv.mean(g)[0];X.gMean=m;const LM=X.lastMean,jump=LM!==null&&Math.abs(m-LM)/Math.max(LM,8)>.08;X.lastMean=m;
  const push=()=>{const H_=X.mvHist;H_.push(X.T.slice());if(H_.length>12)H_.shift();X.lastT=X.T.slice()};
  if(X.refG===null||!prev||jump||!pts||pts.rows<60){X.refG=1;if(prev)prev.delete();prev=g;initPts(g);push();return true}
  const nx=new cv.Mat(),st=new cv.Mat(),er=new cv.Mat();
  cv.calcOpticalFlowPyrLK(prev,g,pts,nx,st,er,new cv.Size(21,21),3);
  const P=pts.data32F,N_=nx.data32F,S=st.data,dxs=[],dys=[],keep=[];
  for(let i=0;i<st.rows;i++){if(!S[i])continue;const dx=N_[2*i]-P[2*i],dy=N_[2*i+1]-P[2*i+1];if(!isFinite(dx)||!isFinite(dy))continue;dxs.push(dx);dys.push(dy);keep.push(N_[2*i],N_[2*i+1])}
  nx.delete();st.delete();er.delete();
  if(dxs.length<30){prev.delete();prev=g;initPts(g);push();return true}
  const med=a=>{const b=a.slice().sort((x,y)=>x-y);return b[b.length>>1]},mx=med(dxs),my=med(dys);
  /* 중앙값과 크게 다른 점(움직이는 사람 등)은 버림 */
  const k2=[];for(let i=0;i<dxs.length;i++)if(Math.hypot(dxs[i]-mx,dys[i]-my)<3)k2.push(keep[2*i],keep[2*i+1]);
  {const T0=X.T;X.T=[T0[0]+mx*X.TW/CW,T0[1]+my*X.TH/CH]}
  pts.delete();pts=cv.matFromArray(k2.length/2,1,cv.CV_32FC2,k2);prev.delete();prev=g;
  if(pts.rows<120&&performance.now()-lastInit>500)initPts(g);
  push();return true
  }catch(e){console.warn("cv track",e);cvOK=false;PCS.cv="오류(기존 추적)";upd();return false}
};

/* ── 2) Depth Anything: 깊이 추정 (별도 스레드) ── */
let depthImg=null,depthT=[0,0],depthBusy=false,dw=null;const dc=document.createElement("canvas"),dcx=dc.getContext("2d",{willReadFrequently:true}),dout=document.createElement("canvas");
try{if(Q.has("nodepth"))throw 0;
  const W_=`import {pipeline,env,RawImage} from "${TJS}";env.allowLocalModels=false;let p=null;
  self.onmessage=async e=>{try{if(!p){let ok=false;for(const dev of (self.navigator&&self.navigator.gpu)?["webgpu","wasm"]:["wasm"]){try{p=await pipeline("depth-estimation","onnx-community/depth-anything-v2-small",{device:dev,dtype:dev==="webgpu"?"fp16":"q8"});ok=true;break}catch(_){}}
      if(!ok)p=await pipeline("depth-estimation","Xenova/depth-anything-small-hf");postMessage({ready:true});}
    if(e.data.init)return;const {w,h,buf}=e.data,img=new RawImage(new Uint8ClampedArray(buf),w,h,4);const o=await p(img.rgb());const d=o.depth;postMessage({w:d.width,h:d.height,data:d.data},[d.data.buffer])}catch(err){postMessage({err:String(err&&err.message||err)})}}`;
  dw=new Worker(URL.createObjectURL(new Blob([W_],{type:"text/javascript"})),{type:"module"});
  dw.onmessage=e=>{const r=e.data;if(r.ready){PCS.depth="켜짐";bDep.hidden=false;upd();return}
    if(r.err){depthBusy=false;if(PCS.depth!=="켜짐"){PCS.depth="실패";upd()}return}
    /* 가까울수록 진한 빨강 */
    dout.width=r.w;dout.height=r.h;const id=dout.getContext("2d").createImageData(r.w,r.h);let mn=255,mxv=0;for(const q of r.data){if(q<mn)mn=q;if(q>mxv)mxv=q}
    for(let i=0;i<r.data.length;i++){const t=(r.data[i]-mn)/Math.max(1,mxv-mn);id.data[4*i]=40+215*t;id.data[4*i+1]=20+40*t*t;id.data[4*i+2]=60*(1-t)+30;id.data[4*i+3]=255}
    dout.getContext("2d").putImageData(id,0,0);depthImg=dout;depthBusy=false};
  dw.postMessage({init:true});
  setInterval(()=>{if(!showDepth||depthBusy||PCS.depth!=="켜짐"||!X.started||v.readyState<2)return;depthBusy=true;depthT=X.T.slice();
    const w=256,h=Math.round(256*(v.videoHeight||720)/(v.videoWidth||1280));dc.width=w;dc.height=h;dcx.drawImage(v,0,0,w,h);const d=dcx.getImageData(0,0,w,h);dw.postMessage({w,h,buf:d.data.buffer},[d.data.buffer])},700);
}catch(e){PCS.depth="실패";upd()}

/* ── 3) MediaPipe 손 인식: 검지로 가리키고 1초 멈추면 그 자리 등록 ── */
let hl=null,tip=null,dwellAt=0,dwellP=null,handCool=0,lastHT=0;
(async()=>{try{if(Q.has("nohand"))throw 0;const m=await import(MP+"/vision_bundle.mjs");const fs=await m.FilesetResolver.forVisionTasks(MP+"/wasm");
  const mk=del=>m.HandLandmarker.createFromOptions(fs,{baseOptions:{modelAssetPath:"https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",delegate:del},runningMode:"VIDEO",numHands:1});
  try{hl=await mk("GPU")}catch(_){hl=await mk("CPU")}PCS.hand="켜짐";bHand.hidden=false;upd()}catch(e){PCS.hand="실패";upd()}})();
setInterval(()=>{if(!hl||!handOn||!X.started||v.readyState<2)return;const now=performance.now();if(now<=lastHT)return;lastHT=now;
  try{const r=hl.detectForVideo(v,now),L=r&&r.landmarks&&r.landmarks[0];
    if(!L){tip=null;dwellP=null;return}
    /* 검지가 펴져 있을 때만(손끝이 손가락 마디보다 손목에서 더 멀리) */
    const d=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y),ext=d(L[8],L[0])>d(L[6],L[0])*1.1;
    if(!ext){tip=null;dwellP=null;return}
    tip={x:L[8].x,y:L[8].y};
    if(!dwellP||Math.hypot(tip.x-dwellP.x,tip.y-dwellP.y)>.025){dwellP={...tip};dwellAt=now;return}
    if(now-dwellAt>1100&&now>handCool){const s=X.N2S(tip.x,tip.y);handCool=now+2500;dwellP=null;X.tapLamp({clientX:s[0]/X.dpr,clientY:s[1]/X.dpr})}
  }catch(e){}},90);

/* 그리기: 깊이 오버레이 + 손가락 커서 */
window.PCdraw=function(g,now){
  if(showDepth&&depthImg){const T_=X.T,sh=X.shiftBy([T_[0]-depthT[0],T_[1]-depthT[1]]),a=X.N2S(0,0),b=X.N2S(1,1);g.save();g.globalAlpha=.5;g.drawImage(depthImg,a[0]+sh[0],a[1]+sh[1],b[0]-a[0],b[1]-a[1]);g.restore()}
  if(handOn&&tip){const dpr=X.dpr,s=X.N2S(tip.x,tip.y),k=dwellP?Math.min(1,(now-dwellAt)/1100):0;g.save();g.lineWidth=4*dpr;g.strokeStyle="#ffffffcc";g.beginPath();g.arc(s[0],s[1],16*dpr,0,7);g.stroke();
    g.strokeStyle="#ff1f3d";g.shadowColor="#ff1f3d";g.shadowBlur=10*dpr;g.beginPath();g.arc(s[0],s[1],16*dpr,-Math.PI/2,-Math.PI/2+k*2*Math.PI);g.stroke();g.restore()}
};
})();
