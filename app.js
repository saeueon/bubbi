{
const $=id=>document.getElementById(id);
const out=$('out'),ctx=out.getContext('2d');
const W=1080,H=1320,M=60,S=960,G=160,C=S/G;
const mk=(w,h)=>{const c=document.createElement('canvas');c.width=w;c.height=h;return c};
const clamp=(v,a,b)=>v<a?a:v>b?b:v;
const sstep=(a,b,x)=>{const t=clamp((x-a)/(b-a),0,1);return t*t*(3-2*t)};
const st={seed:Math.random()*1e9|0,pc:null,mask:null,dir:0,wind:null,isSample:true};
let anim=0,dl=null,job=0;

/* ---------- 난수 / 노이즈 ---------- */
let rng=Math.random;
function seedRng(a){a=a>>>0;rng=()=>{a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296}}
let nseed=1;
function hash(x,y){let h=(x*374761393+y*668265263+nseed*1442695)|0;h=Math.imul(h^(h>>>13),1274126177);return((h^(h>>>16))>>>0)/4294967295}
function vnoise(x,y){const xi=Math.floor(x),yi=Math.floor(y),xf=x-xi,yf=y-yi,u=xf*xf*(3-2*xf),v=yf*yf*(3-2*yf);
  const a=hash(xi,yi),b=hash(xi+1,yi),c=hash(xi,yi+1),d=hash(xi+1,yi+1);return a+(b-a)*u+(c-a)*v+(a-b-c+d)*u*v}
const fbm=(x,y)=>vnoise(x,y)*.65+vnoise(x*2.1,y*2.1)*.35;

/* ---------- 사진 ---------- */
function samplePhoto(){ // 예시: 언덕 위 나무 한 그루
  const c=mk(S,S),x=c.getContext('2d');
  const g=x.createLinearGradient(0,0,0,S);g.addColorStop(0,'#9FB9D3');g.addColorStop(.62,'#DCE4EA');g.addColorStop(.63,'#8EA27A');g.addColorStop(1,'#5E7552');
  x.fillStyle=g;x.fillRect(0,0,S,S);
  x.fillStyle='#4E3C2B';x.beginPath();x.moveTo(S*.41,S*.88);x.lineTo(S*.47,S*.88);x.lineTo(S*.455,S*.5);x.lineTo(S*.425,S*.5);x.fill();
  const blobs=[[.44,.40,.15],[.33,.46,.11],[.55,.46,.12],[.44,.27,.11],[.36,.33,.09],[.53,.33,.09]];
  for(const [bx,by,r] of blobs){const rg=x.createRadialGradient(S*(bx-.03),S*(by-.04),2,S*bx,S*by,S*r);
    rg.addColorStop(0,'#5F7F48');rg.addColorStop(1,'#33492A');x.fillStyle=rg;x.beginPath();x.arc(S*bx,S*by,S*r,0,7);x.fill()}
  return c;
}
function cropPhoto(im){const c=mk(S,S),s=Math.min(im.width,im.height);
  c.getContext('2d').drawImage(im,(im.width-s)/2,(im.height-s)/2,s,s,0,0,S,S);return c}

/* ---------- 대상 찾기 (U²-Net 경량 모델, 실패 시 색 대비 기반) ---------- */
let sessP=null;
function loadScript(src){return new Promise((res,rej)=>{const s=document.createElement('script');s.src=src;s.onload=res;s.onerror=rej;document.head.appendChild(s)})}
function session(){
  if(!sessP)sessP=(async()=>{
    await loadScript('ort/ort.wasm.min.js');
    ort.env.wasm.numThreads=1;ort.env.wasm.proxy=false;
    ort.env.wasm.wasmPaths=new URL('ort/',location.href).href;
    await loadScript('models/u2netp.js');
    const bin=atob(window.U2NETP_B64),bytes=new Uint8Array(bin.length);for(let i=0;i<bin.length;i++)bytes[i]=bin.charCodeAt(i);
    window.U2NETP_B64=null;
    return ort.InferenceSession.create(bytes,{executionProviders:['wasm']});
  })();
  return sessP;
}
async function modelMask(pc){
  const sess=await session(),R=320,c=mk(R,R),x=c.getContext('2d');x.drawImage(pc,0,0,R,R);
  const d=x.getImageData(0,0,R,R).data,n=R*R,arr=new Float32Array(3*n);
  let mx=1;for(let i=0;i<d.length;i++)if((i&3)!==3&&d[i]>mx)mx=d[i];
  const mean=[.485,.456,.406],sd=[.229,.224,.225];
  for(let i=0;i<n;i++)for(let k=0;k<3;k++)arr[k*n+i]=(d[i*4+k]/mx-mean[k])/sd[k];
  const res=await sess.run({[sess.inputNames[0]]:new ort.Tensor('float32',arr,[1,3,R,R])});
  const o=res[sess.outputNames[0]].data;let lo=1e9,hi=-1e9;
  for(let i=0;i<n;i++){if(o[i]<lo)lo=o[i];if(o[i]>hi)hi=o[i]}
  const m=new Float32Array(n);for(let i=0;i<n;i++)m[i]=(o[i]-lo)/((hi-lo)||1);
  return {data:m,res:R};
}
function blur(a,n,r){const t=new Float32Array(n*n),o=new Float32Array(a);
  for(let pass=0;pass<2;pass++){
    for(let y=0;y<n;y++){let s=0;for(let x=-r;x<=r;x++)s+=o[y*n+clamp(x,0,n-1)];
      for(let x=0;x<n;x++){t[y*n+x]=s/(2*r+1);s+=o[y*n+clamp(x+r+1,0,n-1)]-o[y*n+clamp(x-r,0,n-1)]}}
    for(let x=0;x<n;x++){let s=0;for(let y=-r;y<=r;y++)s+=t[clamp(y,0,n-1)*n+x];
      for(let y=0;y<n;y++){o[y*n+x]=s/(2*r+1);s+=t[clamp(y+r+1,0,n-1)*n+x]-t[clamp(y-r,0,n-1)*n+x]}}}
  return o}
function contrastMask(pc){ // 대체: 주변과 색이 다른 영역 + 중앙 가중
  const c=mk(G,G),x=c.getContext('2d');x.drawImage(pc,0,0,G,G);const d=x.getImageData(0,0,G,G).data,n=G*G;
  const ch=[0,1,2].map(k=>{const a=new Float32Array(n);for(let i=0;i<n;i++)a[i]=d[i*4+k];return a});
  const mean=ch.map(a=>a.reduce((s,v)=>s+v,0)/n),bl=ch.map(a=>blur(a,G,2));
  const sal=new Float32Array(n);let mx=0,avg=0;
  for(let y=0;y<G;y++)for(let xx=0;xx<G;xx++){const i=y*G+xx,cw=Math.exp(-(((xx-G/2)**2+(y-G/2)**2)/(2*(G*.33)**2)));
    let s=0;for(let k=0;k<3;k++)s+=(bl[k][i]-mean[k])**2;sal[i]=s*cw;if(sal[i]>mx)mx=sal[i];avg+=sal[i]}
  avg/=n;const thr=avg*2;const m=new Float32Array(n);
  for(let i=0;i<n;i++)m[i]=sstep(thr*.6,thr*1.5,sal[i]);
  return {data:blur(m,G,1),res:G};
}
function valid(mk_){if(!mk_)return false;let s=0,mx=0;for(const v of mk_.data){s+=v;if(v>mx)mx=v}const mean=s/mk_.data.length;return mx>.45&&mean>.012&&mean<.9}
function timeout(p,ms){return Promise.race([p,new Promise((_,r)=>setTimeout(()=>r(new Error('timeout')),ms))])}
async function detect(pc){
  try{const m=await timeout(modelMask(pc),30000);if(valid(m))return m}catch(e){console.warn('model',e)}
  const f=contrastMask(pc);return valid(f)?f:null;
}
function prepMask(mm){
  const R=mm.res,raw=new Float32Array(G*G),f=R/G;
  for(let y=0;y<G;y++)for(let x=0;x<G;x++){let s=0;for(let j=0;j<f;j++)for(let i=0;i<f;i++)s+=mm.data[(y*f+j)*R+x*f+i];raw[y*G+x]=s/(f*f)}
  const m1=blur(raw,G,2),m2=blur(raw,G,10),gx=new Float32Array(G*G),gy=new Float32Array(G*G);
  for(let y=0;y<G;y++)for(let x=0;x<G;x++){const i=y*G+x;
    gx[i]=m2[y*G+clamp(x+1,0,G-1)]-m2[y*G+clamp(x-1,0,G-1)];gy[i]=m2[clamp(y+1,0,G-1)*G+x]-m2[clamp(y-1,0,G-1)*G+x]}
  let sw=0,cx=0,cy=0;for(let y=0;y<G;y++)for(let x=0;x<G;x++){const w=raw[y*G+x]>.5?1:0;sw+=w;cx+=w*(x+.5)*C;cy+=w*(y+.5)*C}
  if(sw<8)return null;cx/=sw;cy/=sw;let vx=0,vy=0;
  for(let y=0;y<G;y++)for(let x=0;x<G;x++)if(raw[y*G+x]>.5){vx+=((x+.5)*C-cx)**2;vy+=((y+.5)*C-cy)**2}
  const occ=mk(R,R),ox=occ.getContext('2d'),id=ox.createImageData(R,R);
  for(let i=0;i<R*R;i++){id.data[i*4]=id.data[i*4+1]=id.data[i*4+2]=255;id.data[i*4+3]=255*sstep(.3,.65,mm.data[i])}
  ox.putImageData(id,0,0);
  const edge=[];for(let i=0;i<G*G;i++)if(m1[i]>.3&&m1[i]<.7)edge.push(i);
  // 대상의 자세·동작 추정: 주축(몸이 뻗은 방향)과, 실루엣이 한쪽으로 끌리는 비대칭(머리카락·옷자락이 날리는 쪽 = 움직임의 뒤쪽)
  let cxx=0,cyy=0,cxy=0;for(let y=0;y<G;y++)for(let x=0;x<G;x++)if(raw[y*G+x]>.5){const dx=(x+.5)*C-cx,dy=(y+.5)*C-cy;cxx+=dx*dx;cyy+=dy*dy;cxy+=dx*dy}
  cxx/=sw;cyy/=sw;cxy/=sw;const th=.5*Math.atan2(2*cxy,cxx-cyy),tr=cxx+cyy,dt=Math.sqrt(((cxx-cyy)/2)**2+cxy*cxy);
  const l1=tr/2+dt,l2=Math.max(1,tr/2-dt),ax=[Math.cos(th),Math.sin(th)],bx=[-ax[1],ax[0]];
  let s3a=0,s3b=0;for(let y=0;y<G;y++)for(let x=0;x<G;x++)if(raw[y*G+x]>.5){const dx=(x+.5)*C-cx,dy=(y+.5)*C-cy,pa=dx*ax[0]+dy*ax[1],pb=dx*bx[0]+dy*bx[1];s3a+=pa**3;s3b+=pb**3}
  const ska=s3a/sw/Math.pow(l1,1.5),skb=s3b/sw/Math.pow(l2,1.5);
  return {m1,m2,gx,gy,cx,cy,sx:Math.sqrt(vx/sw),sy:Math.sqrt(vy/sw),occ,edge,ax,bx,l1,l2,ska,skb,elong:Math.sqrt(l1/l2)};
}
// 움직임 방향: 꼬리(비대칭이 늘어진 쪽)의 반대. 뚜렷하지 않으면 몸의 옆 방향 중 화면에 빈 공간이 많은 쪽
function motionDir(mk_){
  let mx=-(mk_.ska*mk_.ax[0]+mk_.skb*mk_.bx[0]),my=-(mk_.ska*mk_.ax[1]+mk_.skb*mk_.bx[1]);
  if(Math.hypot(mx,my)<.18){const toC=[S/2-mk_.cx,S/2-mk_.cy],b=mk_.bx,sgn=(toC[0]*b[0]+toC[1]*b[1])>=0?1:-1;mx=b[0]*sgn;my=b[1]*sgn}
  return Math.atan2(my,mx);
}
// 주축 위치 t에서 몸의 단면 (중심, 반폭)
function slice(mk_,t){const a=mk_.ax,b=mk_.bx;let lo=null,hi=null;
  for(let s=-S*.7;s<=S*.7;s+=6){const x=mk_.cx+a[0]*t+b[0]*s,y=mk_.cy+a[1]*t+b[1]*s;if(x<0||y<0||x>=S||y>=S)continue;if(samp(mk_.m1,x,y)>.45){if(lo===null)lo=s;hi=s}}
  return lo===null?null:[(lo+hi)/2,(hi-lo)/2]}
function samp(a,x,y){const fx=clamp(x/C-.5,0,G-1.001),fy=clamp(y/C-.5,0,G-1.001),xi=fx|0,yi=fy|0,u=fx-xi,v=fy-yi,i=yi*G+xi;
  return a[i]*(1-u)*(1-v)+a[i+1]*u*(1-v)+a[i+G]*(1-u)*v+a[i+G+1]*u*v}

/* ---------- 바람 흐름장: 물체를 만나면 윤곽에 붙어 돌아 흐름 ---------- */
function flow(x,y){
  const a=st.dir+(fbm(x*.0021+7,y*.0021+7)-.5)*1.3;let vx=Math.cos(a),vy=Math.sin(a);const mk_=st.mask;
  if(mk_){const k=sstep(.02,.3,samp(mk_.m2,x,y));
    if(k>0){let gx=samp(mk_.gx,x,y),gy=samp(mk_.gy,x,y);const l=Math.hypot(gx,gy);
      if(l>1e-5){gx/=l;gy/=l;let tx=-gy,ty=gx;if(tx*vx+ty*vy<0){tx=-tx;ty=-ty}
        const m=samp(mk_.m2,x,y),att=clamp((.5-m)*1.6,-.8,.8);
        const w0=Math.cos(st.dir),w1=Math.sin(st.dir);vx=vx*(1-k)+(tx+gx*att+w0*.55)*k;vy=vy*(1-k)+(ty+gy*att+w1*.55)*k}}}
  const l=Math.hypot(vx,vy)||1;return[vx/l,vy/l];
}
function smooth(p,r){return p.map((_,i)=>{let sx=0,sy=0,c=0;for(let j=Math.max(0,i-r);j<=Math.min(p.length-1,i+r);j++){sx+=p[j][0];sy+=p[j][1];c++}return[sx/c,sy/c]})}
function trace(x,y,steps,step=6){let p=[[x,y]];
  for(let i=0;i<steps;i++){const [vx,vy]=flow(x,y);x+=vx*step;y+=vy*step;if(x<-260||y<-260||x>S+260||y>S+260)break;p.push([x,y]);
    if(i>12){const q=p[p.length-13];if(Math.hypot(x-q[0],y-q[1])<step*5)break}}
  return smooth(smooth(p,4),4)}

/* ---------- 바람 결: 피그마 바람 이미지를 흐름 경로를 따라 휘어 그림 ---------- */
const TEX={};
const texReady=Promise.all(['w1','w2','w3','w5','w6'].map(n=>new Promise(r=>{const im=new Image();im.onload=()=>{TEX[n]=im;r()};im.onerror=()=>r();im.src='tex/'+n+'.png'})));
/* WebGL로 경로를 따라 텍스처를 이음매 없이 휨 */
let GL=null;
function initGL(){
  if(GL!==null)return GL;GL=false;
  try{const cv=mk(S,S),gl=cv.getContext('webgl',{premultipliedAlpha:true,preserveDrawingBuffer:true,alpha:true,antialias:true});if(!gl)return GL;
    const sh=(t,src)=>{const o=gl.createShader(t);gl.shaderSource(o,src);gl.compileShader(o);return o};
    const pr=gl.createProgram();
    gl.attachShader(pr,sh(gl.VERTEX_SHADER,'attribute vec2 p;attribute vec3 q;varying vec3 v;void main(){v=q;gl_Position=vec4(p.x/480.0-1.0,1.0-p.y/480.0,0.0,1.0);}'));
    gl.attachShader(pr,sh(gl.FRAGMENT_SHADER,'precision mediump float;varying vec3 v;uniform sampler2D t;void main(){gl_FragColor=texture2D(t,v.xy)*v.z;}'));
    gl.linkProgram(pr);if(!gl.getProgramParameter(pr,gl.LINK_STATUS))return GL;
    gl.useProgram(pr);gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL,true);
    const buf=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buf);
    const lp=gl.getAttribLocation(pr,'p'),lq=gl.getAttribLocation(pr,'q');
    gl.enableVertexAttribArray(lp);gl.enableVertexAttribArray(lq);
    gl.vertexAttribPointer(lp,2,gl.FLOAT,false,20,0);gl.vertexAttribPointer(lq,3,gl.FLOAT,false,20,8);
    const tex={};
    for(const k in TEX){const t=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,t);
      gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,TEX[k]);
      for(const [p_,v_] of [[gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE],[gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE],[gl.TEXTURE_MIN_FILTER,gl.LINEAR],[gl.TEXTURE_MAG_FILTER,gl.LINEAR]])gl.texParameteri(gl.TEXTURE_2D,p_,v_);
      tex[k]=t}
    GL={gl,cv,tex};
  }catch(e){console.warn('webgl',e);GL=false}
  return GL;
}
function stripVerts(s){ // 세그먼트별 [layer, 6정점] 목록
  const tex=TEX[s.tex];const P=s.pts,n=P.length-1;if(!tex||n<8)return null;
  const cum=[0];for(let k=1;k<=n;k++)cum.push(cum[k-1]+Math.hypot(P[k][0]-P[k-1][0],P[k][1]-P[k-1][1]));
  const L=cum[n];if(L<80)return null;
  const h=Math.min(L*tex.height/tex.width,s.h)/2;
  const N=P.map((_,k)=>{const a=P[Math.max(0,k-3)],b=P[Math.min(n,k+3)];let nx=-(b[1]-a[1]),ny=b[0]-a[0];const l=Math.hypot(nx,ny)||1;return[nx/l,ny/l]});
  // 급한 곡선에서는 리본 폭을 곡률 반경 이하로 줄여 안쪽이 겹치지 않게
  let HW=P.map((_,k)=>{const i0=Math.max(0,k-4),i1=Math.min(n,k+4);
    const a0=Math.atan2(P[Math.min(n,i0+1)][1]-P[i0][1],P[Math.min(n,i0+1)][0]-P[i0][0]),a1=Math.atan2(P[i1][1]-P[Math.max(0,i1-1)][1],P[i1][0]-P[Math.max(0,i1-1)][0]);
    let da=Math.abs(a1-a0);if(da>Math.PI)da=2*Math.PI-da;const R=(cum[i1]-cum[i0])/(da||1e-3);return Math.min(h,R*.8)});
  for(let it=0;it<3;it++)HW=HW.map((_,k)=>{let s_=0,c=0;for(let j=Math.max(0,k-5);j<=Math.min(n,k+5);j++){s_+=HW[j];c++}return Math.min(s_/c,HW[k]*1.6)});
  const fv=s.flip?1:0,res={back:[],front:[]};
  // 양 끝은 서서히 사라지게, 앞↔뒤가 바뀌는 구간은 칼로 자르지 않고 두 층을 겹쳐 서서히 넘어가게
  const fadeEnd=u=>Math.min(1,u*4)*Math.min(1,(1-u)*4);
  const wF=k=>s.depth?sstep(-.35,.35,s.depth[Math.min(k,s.depth.length-1)]):(s.layer==='back'?0:1);
  const V=(k,w)=>{const u=cum[k]/L,hk=HW[k],a=s.alpha*fadeEnd(u)*w;return[[P[k][0]+N[k][0]*hk,P[k][1]+N[k][1]*hk,u,fv,a],[P[k][0]-N[k][0]*hk,P[k][1]-N[k][1]*hk,u,1-fv,a]]};
  for(const lay of ['back','front']){const wt=k=>lay==='front'?wF(k):1-wF(k);
    let prev=V(0,wt(0));
    for(let k=0;k<n;k++){const cur=V(k+1,wt(k+1));if(wt(k)>.001||wt(k+1)>.001)res[lay].push(...prev[0],...prev[1],...cur[0],...prev[1],...cur[1],...cur[0]);prev=cur}}
  return res;
}
function renderStreamsGL(streams,back,front){
  const g=initGL();if(!g)return false;const {gl,cv,tex}=g;
  gl.viewport(0,0,S,S);
  for(const lay of ['back','front']){
    gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT);
    for(const s of streams){const v=stripVerts(s);if(!v||!v[lay].length)continue;
      gl.bindTexture(gl.TEXTURE_2D,tex[s.tex]);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(v[lay]),gl.DYNAMIC_DRAW);
      gl.drawArrays(gl.TRIANGLES,0,v[lay].length/5)}
    (lay==='back'?back:front).drawImage(cv,0,0);
  }
  return true;
}
function drawStream(s,back,front){ // WebGL이 없을 때의 대체 그리기
  const tex=TEX[s.tex];const P=s.pts,n=P.length-1;if(!tex||n<8)return;
  const cum=[0];for(let k=1;k<=n;k++)cum.push(cum[k-1]+Math.hypot(P[k][0]-P[k-1][0],P[k][1]-P[k-1][1]));
  const L=cum[n];if(L<80)return;
  const tw=tex.width,th=tex.height,h=Math.min(L*th/tw,s.h),ds=2;let k=0;
  for(let d=0;d<L;d+=ds){while(k<n-1&&cum[k+1]<d)k++;
    const f=(d-cum[k])/((cum[k+1]-cum[k])||1),x=P[k][0]+(P[k+1][0]-P[k][0])*f,y=P[k][1]+(P[k+1][1]-P[k][1])*f;
    const a0=P[Math.max(0,k-3)],a1=P[Math.min(n,k+3)],ang=Math.atan2(a1[1]-a0[1],a1[0]-a0[0]);
    const u=d/L,wf=s.depth?sstep(-.35,.35,s.depth[k]):(s.layer==='back'?0:1),fe=Math.min(1,u*4)*Math.min(1,(1-u)*4);
    for(const[c,w]of[[back,1-wf],[front,wf]]){if(w<.001)continue;c.globalAlpha=s.alpha*fe*w;
      c.setTransform(Math.cos(ang),Math.sin(ang),-Math.sin(ang),Math.cos(ang),x,y);if(s.flip)c.scale(1,-1);
      c.drawImage(tex,d/L*tw,0,Math.max(1,ds/L*tw),th,0,-h/2,ds,h)}}
  back.setTransform(1,0,0,1,0,0);front.setTransform(1,0,0,1,0,0);
}
function buildStreams(){
  seedRng(st.seed);nseed=st.seed%9973;
  st.dir=(rng()<.5?0:Math.PI)+(rng()-.5)*.9;
  const wx=Math.cos(st.dir),wy=Math.sin(st.dir),px=-wy,py=wx,mk_=st.mask,out_=[];
  const base=()=>({flip:rng()<.5});
  const free=(cnt,wmin,wmax,alpha,layer)=>{for(let i=0;i<cnt;i++){const off=(rng()-.5)*S*.95;
    const x=S/2-wx*S*.62+px*off,y=S/2-wy*S*.62+py*off;
    out_.push({...base(),pts:trace(x,y,230),h:(wmin+rng()*(wmax-wmin))*3,alpha,layer,tex:['w5','w6','w2'][(rng()*3)|0]})}};
  if(mk_){
    // 대상의 동작을 따라: 바람은 움직이는 방향으로 흐르고, 몸이 뻗은 축을 따라 나선으로 휘감음
    st.dir=motionDir(mk_)+(rng()-.5)*.25;const wx2=Math.cos(st.dir),wy2=Math.sin(st.dir);
    const a=mk_.ax,b=mk_.bx;
    // 주축 위 몸의 범위
    let tmin=1e9,tmax=-1e9;for(let t=-S;t<=S;t+=8){if(slice(mk_,t)){tmin=Math.min(tmin,t);tmax=Math.max(tmax,t)}}
    if(tmin>tmax){tmin=-mk_.sy;tmax=mk_.sy}
    const L=Math.max(tmax-tmin,S*.22),meanW=Math.max(44,Math.sqrt(mk_.l2)*1.6);
    // 움직임 쪽 끝에서 시작해 뒤쪽 끝으로 감아 내려가며 꼬리가 됨
    const fwd=(wx2*a[0]+wy2*a[1])>=0?1:-1,tA=fwd>0?tmax:tmin,tB=fwd>0?tmin:tmax;
    const turns=clamp(L/(meanW*2.6),.9,2)*(0.9+rng()*.2),sg=rng()<.5?1:-1;
    const helix=(phase,rs,hgt,alpha,tex)=>{const pts=[],depth=[];let cOff=0,rad=meanW;const N=150;
      for(let k=0;k<=N;k++){const u=k/N,t=tA+(tB-tA)*u,sl=slice(mk_,clamp(t,tmin,tmax));
        if(sl){cOff+=(sl[0]-cOff)*.18;rad+=(clamp(Math.max(sl[1]*rs+22,meanW*.8),56,S*.46)-rad)*.14}
        const ang=phase+sg*u*turns*Math.PI*2,r=rad*(1+(vnoise(u*3+phase,5.1)-.5)*.25);
        const ox=Math.cos(ang)*r,oz=Math.sin(ang);
        pts.push([mk_.cx+a[0]*t+b[0]*(cOff+ox)+a[0]*oz*r*.22,mk_.cy+a[1]*t+b[1]*(cOff+ox)+a[1]*oz*r*.22]);depth.push(oz)}
      // 다 감은 뒤에는 움직임 방향으로 흘러나감
      const last=pts[pts.length-1];for(const p of trace(last[0],last[1],70).slice(1)){pts.push(p);depth.push(1)}
      out_.push({...base(),pts:smooth(pts,3),depth,h:hgt,alpha,tex})};
    const ph=rng()*Math.PI*2;
    helix(ph,1.15,150+rng()*60,.9,rng()<.5?'w1':'w3');
    if(mk_.elong>1.35||L>S*.35)helix(ph+Math.PI*(.8+rng()*.4),1.35,100+rng()*40,.75,'w6');
    // 몸에 달라붙어 뒤로 날리는 바람: 움직임 반대편(뒤) 윤곽에서 시작해 실루엣을 타고 흐름
    const back_=mk_.edge.filter(i=>{const nx=mk_.gx[i],ny=mk_.gy[i],l=Math.hypot(nx,ny)||1;return(nx*wx2+ny*wy2)/l>.3});
    const pool=back_.length>15?back_:mk_.edge;
    for(let i=0;i<2&&pool.length;i++){const e=pool[(rng()*pool.length)|0],ex=(e%G+.5)*C,ey=((e/G|0)+.5)*C,bk=60+rng()*110;
      out_.push({...base(),pts:trace(ex-wx2*bk,ey-wy2*bk,170),h:110+rng()*70,alpha:.8,layer:'front',tex:['w2','w5'][i%2]})}
    free(1,50,80,.6,'back');
  }else free(3,60,100,.9,'back');
  return out_;
}
function composeWind(){
  const back=mk(S,S),front=mk(S,S);
  for(const c of [back,front]){const x=c.getContext('2d');x.imageSmoothingQuality='high'}
  const bx=back.getContext('2d'),fx=front.getContext('2d');
  const streams=buildStreams();
  if(!renderStreamsGL(streams,bx,fx))for(const s of streams)drawStream(s,bx,fx);
  if(st.mask){bx.globalAlpha=1;bx.globalCompositeOperation='destination-out';bx.drawImage(st.mask.occ,0,0,S,S)}
  const w=mk(S,S),wc=w.getContext('2d');wc.drawImage(back,0,0);wc.globalCompositeOperation='lighter';wc.drawImage(front,0,0);
  // 은은한 빛 번짐: 축소 후 확대하여 흐리게
  let src=w;const steps=[S/2,S/4,S/8,S/16];const glow=[];
  for(const z of steps){const c=mk(z,z),x=c.getContext('2d');x.imageSmoothingQuality='high';x.drawImage(src,0,0,z,z);glow.push(c);src=c}
  wc.imageSmoothingQuality='high';
  wc.globalAlpha=.22;wc.drawImage(glow[1],0,0,S,S);wc.globalAlpha=.18;wc.drawImage(glow[3],0,0,S,S);
  return w;
}

/* ---------- 찾은 BUBBI의 성격 (폴라로이드 아래 문구) ---------- */
const TRAITS=['장난꾸러기','수줍은','다정한','호기심 많은','느긋한','신난','포근한','부지런한','말랑말랑한','씩씩한','새침한','졸린'];
function pickTrait(found){return found?TRAITS[Math.random()*TRAITS.length|0]:'지나가던'}
// 지금까지 발견한 BUBBI 성격 (이 휴대폰에 저장)
const SEEN_KEY='bubbi.traits';
function seenTraits(){try{return JSON.parse(localStorage.getItem(SEEN_KEY)||'[]')}catch(e){return[]}}
function markSeen(t){const s=seenTraits();if(s.includes(t))return false;s.push(t);try{localStorage.setItem(SEEN_KEY,JSON.stringify(s))}catch(e){}return true}
/* ---------- 화면 ---------- */
function drawFrame(){
  ctx.globalAlpha=1;ctx.globalCompositeOperation='source-over';
  ctx.fillStyle='#FFFFFF';ctx.fillRect(0,0,W,H);
  ctx.fillStyle='#9A9A9A';ctx.font='500 26px Inter,"Noto Sans KR",sans-serif';ctx.textBaseline='middle';
  ctx.textAlign='left';ctx.font='500 26px Pretendard,Inter,"Noto Sans KR",sans-serif';if(st.reveal&&st.trait)ctx.fillText(`${st.trait} BUBBI를 찾았어요`,M+4,H-130);ctx.font='500 26px Inter,"Noto Sans KR",sans-serif';
  const d=new Date(),p=v=>String(v).padStart(2,'0');
  ctx.textAlign='right';ctx.fillText(`${d.getFullYear()}.${p(d.getMonth()+1)}.${p(d.getDate())}`,W-M-4,H-130);
  ctx.drawImage(st.pc,M,M);ctx.fillStyle='rgba(8,10,14,.32)';ctx.fillRect(M,M,S,S);
}
const tmp=mk(S,S),tc=tmp.getContext('2d');
function drawWind(p){
  if(!st.wind)return;
  if(p>=1){ctx.drawImage(st.wind,M,M);return}
  const wx=Math.cos(st.dir),wy=Math.sin(st.dir),R=S*.75,soft=260,e=-R-soft+(2*R+soft*2)*p;
  tc.globalCompositeOperation='source-over';tc.clearRect(0,0,S,S);tc.drawImage(st.wind,0,0);
  const g=tc.createLinearGradient(S/2+wx*(e-soft),S/2+wy*(e-soft),S/2+wx*e,S/2+wy*e);
  g.addColorStop(0,'rgba(0,0,0,1)');g.addColorStop(1,'rgba(0,0,0,0)');
  tc.globalCompositeOperation='destination-in';tc.fillStyle=g;tc.fillRect(0,0,S,S);
  ctx.drawImage(tmp,M,M);
}
function play(animate){
  cancelAnimationFrame(anim);
  if(!animate||matchMedia('(prefers-reduced-motion: reduce)').matches){drawFrame();drawWind(1);return}
  const t0=performance.now(),dur=1800;
  const tick=now=>{const t=Math.min(1,(now-t0)/dur);drawFrame();drawWind(1-Math.pow(1-t,2.4));if(t<1)anim=requestAnimationFrame(tick)};
  anim=requestAnimationFrame(tick);
}
function blow(animate){st.wind=composeWind();st.windAt=0;play(animate)}
const note=t=>{$('note').textContent=t};
/* ---------- 현상: 까만 화면에서 서서히, 바람과 함께 떠오름 ---------- */
let developing=false;
function drawDev(p,now){
  drawFrame();
  if(st.wind)ctx.drawImage(st.wind,M,M);
  ctx.save();ctx.beginPath();ctx.rect(M,M,S,S);ctx.clip();
  const sat=1-sstep(.25,1,p);if(sat>0){ctx.globalCompositeOperation='saturation';ctx.globalAlpha=sat;ctx.fillStyle='#808080';ctx.fillRect(M,M,S,S)}
  const warm=Math.sin(Math.PI*sstep(.2,1,p))*.18;if(warm>0){ctx.globalCompositeOperation='soft-light';ctx.globalAlpha=warm;ctx.fillStyle='#C8A070';ctx.fillRect(M,M,S,S)}
  ctx.globalCompositeOperation='source-over';ctx.globalAlpha=1-sstep(.04,.9,p);ctx.fillStyle='#0E0E10';ctx.fillRect(M,M,S,S);
  ctx.restore();ctx.globalAlpha=1;ctx.globalCompositeOperation='source-over';
}
const actions=$('actions');
function showActions(on,ready=true){actions.classList.toggle('show',on);$('save').disabled=!ready;$('save').textContent=ready?'저장하기':'현상 중…'}
function develop(){
  cancelAnimationFrame(anim);developing=true;showActions(true,false);
  const reduce=matchMedia('(prefers-reduced-motion: reduce)').matches,dur=reduce?2500:8000;
  let p=0,last=performance.now();
  const tick=now=>{const dt=Math.min(64,now-last);last=now;
    // 바람 합성이 끝나기 전에는 완전히 까만 상태로 대기 → 합성된 사진 전체가 함께 현상됨
    if(st.wind)p=Math.min(1,p+dt/dur);
    drawDev(p,now);
    if(p<1)anim=requestAnimationFrame(tick);
    else{developing=false;st.reveal=true;drawFrame();drawWind(1);showActions(true);addToGallery();storeShot();announce()}};
  drawDev(0,last);anim=requestAnimationFrame(tick);
}
async function analyze(){
  const my=++job;st.wind=null;st.mask=null;st.windAt=0;st.reveal=false;hideToast();
  eject();develop();note('현상 중…');
  await new Promise(r=>setTimeout(r,60));
  const m=await detect(st.pc);await texReady;if(my!==job)return;
  st.mask=m?prepMask(m):null;
  st.trait=pickTrait(!!st.mask);
  st.wind=composeWind();st.windAt=performance.now();
  // 어떤 BUBBI인지는 사진이 완전히 현상된 뒤에 공개
}
/* ---------- 현상 완료: 결과 공개 + 새로운 BUBBI면 축하 불꽃 ---------- */
function announce(){
  const t=st.trait||'지나가던',isNew=markSeen(t);
  note(`${t} BUBBI를 ${isNew?'발견했어요.':'찾았어요.'}`);
  if(isNew){showToast(t);fireworks()}
}
function showToast(t){const el=$('toast');$('toastName').textContent=`${t} BUBBI를 발견했어요.`;$('toastCount').textContent=`${seenTraits().length} / ${TRAITS.length+1}`;
  el.classList.remove('on');void el.offsetWidth;el.classList.add('on');clearTimeout(showToast.t);showToast.t=setTimeout(hideToast,4200)}
function hideToast(){$('toast').classList.remove('on')}
function fireworks(){
  if(matchMedia('(prefers-reduced-motion: reduce)').matches)return;
  const cv=$('fx'),x=cv.getContext('2d'),dpr=Math.min(2,devicePixelRatio||1),W=innerWidth,H=innerHeight;cv.width=W*dpr;cv.height=H*dpr;cv.classList.add('on');
  const COL=['#0A0A0A','#FFC93C','#4D8DFF','#FF6B6B','#2BC48A','#FFFFFF'],ps=[];
  const r=$('print').getBoundingClientRect(),bursts=[[r.left+r.width*.25,r.top+r.height*.3,0],[r.left+r.width*.78,r.top+r.height*.22,260],[r.left+r.width*.5,r.top+r.height*.08,520],[r.left+r.width*.15,r.top+r.height*.6,780],[r.left+r.width*.85,r.top+r.height*.55,980]];
  const t0=performance.now();let fired=0;
  function burst(cx,cy){const n=46,c1=COL[Math.random()*COL.length|0],c2=COL[Math.random()*COL.length|0];
    for(let i=0;i<n;i++){const a=i/n*Math.PI*2+Math.random()*.2,s=2.2+Math.random()*3.2;ps.push({x:cx,y:cy,vx:Math.cos(a)*s,vy:Math.sin(a)*s,life:1,c:i%2?c1:c2,w:2+Math.random()*2.5,star:Math.random()<.25})}}
  function f(now){const t=now-t0;while(fired<bursts.length&&t>=bursts[fired][2]){burst(bursts[fired][0],bursts[fired][1]);fired++}
    x.setTransform(dpr,0,0,dpr,0,0);x.clearRect(0,0,W,H);
    for(const p of ps){p.vx*=.97;p.vy=p.vy*.97+.07;p.x+=p.vx;p.y+=p.vy;p.life-=.011;if(p.life<=0)continue;
      x.globalAlpha=Math.min(1,p.life*1.6);x.fillStyle=p.c;x.strokeStyle='rgba(10,10,10,.25)';x.lineWidth=.6;
      if(p.star){x.save();x.translate(p.x,p.y);x.rotate(p.life*6);x.beginPath();for(let k=0;k<4;k++){x.rotate(Math.PI/2);x.moveTo(0,0);x.quadraticCurveTo(1.2,-1.2,0,-p.w*2.4);x.quadraticCurveTo(-1.2,-1.2,0,0)}x.fill();x.restore()}
      else{x.beginPath();x.arc(p.x,p.y,p.w,0,Math.PI*2);x.fill();if(p.c==='#FFFFFF')x.stroke()}}
    if(t<3200)requestAnimationFrame(f);else{x.clearRect(0,0,W,H);cv.classList.remove('on')}}
  requestAnimationFrame(f);
}
const tray=$('tray'),printEl=$('print');
// 화면 맨 위 바깥에서 출발하도록, 사진 자리의 화면 위 거리만큼 더 올려서 시작
function eject(){$('lens').hidden=true;tray.classList.remove('empty');printEl.style.setProperty('--top',(tray.getBoundingClientRect().top+24)+'px');
  printEl.classList.remove('eject','retract');void printEl.offsetWidth;printEl.classList.add('eject')}
function retract(){return new Promise(r=>{if(tray.classList.contains('empty'))return r();
  printEl.classList.remove('eject');void printEl.offsetWidth;printEl.classList.add('retract');
  setTimeout(()=>{tray.classList.add('empty');printEl.classList.remove('retract');$('lens').hidden=false;r()},620)})}

/* ---------- 촬영: 빈 자리를 누르면 폰 기본 카메라가 열림 ---------- */
const lens=$('lens');
function shoot(){if(developing)return;openCamera()}
lens.addEventListener('click',()=>{if(!tray.classList.contains('empty'))return;shoot()});
lens.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();lens.click()}});
$('shot').addEventListener('change',e=>{
  const f=e.target.files&&e.target.files[0];if(!f)return;
  const url=URL.createObjectURL(f),im=new Image();
  picking=false;
  im.onload=()=>{st.pc=cropPhoto(im);st.seed=Math.random()*1e9|0;st.trait=null;URL.revokeObjectURL(url);
    if(!$('camera').classList.contains('on'))enterCamera();
    $('lensLabel').hidden=true;analyze();$('status').textContent=''};
  im.onerror=()=>{$('status').textContent='사진을 불러오지 못했어요. 다시 찍어 주세요.'};
  im.src=url;e.target.value='';
});
// 카메라를 열었다가 그냥 닫은 경우: 홈이면 사진들을 다시 펼침
let picking=false;
function pickCancelled(){if(!picking)return;picking=false;if($('home').classList.contains('on')){resetStart();scatter()}}
$('shot').addEventListener('cancel',pickCancelled);
addEventListener('focus',()=>{if(picking)setTimeout(()=>{if(picking&&!($('shot').files&&$('shot').files.length))pickCancelled()},1500)});
function openCamera(){picking=true;$('shot').value='';$('shot').click()}
$('retake').onclick=async()=>{hideToast();
  openCamera(); // 다시 찍기도 바로 휴대폰 카메라
  job++;cancelAnimationFrame(anim);developing=false;showActions(false);$('status').textContent='';
  await retract();$('lensLabel').hidden=false;note('눌러서 BUBBI를 찾아보세요.');
};

/* ---------- 홈: 계단형 픽셀 사진 블록 (24px 그리드) ---------- */
// 피그마 'A3 포스터' 배치 (390 기준, 기본 높이 HP). 계단형 사진 마스크
const HP=551.6,U=26;
const HOME_IMGS=Array.from({length:60},(_,i)=>`home/w${String(i+1).padStart(2,'0')}.jpg`).sort(()=>Math.random()-.5);
// 사진은 새로고침할 때만 무작위로 바뀜
const BLOCKS=[
  {img:HOME_IMGS[0],rects:[[182,83.56,208,26],[52,109.57,338,34.55],[0,138.41,390,90.32],[78,173.8,312,54.79]]},
  {img:HOME_IMGS[1],rects:[[208,238.58,182,26],[51.92,304.65,338.08,29.02],[0,333.51,390,85.72],[78.38,416.71,311.62,134.97]]}]; // 아래 블록은 오른쪽 끝까지 사진으로 채움 (설명 상자만 덮음)];
// 기기 화면에 맞춤: 포스터는 가로를 꽉 채우고, 남는 세로는 '사진만 보이는 구간'에 나눠 줘서 사진 영역을 넓힘.
// 글자·상자·별·십자선 사이의 관계는 포스터와 그대로. 촬영하기 버튼은 항상 스크롤 없이 보임
const rigidEls=[...document.querySelectorAll('#pz [data-y]')];
let mapY=y=>y,revealed=false,lastExtra=-1;
// 세로로 늘어날 때 고정되는 구간 (포스터 기준 좌표). 글자·상자·별·십자선이 있는 줄은 그대로 두고, 나머지 사진 구간만 늘림
const RESERVED=[[5.56,109.56],[203.24,304.68],[360.12,419.27],[8.35,108.35],[21.35,47.35],[203.57,303.57],[371,410],[428.16,454.16],[476.08,541.08],[253.73,316.57],[284.06,285.14],[107.79,131.79]];
function buildMap(extra){
  for(const el of rigidEls)if(el.dataset.h)el.style.height=el.dataset.h+'px';
  if(extra<=0){mapY=y=>y;return}
  const m=[];for(const[a,b]of RESERVED.slice().sort((p,q)=>p[0]-q[0])){if(m.length&&a<=m[m.length-1][1])m[m.length-1][1]=Math.max(m[m.length-1][1],b);else m.push([a,b])}
  const free=[];let cur=0;for(const[a,b]of m){if(a>cur)free.push([cur,a]);cur=Math.max(cur,b)}if(cur<HP)free.push([cur,HP]);
  const F=free.reduce((s,[a,b])=>s+b-a,0)||1,g=1+extra/F;
  mapY=y=>{let o=y;for(const[a,b]of free){if(y<=a)break;o+=(Math.min(y,b)-a)*(g-1)}return o};
}
function buildBlocks(){
  $('blocks').innerHTML='';
  for(const b of BLOCKS){
    const R=b.rects.map(([x,y,w,h])=>[x,mapY(y),w,mapY(y+h)-mapY(y)]);
    const xs=R.flatMap(r=>[r[0],r[0]+r[2]]),ys=R.flatMap(r=>[r[1],r[1]+r[3]]);
    b.x=Math.min(...xs);b.y=Math.min(...ys);b.w=Math.max(...xs)-b.x;b.h=Math.max(...ys)-b.y;
    const el=document.createElement('div');el.className='blk';Object.assign(el.style,{left:b.x+'px',top:b.y+'px',width:b.w+'px',height:b.h+'px',
      clipPath:`path('${R.map(([x,y,w,h])=>`M${x-b.x},${y-b.y}h${w}v${h}h${-w}Z`).join('')}')`});
    // 사진은 한 장으로 그리고 계단 모양으로 잘라냄 (칸 사이 이음새 없음)
    const im=document.createElement('div');im.className='bimg';
    Object.assign(im.style,{backgroundImage:`url("${b.img}")`,backgroundSize:'cover',backgroundPosition:'center'});
    el.appendChild(im);
    // 종이색 칸이 덮고 있다가 하나씩 사라지며 사진이 드러남
    b.cells=[];
    for(let y=b.y;y<b.y+b.h;y+=U)for(let x=b.x;x<b.x+b.w;x+=U){
      if(!R.some(([rx,ry,rw,rh])=>x<rx+rw&&x+U>rx&&y<ry+rh&&y+U>ry))continue;
      const c=document.createElement('i');c.className='cell'+(revealed&&!gathered?' on':'');
      Object.assign(c.style,{left:(x-b.x-.5)+'px',top:(y-b.y-.5)+'px',width:(U+1)+'px',height:(U+1)+'px'});el.appendChild(c);b.cells.push(c);
    }
    $('blocks').appendChild(el);
  }
  allCells=BLOCKS.flatMap(b=>b.cells);
}
function fitStage(){const w=poster.clientWidth,h=poster.clientHeight;if(!w||!h)return;
  let p=w/390,extra=h/p-HP;if(extra<0){p=h/HP;extra=0}
  extra=Math.round(extra);const r=document.documentElement.style;
  r.setProperty('--p',p.toFixed(4));r.setProperty('--px',((w-390*p)/2).toFixed(1)+'px');r.setProperty('--py','0px');r.setProperty('--ph',(HP+extra)+'px');
  if(extra===lastExtra)return;lastExtra=extra;
  buildMap(extra);for(const el of rigidEls){el.style.top=mapY(+el.dataset.y)+'px';if(el.dataset.h)el.style.height=el.dataset.h+'px'}buildBlocks();
}
let allCells=[],gathered=false;
const poster=$('poster');
addEventListener('resize',fitStage);
(document.fonts?document.fonts.ready:Promise.resolve()).then(()=>{lastExtra=-1;fitStage()});
fitStage();
const reduceMotion=matchMedia('(prefers-reduced-motion: reduce)').matches;
// 픽셀이 무작위로 하나씩 켜지고 꺼짐
function pixels(on,span=700){revealed=revealed||on;allCells.forEach(c=>{c.style.transitionDelay=(Math.random()*span|0)+'ms';c.classList.toggle('on',on)})}
function gather(){gathered=true;pixels(false,450)}           // 촬영하기: 사진이 픽셀로 흩어짐
function scatter(){gathered=false;pixels(true,800)}          // 홈으로 돌아오면 다시 픽셀로 채워짐
requestAnimationFrame(()=>pixels(true,reduceMotion?0:900));
/* ---------- 홈: 화면 안팎을 자유롭게 날아다니는 바람 하나 ----------
   깊이: 사진(맨 뒤) < 바람(뒤) < 글자 상자·촬영하기 버튼 < 바람(앞). 뒤로 지나갈 때는 상자에 가려짐 */
(()=>{
  const cv=$('wind'),x=cv.getContext('2d');
  const mkc=()=>{const c=document.createElement('canvas');return[c,c.getContext('2d')]};
  const [offB,oB]=mkc(),[offF,oF]=mkc();
  let W=0,H=0,ML=0,R=.6;
  function size(){const m=document.querySelector('main').getBoundingClientRect();W=m.width;H=innerHeight;ML=m.left;
    Object.assign(cv.style,{left:ML+'px',width:W+'px',height:H+'px'});cv.width=offB.width=offF.width=W*R|0;cv.height=offB.height=offF.height=H*R|0}
  addEventListener('resize',size);size();
  let A=null,B=null;texReady.then(()=>{A=TEX.w6||TEX.w5;B=TEX.w2||TEX.w5||A});
  const seed=Math.random()*100,rnd=(a,b)=>a+Math.random()*(b-a);
  let px=-220,py=H*.3,ang=.15,trail=[],last=performance.now(),mode='go',goal=null,orbit=null,sinceWrap=0;
  const ctaRect=()=>{const r=$('start').getBoundingClientRect();return{x:r.left-ML,y:r.top,w:r.width,h:r.height}};
  function nextGoal(){
    sinceWrap++;const r=Math.random();
    if(sinceWrap>=2&&r<.45){mode='toCta';sinceWrap=0;const c=ctaRect();goal=[c.x+c.w*rnd(.1,.3),c.y-70];return}
    mode='go';
    if(r<.75)goal=[rnd(.08,.92)*W,rnd(.08,.8)*H];          // 화면 안 어딘가
    else{const s=Math.random()<.5?-1:1;goal=[W/2+s*W*rnd(.8,1),rnd(.1,.9)*H]} // 화면 밖으로 잠깐 나감
  }
  nextGoal();
  function move(t,dt){
    const sp=.13*dt; // 항상 같은 속도
    const turn=(want,limPerMs)=>{const d=Math.atan2(Math.sin(want-ang),Math.cos(want-ang)),lim=limPerMs*dt;ang+=Math.max(-lim,Math.min(lim,d))};
    if(mode==='orbit'){ // 촬영하기 버튼 둘레의 타원을 따라가는 목표점을 쫓아가며 휘감기 (순간이동 없음)
      const o=orbit,E=th=>[o.cx+o.rx*Math.cos(th),o.cy+o.ry*Math.sin(th)];
      let c=E(o.th);for(let i=0;i<40&&Math.hypot(c[0]-px,c[1]-py)<70;i++){o.th+=o.dir*.05;c=E(o.th)} // 목표점은 항상 70px 앞
      turn(Math.atan2(c[1]-py,c[0]-px),.0032);
      px+=Math.cos(ang)*sp;py+=Math.sin(ang)*sp;
      if(Math.abs(o.th-o.th0)>Math.PI*2.4)nextGoal();
      return py>o.cy?1:-1; // 버튼 아래쪽을 지날 땐 앞, 위쪽은 뒤
    }
    turn(Math.atan2(goal[1]-py,goal[0]-px)+Math.sin(t*.0011+seed)*.55+Math.sin(t*.0029+seed*3)*.2,.0012); // S자로 흔들리며
    px+=Math.cos(ang)*sp;py+=Math.sin(ang)*sp;
    if(Math.hypot(goal[0]-px,goal[1]-py)<110){
      if(mode==='toCta'){const r=ctaRect(),cx=r.x+r.w/2,cy=r.y+r.h/2,rx=r.w/2+26,ry=r.h/2+34,th=Math.atan2((py-cy)/ry,(px-cx)/rx);
        orbit={cx,cy,rx,ry,th,th0:th,dir:Math.cos(ang)>0?1:-1};mode='orbit'}
      else nextGoal();
    }
    return Math.sin(t*.00045+seed)+Math.sin(t*.0011+seed*1.7)*.5>0?1:-1; // 평소엔 앞뒤를 번갈아
  }
  function ribbon(img,P,cum,Lt,hb,alpha,t,ph){
    const n=P.length-1,tw=img.width,th=img.height,ds=4;let k=0;
    for(let d=0;d<Lt;d+=ds){while(k<n-1&&cum[k+1]<d)k++;
      const o=P[k][2]>0?oF:oB;
      const f=(d-cum[k])/((cum[k+1]-cum[k])||1),X=P[k][0]+(P[k+1][0]-P[k][0])*f,Y=P[k][1]+(P[k+1][1]-P[k][1])*f;
      const a0=P[Math.max(0,k-4)],a1=P[Math.min(n,k+4)],a=Math.atan2(a1[1]-a0[1],a1[0]-a0[0]);
      const u=d/Lt,hh=hb*(.3+.7*Math.sin(Math.PI*Math.min(1,u*1.1)))*(.85+.15*Math.sin(u*5+t*.0015+ph));
      o.globalAlpha=alpha*Math.min(1,u*3)*Math.min(1,(1-u)*12);
      o.setTransform(R*Math.cos(a),R*Math.sin(a),-R*Math.sin(a),R*Math.cos(a),R*X,R*Y);
      o.drawImage(img,u*tw,0,Math.max(1,ds/Lt*tw),th,0,-hh/2,ds+1.5,hh)}
  }
  // WebGL: 리본을 끊김 없는 한 장의 메시로 휨 (조각 이어붙이기 대신)
  let WG=null;
  function wgl(){
    if(WG!==null)return WG;WG=false;
    try{const c=document.createElement('canvas'),gl=c.getContext('webgl',{premultipliedAlpha:true,preserveDrawingBuffer:true,alpha:true,antialias:true});if(!gl)return WG;
      const sh=(t,src)=>{const o=gl.createShader(t);gl.shaderSource(o,src);gl.compileShader(o);return o};const pr=gl.createProgram();
      gl.attachShader(pr,sh(gl.VERTEX_SHADER,'attribute vec2 p;attribute vec3 q;uniform vec2 r;varying vec3 v;void main(){v=q;gl_Position=vec4(p.x/r.x*2.0-1.0,1.0-p.y/r.y*2.0,0.0,1.0);}'));
      gl.attachShader(pr,sh(gl.FRAGMENT_SHADER,'precision mediump float;varying vec3 v;uniform sampler2D t;void main(){gl_FragColor=texture2D(t,v.xy)*v.z;}'));
      gl.linkProgram(pr);if(!gl.getProgramParameter(pr,gl.LINK_STATUS))return WG;
      gl.useProgram(pr);gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA);gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL,true);
      const buf=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buf);
      const lp=gl.getAttribLocation(pr,'p'),lq=gl.getAttribLocation(pr,'q');gl.enableVertexAttribArray(lp);gl.enableVertexAttribArray(lq);
      gl.vertexAttribPointer(lp,2,gl.FLOAT,false,20,0);gl.vertexAttribPointer(lq,3,gl.FLOAT,false,20,8);
      const tx=img=>{const t=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,t);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,img);
        for(const[a,b]of[[gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE],[gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE],[gl.TEXTURE_MIN_FILTER,gl.LINEAR],[gl.TEXTURE_MAG_FILTER,gl.LINEAR]])gl.texParameteri(gl.TEXTURE_2D,a,b);return t};
      WG={gl,c,tA:tx(A),tB:tx(B),ur:gl.getUniformLocation(pr,'r')};
    }catch(e){WG=false}
    return WG;
  }
  // 경로를 매끄럽게 다듬고, 곡률 반경보다 폭이 넓어지지 않게 해서 안쪽이 접히지 않도록
  function mesh(T,hb,alpha,t,ph){
    const m=T.length;const P=T.map((_,k)=>{let sx=0,sy=0,c=0;for(let j=Math.max(0,k-6);j<=Math.min(m-1,k+6);j++){sx+=T[j][0];sy+=T[j][1];c++}return[sx/c,sy/c,T[k][2]]});
    const n=m-1,cum=[0];for(let k=1;k<=n;k++)cum.push(cum[k-1]+Math.hypot(P[k][0]-P[k-1][0],P[k][1]-P[k-1][1]));const L=cum[n]||1;
    const N=P.map((_,k)=>{const a=P[Math.max(0,k-2)],b=P[Math.min(n,k+2)];let nx=-(b[1]-a[1]),ny=b[0]-a[0];const l=Math.hypot(nx,ny)||1;return[nx/l,ny/l]});
    let HW=P.map((_,k)=>{const u=cum[k]/L;let h=hb/2*(.3+.7*Math.sin(Math.PI*Math.min(1,u*1.1)))*(.85+.15*Math.sin(u*5+t*.0015+ph));
      const i0=Math.max(0,k-5),i1=Math.min(n,k+5),d0=N[i0],d1=N[i1];let da=Math.acos(Math.max(-1,Math.min(1,d0[0]*d1[0]+d0[1]*d1[1])));
      const rad=(cum[i1]-cum[i0])/(da||1e-4);return Math.min(h,rad*.85)});
    for(let it=0;it<3;it++)HW=HW.map((_,k)=>{let s=0,c=0;for(let j=Math.max(0,k-4);j<=Math.min(n,k+4);j++){s+=HW[j];c++}return Math.min(s/c,HW[k]*1.5)});
    const V=k=>{const u=cum[k]/L,a=alpha*Math.min(1,u*3)*Math.min(1,(1-u)*12),h=HW[k];
      return[[R*(P[k][0]+N[k][0]*h),R*(P[k][1]+N[k][1]*h),u,0,a],[R*(P[k][0]-N[k][0]*h),R*(P[k][1]-N[k][1]*h),u,1,a]]};
    const out={b:[],f:[]};let pv=V(0);
    for(let k=0;k<n;k++){const cv_=V(k+1),arr=P[k][2]>0?out.f:out.b;arr.push(...pv[0],...pv[1],...cv_[0],...pv[1],...cv_[1],...cv_[0]);pv=cv_}
    return out;
  }
  function drawGL(T,HB,t){
    const g=wgl();if(!g)return false;const{gl,c}=g;
    if(c.width!==offB.width||c.height!==offB.height){c.width=offB.width;c.height=offB.height}
    gl.viewport(0,0,c.width,c.height);gl.uniform2f(g.ur,c.width,c.height);
    const mA=mesh(T,HB,1,t,0),mB=mesh(T,HB*.62,1,t,2);
    for(const[lay,o]of[['b',oB],['f',oF]]){gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT);
      for(const[mm,tt]of[[mA,g.tA],[mB,g.tB]]){if(!mm[lay].length)continue;gl.bindTexture(gl.TEXTURE_2D,tt);
        gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(mm[lay]),gl.DYNAMIC_DRAW);gl.drawArrays(gl.TRIANGLES,0,mm[lay].length/5)}
      o.drawImage(c,0,0)}
    return true;
  }
  function soft(src){ // 연기처럼 부드럽게 + 밝은 종이 위에서도 보이는 옅은 그림자
    x.globalAlpha=.3;x.filter=`blur(${14*R}px) brightness(0)`;x.drawImage(src,0,5*R);
    x.globalAlpha=1;x.filter=`blur(${7*R}px)`;x.drawImage(src,0,0);
    x.globalAlpha=1;x.filter=`blur(${2.2*R}px)`;x.drawImage(src,0,0);x.filter='none';
  }
  const boxes=()=>[...document.querySelectorAll('#pz .tbg,#start,#toHistory')].map(e=>{const r=e.getBoundingClientRect();return[r.left-ML,r.top,r.width,r.height]});
  function frame(t){
    requestAnimationFrame(frame);
    const on=$('home').classList.contains('on')&&!document.hidden;cv.classList.toggle('on',on);
    const dt=Math.min(50,t-last);last=t;if(!on||!A)return;
    const dep=reduceMotion?1:move(t,dt);
    const lp=trail[trail.length-1];if(!lp||Math.hypot(px-lp[0],py-lp[1])>3)trail.push([px,py,dep]);
    const LEN=Math.min(700,W*1.7);
    let L=0;for(let k=trail.length-1;k>0;k--){L+=Math.hypot(trail[k][0]-trail[k-1][0],trail[k][1]-trail[k-1][1]);if(L>LEN){trail.splice(0,k-1);break}}
    x.setTransform(1,0,0,1,0,0);x.clearRect(0,0,cv.width,cv.height);
    const P=trail,n=P.length-1;if(n<8)return;
    const cum=[0];for(let k=1;k<=n;k++)cum.push(cum[k-1]+Math.hypot(P[k][0]-P[k-1][0],P[k][1]-P[k-1][1]));
    const Lt=cum[n],HB=Math.min(230,W*.6);
    for(const o of [oB,oF]){o.setTransform(1,0,0,1,0,0);o.clearRect(0,0,offB.width,offB.height)}
    if(!drawGL(P,HB,t)){ribbon(A,P,cum,Lt,HB,1,t,0);ribbon(B,P,cum,Lt,HB*.62,1,t,2)} // WebGL이 없으면 조각 방식으로
    for(const o of [oB,oF]){o.setTransform(1,0,0,1,0,0);o.globalAlpha=1}
    soft(offB);
    // 뒤로 지나가는 부분은 글자 상자·버튼에 가려짐
    x.globalCompositeOperation='destination-out';for(const[bx,by,bw,bh]of boxes())x.fillRect(bx*R,by*R,bw*R,bh*R);
    x.globalCompositeOperation='source-over';
    soft(offF);
  }
  requestAnimationFrame(frame);
})();
let starting=false;
function resetStart(){$('start').disabled=false;$('startLabel').textContent='촬영하기';starting=false}
function enterCamera(){showView('camera');tray.classList.add('empty');$('lens').hidden=false;showActions(false);$('lensLabel').hidden=false;$('status').textContent='';
  note('눌러서 BUBBI를 찾아보세요.');resetStart()}
function start(){
  if(starting)return;starting=true;
  openCamera(); // 누르는 즉시 휴대폰 카메라 (사진들은 뒤에서 폴더로 모임)
  $('start').disabled=true;$('startLabel').textContent='카메라 여는 중…';
  gather();session().catch(()=>{}); // 사진은 픽셀로 흩어지고, 대상 인식 모델도 미리 준비
}
$('start').onclick=start;
function showView(id){for(const v of document.querySelectorAll('.view'))v.classList.toggle('on',v.id===id);scrollTo(0,0)}
function goHome(){
  job++;cancelAnimationFrame(anim);developing=false;showActions(false);
  showView('home');fitStage();requestAnimationFrame(()=>requestAnimationFrame(scatter));
}
$('homeBtn').onclick=goHome;$('histHome').onclick=goHome;
// 블록 사진이 돌아가며 바뀌고, 내가 찾은 Bubbi가 생기면 섞여 나타남
const pool=[...HOME_IMGS];
let poolNext=0;
function thumbOf(canvas){const c=mk(400,500),x=c.getContext('2d');x.drawImage(canvas,M+S*.1,M,S*.8,S,0,0,400,500);return c.toDataURL('image/jpeg',.85)}
function addToGallery(){
  const url=thumbOf(out);pool.unshift(url);if(pool.length>20)pool.pop();
}

/* ---------- BUBBI 히스토리 (이 기기의 IndexedDB에 보관) ---------- */
const DB=(()=>{let p=null;
  const open=()=>p||(p=new Promise((res,rej)=>{const r=indexedDB.open('bubbi',1);
    r.onupgradeneeded=()=>r.result.createObjectStore('shots',{keyPath:'id',autoIncrement:true});
    r.onsuccess=()=>res(r.result);r.onerror=()=>rej(r.error)}));
  const run=async(mode,fn)=>{const db=await open();return new Promise((res,rej)=>{const t=db.transaction('shots',mode),q=fn(t.objectStore('shots'));
    t.oncomplete=()=>res(q&&q.result);t.onerror=()=>rej(t.error)})};
  return{add:r=>run('readwrite',s=>s.add(r)),all:()=>run('readonly',s=>s.getAll()),del:id=>run('readwrite',s=>s.delete(id))}})();
function storeShot(){
  const thumb=thumbOf(out),found=!!st.mask;
  out.toBlob(b=>{if(b)DB.add({blob:b,thumb,found,date:Date.now()}).then(()=>DB.all()).then(galBtn).catch(e=>console.warn('history',e))},'image/jpeg',.9);
}
const fmt=t=>{const d=new Date(t),p=v=>String(v).padStart(2,'0');return`${d.getFullYear()}.${p(d.getMonth()+1)}.${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`};
let urls=[],viewing=null;
async function renderHistory(){
  urls.forEach(u=>URL.revokeObjectURL(u));urls=[];
  let list=[];try{list=(await DB.all())||[]}catch(e){list=[]}
  list.sort((a,b)=>b.date-a.date);
  const grid=$('grid');grid.textContent='';
  $('histCount').textContent=String(list.length).padStart(2,'0');galBtn(list);
  $('empty').classList.toggle('on',!list.length);
  for(const r of list){const u=URL.createObjectURL(r.blob);urls.push(u);
    const it=document.createElement('div');it.className='hitem';
    const ph=document.createElement('button');ph.className='hphoto';ph.setAttribute('aria-label','크게 보기');
    const im=document.createElement('img');im.src=u;im.alt='찾은 BUBBI';im.loading='lazy';ph.append(im);ph.onclick=()=>openViewer(r,u);
    // 사진 우상단 미트볼(⋯) 버튼 → 저장하기 / 삭제
    const mb=document.createElement('button');mb.className='hmore';mb.setAttribute('aria-label','더보기');mb.setAttribute('aria-haspopup','menu');
    mb.innerHTML='<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 10a2 2 0 1 1 0 4 2 2 0 0 1 0-4zM12 10a2 2 0 1 1 0 4 2 2 0 0 1 0-4zM19 10a2 2 0 1 1 0 4 2 2 0 0 1 0-4z" fill="#0A0A0A"/></svg>';
    const mn=document.createElement('div');mn.className='hmenu';mn.setAttribute('role','menu');
    const sv=document.createElement('button');sv.textContent='저장하기';sv.setAttribute('role','menuitem');
    const dl=document.createElement('button');dl.textContent='삭제';dl.className='del';dl.setAttribute('role','menuitem');
    sv.onclick=e=>{e.stopPropagation();closeMenus();saveBlob(r.blob,`bubbi-${stamp()}.jpg`)};
    dl.onclick=async e=>{e.stopPropagation();
      if(!dl.classList.contains('armed')){dl.classList.add('armed');dl.textContent='한 번 더 누르면 삭제';return}
      try{await DB.del(r.id)}catch(err){}closeMenus();renderHistory()};
    mn.append(sv,dl);
    mb.onclick=e=>{e.stopPropagation();const open=it.classList.contains('menu');closeMenus();if(!open)it.classList.add('menu')};
    const sp=document.createElement('span');sp.textContent=fmt(r.date);
    it.append(ph,mb,mn,sp);grid.appendChild(it)}
}
function closeMenus(){for(const m of document.querySelectorAll('.hitem.menu')){m.classList.remove('menu');const d=m.querySelector('.del');d.classList.remove('armed');d.textContent='삭제'}}
document.addEventListener('click',e=>{if(!e.target.closest('.hmenu'))closeMenus()});
function openViewer(r,u){viewing=r;$('viewImg').src=u;$('viewDate').textContent=fmt(r.date);
  const d=$('viewDel');d.classList.remove('armed');d.textContent='삭제';$('viewer').classList.add('on')}
$('viewClose').onclick=()=>{$('viewer').classList.remove('on');viewing=null};
$('viewDel').onclick=async()=>{const d=$('viewDel');
  if(!d.classList.contains('armed')){d.classList.add('armed');d.textContent='한 번 더 누르면 삭제';return}
  try{await DB.del(viewing.id)}catch(e){}
  $('viewer').classList.remove('on');viewing=null;renderHistory()};
$('viewSave').onclick=()=>{if(viewing)saveBlob(viewing.blob,`bubbi-${stamp()}.jpg`)};
// 갤러리 열기: 홈 버튼과 촬영 화면 오른쪽 위 링크
function openGallery(){job++;cancelAnimationFrame(anim);developing=false;showActions(false);showView('history');renderHistory()}
$('toHistory').onclick=openGallery;$('camGallery').onclick=openGallery;$('histGallery').onclick=()=>scrollTo({top:0,behavior:'smooth'});
// 홈 갤러리 버튼: 가장 최근 사진 + 장수
function galBtn(list){list=(list||[]).slice().sort((a,b)=>b.date-a.date);const t=$('galThumb'),c=$('galCount'),ic=$('galIcon');
  if(list.length&&list[0].thumb){t.src=list[0].thumb;t.hidden=false;ic.hidden=true;c.textContent=list.length>99?'99+':list.length;c.hidden=false}
  else{t.hidden=true;ic.hidden=false;c.hidden=true}}
DB.all().then(galBtn).catch(()=>{});
$('histStart').onclick=()=>{showView('home');start()};
// 지난 Bubbi들도 홈의 떠다니는 사진에 섞기
DB.all().then(list=>{(list||[]).sort((a,b)=>b.date-a.date).slice(0,6).reverse().forEach(r=>{if(r.thumb)pool.unshift(r.thumb)})}).catch(()=>{});

/* ---------- 저장 ---------- */
function stamp(){const d=new Date(),p=v=>String(v).padStart(2,'0');return`${d.getFullYear()}${p(d.getMonth()+1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`}
function sheet(src){$('sheetImg').src=src;$('sheet').classList.add('on')}
async function saveBlob(blob,name){
  if(dl){try{await dl.save({filename:name,data:blob});$('status').textContent='저장했어요.';return}
    catch(err){const c=err&&err.code;if(c==='declined'){$('status').textContent='저장을 취소했어요.';return}
      if(c==='rate_limited'){$('status').textContent='잠시 후 다시 눌러 주세요.';return}}}
  const mobile=/iPhone|iPad|Android/i.test(navigator.userAgent);
  // 휴대폰: 공유 시트(사진에 저장) → 안 되면 길게 눌러 저장
  try{const file=new File([blob],name,{type:blob.type||'image/png'});
    if(mobile&&navigator.canShare&&navigator.canShare({files:[file]})){await navigator.share({files:[file]});return}}
  catch(e){if(e&&e.name==='AbortError')return}
  if(window.top===window.self&&!mobile){
    try{const a=document.createElement('a');a.download=name;a.href=URL.createObjectURL(blob);document.body.appendChild(a);a.click();a.remove();$('status').textContent='저장했어요.';return}catch(e){}}
  sheet(URL.createObjectURL(blob))}
$('save').onclick=()=>{
  if(developing)return;cancelAnimationFrame(anim);drawFrame();drawWind(1);
  out.toBlob(blob=>{if(!blob)return sheet(out.toDataURL('image/png'));saveBlob(blob,`bubbi-${stamp()}.png`)},'image/png');
};
$('close').onclick=()=>$('sheet').classList.remove('on');

/* ---------- 시작 ---------- */
}
