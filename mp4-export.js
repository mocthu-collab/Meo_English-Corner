import * as M from './video-m.js';
const W=960,H=540,FPS=24,MAX_SECS=120;
let registered=false,fontReady=null;
function issue(message){const e=new Error(message);e.userMessage=message;return e}
function aborted(signal){if(signal.aborted)throw new DOMException('Aborted','AbortError')}
async function fonts(){
 if(!fontReady)fontReady=Promise.all([
  new FontFace('MeoVideo','url(./DejaVuSans.ttf)',{weight:'400'}).load(),
  new FontFace('MeoVideo','url(./DejaVuSans-Bold.ttf)',{weight:'700'}).load()
 ]).then(list=>{for(const f of list)document.fonts.add(f)});
 await fontReady;
}
function rrect(ctx,x,y,w,h,r=10){
 ctx.beginPath();ctx.roundRect(x,y,w,h,r);
}
const DEFAULT={English:'#000000',IPA:'#c05b83',Background:'#fff8e7',Frame:'#84c29b'};
function paletteFor(user={}){
 const safe={};
 for(const [key,value] of Object.entries(DEFAULT)){const proposed=user[key];safe[key]=typeof proposed==='string'&&/^#[0-9a-f]{6}$/i.test(proposed)?proposed:value}
 function lum(hex){const rgb=[1,3,5].map(i=>parseInt(hex.slice(i,i+2),16)/255).map(v=>v<=.04045?v/12.92:((v+.055)/1.055)**2.4);return .2126*rgb[0]+.7152*rgb[1]+.0722*rgb[2]}
 function contrast(x,y){const a=lum(x),b=lum(y);return (Math.max(a,b)+.05)/(Math.min(a,b)+.05)}
 if(contrast(safe.English,safe.Background)<3||contrast(safe.IPA,safe.Background)<3)throw issue('Màu chữ khó đọc trên nền này. Hãy chọn màu chữ tương phản hơn.');
 if(contrast(safe.Frame,safe.Background)<1.2)throw issue('Khung từ quá giống màu nền. Hãy chọn màu khung dễ thấy hơn.');
 return safe;
}
function makeDraw(canvas,items,palette){
 const ctx=canvas.getContext('2d',{alpha:false});
 if(!ctx)throw issue('Thiết bị chưa tạo được khung hình.');
 const pages=[],byItem=new Map();
 function sizeCell(cell,scale,index){
  const en=Math.floor(48*scale),ipa=Math.floor(32*scale);
  let e=en,k=ipa;
  function fit(txt,px,weight){while(px>16){ctx.font=weight+' '+px+'px MeoVideo';if(ctx.measureText(txt).width<=824*scale)break;px--}return px}
  e=fit(cell.word,e,'700');k=fit(cell.ipa,k,'400');
  ctx.font='700 '+e+'px MeoVideo';const a=ctx.measureText(cell.word).width;
  ctx.font='400 '+k+'px MeoVideo';const b=ctx.measureText(cell.ipa).width;
  return {...cell,index,e,k,width:Math.max(a,b)+28*scale};
 }
 function wrap(cells,scale){
  let rows=[],row=[],width=0;const gap=9*scale,avail=856;
  for(const c of cells){
   if(row.length&&width+gap+c.width>avail){rows.push(row);row=[];width=0}
   if(row.length)width+=gap;row.push(c);width+=c.width;
  }
  if(row.length)rows.push(row);
  return rows;
 }
 function addNormal(ids){
  if(!ids.length)return;
  const all=ids.map(i=>sizeCell(items[i].cells[0],1,i));
  const rows=wrap(all,1);
  while(rows.length){
   const lines=rows.splice(0,2);const page={rows:lines,scale:1,coarse:false};const at=pages.length;
   for(const c of lines.flat())byItem.set(c.index,at);
   pages.push(page);
  }
 }
 let normal=[];
 for(let i=0;i<items.length;i++){
  const item=items[i];
  if(item.cells.length===1){normal.push(i);continue}
  addNormal(normal);normal=[];
  let page=null;
  for(const scale of [1,.85,.7,.58,.5]){
   const rows=wrap(item.cells.map(c=>sizeCell(c,scale,i)),scale);
   if(rows.length*132*scale<=355){page={rows,scale,coarse:true};break}
  }
  if(!page)throw issue('Một đoạn rất dài chưa có mốc từng từ. Hãy chia thành câu ngắn để video dễ đọc.');
  byItem.set(i,pages.length);pages.push(page);
 }
 addNormal(normal);
 if(!pages.length)throw issue('Bài chưa có lời đọc.');
 return function draw(t){
  let active=-1,current=0;
  for(let i=0;i<items.length;i++){
   if(t>=items[i].a)current=i;
   if(t>=items[i].a&&t<items[i].b){active=i;current=i;break}
  }
  const pi=byItem.get(current)??0,page=pages[pi],scale=page.scale;
  ctx.fillStyle=palette.Background;ctx.fillRect(0,0,W,H);
  ctx.textAlign='center';ctx.textBaseline='middle';
  ctx.font='700 25px MeoVideo';ctx.fillStyle=palette.English;ctx.fillText('Góc luyện nói tiếng Anh',480,51);
  if(page.coarse&&active>=0){rrect(ctx,28,92,904,374,22);ctx.strokeStyle=palette.Frame;ctx.lineWidth=6;ctx.stroke()}
  const rowH=132*scale,gap=9*scale,allH=page.rows.length*rowH;
  let y=279-allH/2;
  for(const row of page.rows){
   const rw=row.reduce((a,c)=>a+c.width,0)+gap*(row.length-1);let x=(W-rw)/2;
   for(const c of row){
    const isActive=c.index===active&&!page.coarse;
    if(isActive){rrect(ctx,x,y+4*scale,c.width,rowH-8*scale,12*scale);ctx.strokeStyle=palette.Frame;ctx.lineWidth=6;ctx.stroke()}
    ctx.fillStyle=palette.English;ctx.font='700 '+c.e+'px MeoVideo';ctx.fillText(c.word,x+c.width/2,y+42*scale);
    ctx.fillStyle=palette.IPA;ctx.font='400 '+c.k+'px MeoVideo';ctx.fillText(c.ipa,x+c.width/2,y+94*scale);
    x+=c.width+gap;
   }
   y+=rowH;
  }
  ctx.fillStyle=palette.English;ctx.font='400 18px MeoVideo';ctx.fillText((page.coarse?'Mốc theo cụm · ':'')+(pi+1)+' / '+pages.length,480,500);
 };
}
async function verify(blob,seconds){
 if(!blob.size)throw Error('Empty MP4');
 const input=new M.Input({formats:[M.MP4],source:new M.BlobSource(blob)});
 try{
  const v=await input.getPrimaryVideoTrack(),a=await input.getPrimaryAudioTrack();
  if(v?.codec!=='avc'||a?.codec!=='aac'||Math.abs(await input.computeDuration()-seconds)>.35)throw Error('MP4 incomplete');
 }finally{input.dispose()}
}
async function viaCodecs(canvas,pcm,draw,notify,signal){
 if(!globalThis.VideoEncoder||!(await M.canEncodeVideo('avc',{width:W,height:H,bitrate:2500000})))throw Error('No AVC encoder');
 const audioOpts={sampleRate:pcm.sampleRate,numberOfChannels:pcm.numberOfChannels,bitrate:96000};
 if(!registered && !(await M.canEncodeAudio('aac',audioOpts))){
  (await import('./video-a.js')).registerAacEncoder();registered=true;
 }
 aborted(signal);
 const target=new M.BufferTarget(),output=new M.Output({format:new M.Mp4OutputFormat(),target});
 const v=new M.CanvasSource(canvas,{codec:'avc',bitrate:2500000,keyFrameInterval:2});
 const a=new M.AudioBufferSource({codec:'aac',bitrate:96000});
 output.addVideoTrack(v,{frameRate:FPS});output.addAudioTrack(a);
 await output.start();
 try{
  aborted(signal);await a.add(pcm);a.close();
  const n=Math.max(1,Math.round(pcm.duration*FPS));
  for(let i=0;i<n;i++){
   aborted(signal);draw(i/FPS);await v.add(i/FPS,1/FPS);
   if(i%6===0){notify(.1+.85*i/n,'Đang tạo MP4… '+Math.round(i/n*100)+'%');await new Promise(r=>setTimeout(r,0))}
  }
  aborted(signal);notify(.97,'Đang hoàn tất video…');await output.finalize();
  return new Blob([target.buffer],{type:'video/mp4'});
 }catch(e){await output.cancel().catch(()=>{});throw e}
}
async function viaRecorder(canvas,pcm,draw,notify,signal,ac){
 if(!window.MediaRecorder||!canvas.captureStream)throw Error('No recorder');
 const type=['video/mp4;codecs="avc1.42001f,mp4a.40.2"','video/mp4;codecs=avc1,mp4a.40.2','video/mp4'].find(t=>MediaRecorder.isTypeSupported(t));
 if(!type)throw Error('No MP4 recorder');
 if(ac.state!=='running'){
  await Promise.race([ac.resume().catch(()=>{}),new Promise(r=>setTimeout(r,1500))]);
  if(ac.state!=='running')throw issue('Chạm Tạo MP4 + IPA thêm một lần để cho phép trình duyệt phát âm thanh.');
 }
 aborted(signal);
 const dst=ac.createMediaStreamDestination(),src=ac.createBufferSource();
 src.buffer=pcm;src.connect(dst);draw(0);
 const stream=canvas.captureStream(FPS);stream.addTrack(dst.stream.getAudioTracks()[0]);
 let recorder;
 try{
  recorder=new MediaRecorder(stream,{mimeType:type,videoBitsPerSecond:2500000,audioBitsPerSecond:96000});
  return await new Promise((ok,no)=>{
   const chunks=[];let frame=0,timer=0,done=false;
   function cleanup(){cancelAnimationFrame(frame);clearTimeout(timer);signal.removeEventListener('abort',cancel)}
   function finish(error,blob){if(done)return;done=true;cleanup();error?no(error):ok(blob)}
   const cancel=()=>{if(recorder.state!=='inactive')recorder.stop();finish(new DOMException('Aborted','AbortError'))};
   signal.addEventListener('abort',cancel,{once:true});
   recorder.onerror=()=>finish(Error('Recording failed'));
   recorder.ondataavailable=e=>{if(e.data.size)chunks.push(e.data)};
   recorder.onstop=()=>finish(signal.aborted?new DOMException('Aborted','AbortError'):null,new Blob(chunks,{type:'video/mp4'}));
   recorder.start();src.start();const start=ac.currentTime;
   function tick(){
    if(done||recorder.state==='inactive')return;
    const t=ac.currentTime-start;if(t>=pcm.duration){recorder.stop();return}
    draw(t);notify(.1+.85*t/pcm.duration,'Đang ghi video… '+Math.round(t/pcm.duration*100)+'%');frame=requestAnimationFrame(tick);
   }
   timer=setTimeout(()=>{if(recorder.state!=='inactive')recorder.stop();finish(Error('Recording timed out'))},(pcm.duration+12)*1000);
   tick();
  });
 }finally{
  try{src.stop()}catch{}src.disconnect();stream.getTracks().forEach(t=>t.stop());
 }
}
export async function createPracticeMP4(mp3,items,{ac,signal,notify,palette}){
 const colors=paletteFor(palette);
 if(!Array.isArray(items)||!items.length||items.some(x=>!Number.isFinite(x.a)||!Number.isFinite(x.b)||x.a<0||x.b<=x.a||!x.cells.length))throw issue('Bài chưa có dữ liệu thời gian đọc.');
 aborted(signal);notify(.02,'Đang đọc âm thanh…');
 const raw=Uint8Array.from(atob(mp3),c=>c.charCodeAt(0));
 let pcm;try{pcm=await ac.decodeAudioData(raw.buffer)}catch{throw issue('Không đọc được âm thanh của bài.')}
 if(!pcm.duration||pcm.duration>MAX_SECS)throw issue('Video tối đa 2 phút. Hãy chia bài thành từng đoạn để tạo video.');
 if(items.some(x=>x.b>pcm.duration+.35))throw issue('Mốc đọc không khớp âm thanh. Hãy tạo lại giọng đọc.');
 await fonts();aborted(signal);
 const canvas=document.createElement('canvas');canvas.width=W;canvas.height=H;
 const draw=makeDraw(canvas,items,colors);
 let blob;
 try{blob=await viaCodecs(canvas,pcm,draw,notify,signal);await verify(blob,pcm.duration)}
 catch(e){
  aborted(signal);
  try{blob=await viaRecorder(canvas,pcm,draw,notify,signal,ac);await verify(blob,pcm.duration)}
  catch(e2){aborted(signal);if(e2.userMessage)throw e2;throw issue('Thiết bị chưa hỗ trợ xuất MP4 có tiếng. Hãy mở bài trên trình duyệt hoặc máy khác.')}
 }
 aborted(signal);return blob;
}
