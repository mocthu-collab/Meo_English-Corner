'use strict'
const $=id=>document.getElementById(id)
const audio=$('model'), own=$('own'), msg=$('msg')
let words=[],buttons=[],ends=[],limit=Infinity,frame,selected=-1,request=0
function sync(){
 const t=audio.currentTime
 const i=words.findIndex(([,a,b])=>t>=a&&t<b)
 if(i!==selected){
 buttons[selected]?.classList.remove('active')
 buttons[i]?.classList.add('active')
 selected=i
 
 }
 if(t>=limit&&!audio.paused){limit=Infinity;audio.pause()}
}
function tick(){cancelAnimationFrame(frame);sync();if(!audio.paused)frame=requestAnimationFrame(tick)}
audio.onplay=()=>{own.pause();tick()}
audio.ontimeupdate=audio.onseeked=audio.onpause=sync
audio.onpointerdown=()=>limit=Infinity
audio.onkeydown=()=>limit=Infinity
own.onplay=()=>{audio.pause()}
$('speed').onchange=()=>audio.playbackRate=Number($('speed').value)
function play(i,j){
 limit=words[j][2]
 audio.currentTime=words[i][1]
 audio.play().catch(()=>msg.textContent='Hãy nhấn phát.')
}
$('sentence').onclick=()=>{
 if(!words.length)return
 let i=words.findLastIndex(w=>w[1]<=audio.currentTime+.001)
 i=Math.max(0,i)
 let a=i,b=i
 while(a&&!ends[a-1])a--
 while(b<words.length-1&&!ends[b])b++
 play(a,b)
}
function load(data){
 if(!['Guy','Jenny','af_heart','am_michael'].includes(data.voice))throw Error()
 const {words:list,text,voice,mp3}=data
 if(typeof text!=='string'||text.length>1200||!Array.isArray(list)||!list.length||list.length>2000||
 !list.every(([w,a,b],i)=>typeof w==='string'&&w.length&&Number.isFinite(a)&&Number.isFinite(b)&&a>=0&&b>a&&(!i||a>=list[i-1][1])))throw Error()
 const bytes=Uint8Array.from(atob(mp3),c=>c.charCodeAt(0))
 if(!bytes.length)throw Error()
 audio.pause();limit=Infinity;selected=-1
 for(const a of [$('download'),$('save')])URL.revokeObjectURL(a.href)
 audio.src=$('download').href=URL.createObjectURL(new Blob([bytes],{type:'audio/mpeg'}))
 $('save').href=URL.createObjectURL(new Blob([JSON.stringify(data)],{type:'application/json'}))
 audio.defaultPlaybackRate=audio.playbackRate=+$('speed').value
 words=list;ends=[];$('words').replaceChildren()
 let pos=0,sentenceRow=null;
 buttons=words.map(([w],i)=>{
 const btn=document.createElement('button')
 const index=text.indexOf(w,pos)
 let suffix=''
 if(index>=0){
 pos=index+w.length
 suffix=text.slice(pos).match(/^[.,!?;:…]*/)[0]
 pos+=suffix.length
 }
 ends.push(/[.!?…]/.test(w+suffix))
 btn.dataset.spelling=w+suffix
 annotateSegment(btn,w);btn.onclick=()=>play(i,i)
 if(!sentenceRow||ends[i-1]){sentenceRow=put($('words'),'div','','speech-sentence')}
 sentenceRow.append(btn,' ')
 return btn
 })
 $('input').value=text
 if(['af_heart','am_michael'].includes(voice))$('voice').value=voice
 const kokoro=data.source==='Kokoro'
 const name=({af_heart:'Heart',am_michael:'Michael'})[voice]||voice
 $('source').textContent=(kokoro?'Kokoro · trên thiết bị':data.source==='Azure Speech'?'Azure Speech':'Edge-TTS')+' · '+name
 $('timingNote').textContent=kokoro?(data.timing==='estimated-mixed'?'Mốc dự đoán theo từ/cụm; một số đoạn chỉ theo cụm':'Mốc theo từ dự đoán từ thời lượng âm vị của Kokoro'):'Chạm từ để nghe lại'
 msg.textContent='';lesson=data;$('oldMessage').hidden=true; $('draft').value=text;$('preview').replaceChildren();$('player').hidden=$('rateBox').hidden=false; $('mpstatus').textContent=''; updateFilmLesson(name); showTab(0)
}
async function run(fn,tab=0){
 const id=++request
 msg.textContent=$('mpstatus').textContent='Đang tải …'
 try{const data=await fn();if(id===request){load(data);if(tab!==0)showTab(tab)}}
 catch(e){if(id===request){msg.textContent=$('mpstatus').textContent='Không mở được bài đã lưu. Hãy chọn đúng tệp JSON của app.';if(tab===2)$('filmStatus').textContent=msg.textContent}}
}

$('open').onclick=()=>$('file').click()
$('file').onchange=()=>{
 const f=$('file').files[0];$('file').value=''
 if(f)run(async()=>{if(f.size>8000000)throw Error();return JSON.parse(await f.text())})
}
let worker=null,pending=null;
function resetWorker(){worker?.terminate();worker=null;}
function generate(text,voice,rate){
 return new Promise((resolve,reject)=>{
  if(!worker){
   worker=new Worker('./kokoro-worker.js?v=1',{type:'module'});
   worker.onerror=()=>{const p=pending;pending=null;resetWorker();p?.reject(Error('Thiết bị chưa chạy được Kokoro. Thử trình duyệt khác hoặc máy tính.'))};
   worker.onmessage=e=>{
    const d=e.data;
    if(d.type==='progress'){const notice=d.message.replace(/model/gi,'giọng đọc').replace(' (~18 MB)','').replace(' trên thiết bị','').replace('Kokoro','giọng đọc');msg.textContent=$('mpstatus').textContent=notice;return}
    const p=pending;pending=null;
    if(d.type==='result')p?.resolve(d.data);
    else if(d.type==='error')p?.reject(Error(d.message));
   };
  }
  pending={resolve,reject};
  worker.postMessage({text,voice,rate});
 });
}
$('cancel').onclick=()=>{const p=pending;pending=null;resetWorker();p?.reject(Error('Đã hủy tạo âm thanh.'))};
async function createLesson(forVideo=false){
 const text=$('input').value;
 if(!text.trim()){msg.textContent=$('mpstatus').textContent='Cần nhập văn bản tiếng Anh.';return}
 const voice=$('voice').value,rate=+$('rate').value;
 $('make').disabled=$('makeWithVideo').disabled=true;$('cancel').hidden=false;
 const id=++request;
 msg.textContent=$('mpstatus').textContent='Đang chuẩn bị giọng đọc…';
 try{
  const data=await generate(text,voice,rate);
  if(id===request){
   if(data.source!=='Kokoro'||data.voice!==voice)throw Error('Kết quả giọng đọc không hợp lệ.');
   load(data);
   if(forVideo){showTab(2);await exportLesson();}
  }
 }catch(e){if(id===request)msg.textContent=$('mpstatus').textContent=String(e.message).slice(0,260)}
 finally{$('make').disabled=$('makeWithVideo').disabled=false;$('cancel').hidden=true}
}
$('make').onclick=()=>createLesson(false);
$('makeWithVideo').onclick=()=>createLesson(true);
let movieURL='',movieAbort=null,movieSequence=0;
function clearMovie(){
 ++movieSequence;movieAbort?.abort();movieAbort=null;
 const v=$('filmPreview');v.pause();v.removeAttribute('src');v.load();v.hidden=true;
 if(movieURL)URL.revokeObjectURL(movieURL);movieURL='';
 $('filmDownload').removeAttribute('href');$('filmDownload').hidden=true;
 $('filmEmpty').hidden=false;$('filmProgress').hidden=true;$('filmCancel').hidden=true;$('filmHelp').hidden=true;
}
function updateFilmLesson(voiceName){
 clearMovie();$('filmStatus').textContent='';
 $('film').value=lesson.text;$('filmName').textContent=voiceName+' · Bài đang luyện';
 $('filmAudio').src=audio.src;$('filmAudio').hidden=false;$('prepare').disabled=false;
}
$('filmNew').onclick=()=>{
 $('input').value=$('draft').value||$('input').value;showTab(1);
};
$('filmOpen').onclick=()=>$('filmFile').click();
$('filmFile').onchange=()=>{
 const f=$('filmFile').files[0];$('filmFile').value='';
 if(f)run(async()=>{if(f.size>8000000)throw Error();return JSON.parse(await f.text())},2);
};
$('filmAudio').onplay=()=>{audio.pause();own.pause();$('filmPreview').pause()};
$('filmPreview').onplay=()=>{$('filmAudio').pause();audio.pause();own.pause()};
$('filmCancel').onclick=()=>movieAbort?.abort();
const videoDefaults={English:'#000000',IPA:'#c05b83',Background:'#fff8e7',Frame:'#84c29b'};
function selectedColors(){return Object.fromEntries(Object.keys(videoDefaults).map(key=>[key,$('video'+key).value]))}
$('resetVideoColors').onclick=()=>{for(const [key,value] of Object.entries(videoDefaults))$('video'+key).value=value;$('colorNote').textContent='Đã về màu mặc định.'};
for(const key of Object.keys(videoDefaults))$('video'+key).oninput=()=>{$('colorNote').textContent='Màu được áp dụng khi tạo video.'};
async function exportLesson(){
 if(!lesson||movieAbort)return;
 clearMovie();const id=movieSequence;const ctrl=new AbortController();movieAbort=ctrl;
 const source=lesson,palette=selectedColors();
 $('filmStatus').textContent='Đang chuẩn bị video…';
 $('filmProgress').value=0;$('filmProgress').hidden=false;$('filmCancel').hidden=false;$('prepare').disabled=true;
 $('filmAudio').pause();audio.pause();own.pause();
 let ac=null;
 try{
  const Context=window.AudioContext||window.webkitAudioContext;
  if(!Context)throw Error('Thiết bị chưa hỗ trợ xử lý video.');
  ac=new Context({sampleRate:48000});if(ac.state==='suspended')ac.resume().catch(()=>{});
  if(!pending)resetWorker(); // Release the big voice model before video encoding on phones.
  let pos=0;
  const items=source.words.map(([w,a,b])=>{
   const index=source.text.indexOf(w,pos);let suffix='';
   if(index>=0){pos=index+w.length;suffix=source.text.slice(pos).match(/^[.,!?;:…]*/)[0];pos+=suffix.length}
   const display=w+suffix;
   return {a,b,cells:display.split(/\s+/).filter(Boolean).map(word=>({word,ipa:segmentIPA(word)||'—'}))};
  });
  const {createPracticeMP4}=await import('./mp4-export.js?v=1');
  const notify=(x,label)=>{if(id===movieSequence){$('filmProgress').value=x;$('filmStatus').textContent=label}};
  const blob=await createPracticeMP4(source.mp3,items,{ac,signal:ctrl.signal,notify,palette});
  if(id!==movieSequence||ctrl.signal.aborted)return;
  movieURL=URL.createObjectURL(blob);
  $('filmPreview').src=movieURL;$('filmPreview').hidden=false;
  $('filmDownload').href=movieURL;$('filmDownload').hidden=false;$('filmEmpty').hidden=true;
  $('filmProgress').value=1;$('filmStatus').textContent='Video đã sẵn sàng!';
 }catch(e){
  if(id===movieSequence){
   $('filmStatus').textContent=ctrl.signal.aborted?'Đã hủy tạo video.':(e?.userMessage||'Thiết bị chưa tạo được MP4. Hãy thử trình duyệt hoặc máy tính khác.');
   if(!ctrl.signal.aborted&&!/Màu chữ khó đọc|Khung từ quá giống/.test($('filmStatus').textContent))$('filmHelp').hidden=false;
  }
 }finally{
  ac?.close().catch(()=>{});
  if(id===movieSequence){movieAbort=null;$('filmProgress').hidden=true;$('filmCancel').hidden=true;$('prepare').disabled=!lesson}
 }
}
let rec,timer
const record=$('record')
function stop(){
 clearTimeout(timer)
 if(rec?.state==='recording')rec.stop()
 rec?.stream.getTracks().forEach(t=>t.stop())
 record.classList.remove('on');record.textContent='●  Thu âm'
}
record.onclick=async()=>{
 if(rec?.state==='recording'){stop();return}
 let stream
 record.disabled=true
 try{
 audio.pause();own.pause()
 stream=await navigator.mediaDevices.getUserMedia({audio:true})
 const mimeType=['audio/webm;codecs=opus','audio/mp4','audio/ogg;codecs=opus'].find(x=>MediaRecorder.isTypeSupported?.(x))
 rec=new MediaRecorder(stream,mimeType?{mimeType}:undefined)
 const chunks=[],r=rec
 r.ondataavailable=e=>{if(e.data.size)chunks.push(e.data)}
 r.onerror=()=>{stop();$('mic').textContent='Lỗi thu âm.'}
 r.onstop=()=>{
 if(r===rec)stop()
 if(!chunks.length){$('mic').textContent='Chưa có bản thu.';return}
 URL.revokeObjectURL(own.src)
 own.src=URL.createObjectURL(new Blob(chunks,{type:r.mimeType||chunks[0].type}))
 own.hidden=false;$('mic').textContent='Nhấn phát từng bản để so sánh.'
 }
 r.start();timer=setTimeout(stop,120000)
 record.textContent='■  Dừng';record.classList.add('on');$('mic').textContent='Đang thu • tối đa 2 phút'
 }catch{stream?.getTracks().forEach(t=>t.stop());$('mic').textContent='Kiểm tra HTTPS, quyền mic và MediaRecorder.'}
 finally{record.disabled=false}
}
window.addEventListener('pagehide',()=>{stop();resetWorker();clearMovie()})



initSeven()
