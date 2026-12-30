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
 let pos=0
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
 btn.textContent=w+suffix
 annotateSegment(btn,w);btn.onclick=()=>play(i,i)
 $('words').append(btn,' ')
 return btn
 })
 $('input').value=text
 if(['af_heart','am_michael'].includes(voice))$('voice').value=voice
 const kokoro=data.source==='Kokoro'
 const name=({af_heart:'Heart',am_michael:'Michael'})[voice]||voice
 $('source').textContent=(kokoro?'Kokoro · trên thiết bị':data.source==='Azure Speech'?'Azure Speech':'Edge-TTS')+' · '+name
 $('timingNote').textContent=kokoro?(data.timing==='estimated-mixed'?'Mốc dự đoán theo từ/cụm; một số đoạn chỉ theo cụm':'Mốc theo từ dự đoán từ thời lượng âm vị của Kokoro'):'Chạm từ để nghe lại'
 msg.textContent='';lesson=data;$('oldMessage').hidden=true; $('draft').value=text;$('preview').replaceChildren();$('player').hidden=$('rateBox').hidden=$('prepare').disabled=false; $('film').textContent=text; $('mpstatus').textContent=''; showTab(0)
}
async function run(fn){
 const id=++request
 msg.textContent=$('mpstatus').textContent='Đang tải …'
 try{const data=await fn();if(id===request)load(data)}
 catch(e){if(id===request)msg.textContent=$('mpstatus').textContent=/^(HTTP|Cần|URL|Máy chủ)/.test(e.message)?e.message:'Kiểm tra tệp JSON hoặc URL, mạng và cấu hình máy chủ.'}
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
    if(d.type==='progress'){msg.textContent=$('mpstatus').textContent=d.message;return}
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
$('make').onclick=()=>{
 const text=$('input').value;
 if(!text.trim()){msg.textContent=$('mpstatus').textContent='Cần nhập văn bản tiếng Anh.';return}
 const voice=$('voice').value,rate=+$('rate').value;
 $('make').disabled=true;$('cancel').hidden=false;
 const id=++request;
 msg.textContent=$('mpstatus').textContent='Đang khởi tạo Kokoro…';
 generate(text,voice,rate).then(data=>{
  if(id===request){if(data.source!=='Kokoro'||data.voice!==voice)throw Error('Kết quả Kokoro không hợp lệ.');load(data)}
 }).catch(e=>{if(id===request)msg.textContent=$('mpstatus').textContent=String(e.message).slice(0,260)})
 .finally(()=>{$('make').disabled=false;$('cancel').hidden=true});
};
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
window.addEventListener('pagehide',()=>{stop();resetWorker()})



initSeven()
