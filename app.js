'use strict'
const $=id=>document.getElementById(id)
const audio=$('model'), own=$('own'), msg=$('msg')
const parts=new Map()
async function annotate(btn,w){
 const k=w.toLowerCase().replaceAll('’',"'").replace(/[^a-z']+$/,'')
 const note=document.createElement('span')
 btn.append(note)
 note.textContent='—'
 if(!/^[a-z]/.test(k))return
 try{
 if(!parts.has(k[0]))parts.set(k[0],fetch('./ipa/'+k[0]+'.json').then(r=>r.json()))
 const dict=await parts.get(k[0])
 if(Object.hasOwn(dict,k))note.textContent='/'+dict[k]+'/'
 }catch{}
}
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
audio.onplay=()=>{quietSpeech();own.pause();tick()}
audio.ontimeupdate=audio.onseeked=audio.onpause=sync
audio.onpointerdown=()=>limit=Infinity
audio.onkeydown=()=>limit=Infinity
own.onplay=()=>{quietSpeech();audio.pause()}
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
 annotate(btn,w);btn.onclick=()=>play(i,i)
 $('words').append(btn,' ')
 return btn
 })
 $('input').value=text
 if(['Jenny','Guy'].includes(voice))$('voice').value=voice
 $('source').textContent=voice==='eSpeak NG'?'MẪU • ESPEAK NG • GHÉP TỪ, KHÔNG PHẢI EDGE':'EDGE-TTS · '+voice+' · WORDBOUNDARY'
 msg.textContent='';$('edit').open=false
}
async function run(fn){
 const id=++request
 msg.textContent='Đang tải …'
 try{const data=await fn();if(id===request)load(data)}
 catch(e){if(id===request)msg.textContent=e.message.startsWith('HTTP')?e.message:'Kiểm tra tệp hoặc cấu hình máy chủ. Có thể nghe bằng trình duyệt.'}
}
$('demo').onclick=()=>run(async()=> (await fetch('./demo.json')).json())
$('open').onclick=()=>$('file').click()
$('file').onchange=()=>{
 const f=$('file').files[0];$('file').value=''
 if(f)run(async()=>{if(f.size>8000000)throw Error();return JSON.parse(await f.text())})
}
if(location.origin==='http://127.0.0.1:8791')$('url').value=location.origin+'/tts'
$('make').onclick=()=>run(async()=>{
 const url=new URL($('url').value)
 const headers={'Content-Type':'application/json'}
 if(url.origin!==location.origin){
 if(url.protocol!=='https:'||!$('key').value)throw Error()
 }
 if($('key').value)headers.Authorization='Bearer '+$('key').value
 const res=await fetch(url,{method:'POST',headers,redirect:'error',credentials:'omit',
 body:JSON.stringify({voice:$('voice').value,text:$('input').value,rate:0})})
 if(!res.ok)throw Error('HTTP '+res.status+' · Kiểm tra khóa, hạn mức hoặc dịch vụ.')
 return res.json()
})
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
 quietSpeech();stream=await navigator.mediaDevices.getUserMedia({audio:true})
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
window.addEventListener('pagehide',stop)
$('demo').click()

function quietSpeech(){window.speechSynthesis?.cancel()}
$('quiet').onclick=quietSpeech
$('speak').onclick=()=>{
 const synth=window.speechSynthesis
 if(!synth){msg.textContent='Thiết bị chưa hỗ trợ đọc văn bản.';return}
 audio.pause();own.pause();quietSpeech()
 const u=new SpeechSynthesisUtterance($('input').value)
 u.lang='en-US';u.rate=+$('speed').value
 const v=synth.getVoices().find(v=>/^en[-_]US/i.test(v.lang))
 if(v)u.voice=v
 u.onerror=e=>{if(!['interrupted','canceled'].includes(e.error))msg.textContent='Không đọc được. Kiểm tra giọng tiếng Anh trên máy.'}
 synth.speak(u)
}
