import * as ort from './ort.wasm.min.mjs';
import {createBart,createG2P,createTagger,createTokenizer,Lexicon,normalize} from './misaki.js';
import {Mp3Encoder} from './lamejs.js';
ort.env.wasm.numThreads=1;
ort.env.wasm.wasmPaths=new URL('./',import.meta.url).href;
const MODEL='https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX-timestamped/resolve/dd4401a9add81ac692d20e240d22ec9dda82cc29/onnx/model_quantized.onnx';
const HASH='c0c02b3299fd97c34ea92a98e6d41eaa1a739c8f77bf685aac34bd7b34c1132c';
const MODEL_SIZE=92361055;
let session=null, vocab=null, g2p=null, voices=new Map(), busy=false;
const tell=(message)=>postMessage({type:'progress',message});
async function fetchFile(name,binary=false){
 const r=await fetch(new URL(name,import.meta.url),{credentials:'omit'});
 if(!r.ok)throw Error('Không tải được dữ liệu '+name);
 return binary?r.arrayBuffer():r.json();
}
async function verified(buf){
 if(buf.byteLength!==MODEL_SIZE)throw Error('Tệp model tải chưa đầy đủ.');
 if(!crypto.subtle)throw Error('Cần mở trang bằng HTTPS.');
 const sha=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',buf)),x=>x.toString(16).padStart(2,'0')).join('');
 if(sha!==HASH)throw Error('Tệp model kiểm tra không khớp.');
}
async function loadModel(){
 let cache=null;try{cache=await caches.open('meo-kokoro-82m-q8-v1')}catch{}
 if(cache){
  try{
   const found=await cache.match(MODEL);
   if(found)try{const buf=await found.arrayBuffer();await verified(buf);tell('Model đã có trong bộ nhớ trình duyệt.');return buf}catch{await cache.delete(MODEL)}
  }catch{cache=null}
 }
 tell('Đang tải model 92 MB lần đầu…');
 const r=await fetch(MODEL,{credentials:'omit',referrerPolicy:'no-referrer'});
 if(!r.ok)throw Error('Không tải được model Kokoro (HTTP '+r.status+'). Thử lại sau.');
 if(!r.body)throw Error('Trình duyệt không hỗ trợ tải model.');
 const reader=r.body.getReader(), data=new Uint8Array(MODEL_SIZE);
 let received=0,last=0;
 for(;;){
  const {done,value}=await reader.read();if(done)break;
  if(received+value.length>MODEL_SIZE){await reader.cancel();throw Error('Kích thước model không đúng.')}
  data.set(value,received);received+=value.length;
  if(Date.now()-last>250){tell('Đang tải model: '+Math.floor(received/1048576)+' / 88 MiB (~92 MB)');last=Date.now()}
 }
 await verified(data.buffer);
 if(cache)try{await cache.put(MODEL,new Response(data,{headers:{'Content-Type':'application/octet-stream'}}))}catch{}
 return data.buffer;
}
async function init(){
 if(session&&g2p)return;
 tell('Đang khởi tạo dữ liệu phát âm Mỹ (~18 MB)…');
 if(!g2p){
  const [tok,tag,gold,silver,manifest,weights,v]=await Promise.all([
   fetchFile('spacy-tokenizer.json'),fetchFile('tagger.json'),fetchFile('us_gold.json'),fetchFile('us_silver.json'),fetchFile('bart-us.json'),fetchFile('bart-us.bin',true),fetchFile('tokenizer.json')]);
  const tokenize=createTokenizer(tok),tagPOS=createTagger(tag),convert=createG2P({lexicon:new Lexicon({gold,silver,british:false}),fallback:createBart(manifest,new Float32Array(weights))});
  vocab=v.model.vocab;
  g2p=text=>{const toks=tokenize(normalize(text)),tags=tagPOS(toks.map(t=>t.text));return convert(toks.map((t,i)=>({...t,tag:tags[i]})))};
 }
 if(!session){let buffer=await loadModel();tell('Đang khởi động Kokoro trên thiết bị…');session=await ort.InferenceSession.create(buffer,{executionProviders:['wasm'],graphOptimizationLevel:'all'});buffer=null;}
}
function bytesTo64(buf){let s='';for(let i=0;i<buf.length;i+=16384)s+=String.fromCharCode(...buf.subarray(i,i+16384));return btoa(s)}
function encode(waves){
 const enc=new Mp3Encoder(1,24000,64),frames=[],size={n:0};
 for(const wave of waves)for(let i=0;i<wave.length;i+=1152){const pcm=Int16Array.from(wave.subarray(i,i+1152),x=>Math.round(Math.max(-1,Math.min(1,x))*32767));const b=enc.encodeBuffer(pcm);if(b.length){frames.push(b);size.n+=b.length}}
 const tail=enc.flush();frames.push(tail);size.n+=tail.length;const out=new Uint8Array(size.n);let at=0;for(const f of frames){out.set(f,at);at+=f.length}return bytesTo64(out);
}
const ids=phon=>[...phon].filter(c=>Object.hasOwn(vocab,c));
function prepare(text){
 const item=g2p(text);
 const groups=[];let seq=[],pos=0,wellAligned=normalize(text)===text,covered='';
 // Use the same context-aware phonemes used by synthesis, never word-length estimates.
 for(const t of item.tokens){
  const phones=ids(t.phonemes??''),a=seq.length;
  seq.push(...phones);const b=seq.length;
  const word=t.text;
  if(phones.length && /[\p{L}\p{N}]/u.test(word)){
   const index=text.indexOf(word,pos);
   if(index<0||/[\p{L}\p{N}]/u.test(text.slice(pos,index)))wellAligned=false;
   else pos=index+word.length;
   groups.push({word,a,b});
   covered+=word;
  }else if(word&&(/[\p{L}\p{N}]/u.test(word)||(phones.length&&!/^[;:,.!?—…"()“” ]+$/u.test(phones.join('')))))wellAligned=false;
  if(t.whitespace)seq.push(' ');
 }
 while(seq.at(-1)===' ')seq.pop();
 const expected=ids(item.phonemes).join('');
 if(seq.join('')!==expected){wellAligned=false;seq=ids(item.phonemes)}
 if(/[\p{L}\p{N}]/u.test(text.slice(pos))||!groups.length)wellAligned=false;
 return {text,seq,groups:wellAligned?groups:[],fine:wellAligned};
}
function partition(text){
 const sentences=typeof Intl.Segmenter==='function'?[...new Intl.Segmenter('en',{granularity:'sentence'}).segment(text)].map(x=>x.segment.trim()).filter(Boolean):text.match(/[^.!?]+[.!?]*/g)||[text];
 const result=[];
 function add(part){
  let p=prepare(part);
  if(p.seq.length<=380){if(p.seq.length>0)result.push(p);return}
  let split=part.lastIndexOf(' ',Math.floor(part.length/2));if(split<=0)split=part.indexOf(' ',Math.floor(part.length/2));
  if(split<=0)throw Error('Một cụm quá dài, hãy chia thành nhiều từ hoặc câu.');
  add(part.slice(0,split).trim());add(part.slice(split+1).trim());
 }
 for(const s of sentences)add(s);
 if(!result.length)throw Error('Không tìm thấy nội dung có thể đọc.');
 return result;
}
async function synth(text,voice,percent){
 if(!['af_heart','am_michael'].includes(voice))throw Error('Giọng không hợp lệ.');
 if(typeof text!=='string'||!text.trim()||text.length>1200||!/[A-Za-z]/.test(text))throw Error('Nhập văn bản tiếng Anh, tối đa 1200 ký tự.');
 if(![-30,-15,0,15].includes(percent))throw Error('Tốc độ không hợp lệ.');
 await init();
 if(!voices.has(voice))voices.set(voice,new Float32Array(await fetchFile(voice+'.bin',true)));
 const allVoice=voices.get(voice),works=partition(text.trim()),waves=[],words=[];let samples=0,coarse=0;
 for(let j=0;j<works.length;j++){
  const p=works[j];tell('Đang đọc đoạn '+(j+1)+' / '+works.length+' trên máy…');
  const tokens=[0,...p.seq.map(c=>vocab[c]),0],style=allVoice.slice(p.seq.length*256,(p.seq.length+1)*256);
  const out=await session.run({input_ids:new ort.Tensor('int64',BigInt64Array.from(tokens,BigInt),[1,tokens.length]),
   style:new ort.Tensor('float32',style,[1,256]),speed:new ort.Tensor('float32',new Float32Array([1+percent/100]),[1])});
  const wave=out.waveform.data,frames=Array.from(out.durations.data,n=>Math.max(1,Math.round(Number(n))));
  if(!wave.length||wave.length>24e3*120||!frames.every(Number.isFinite))throw Error('Model trả dữ liệu không hợp lệ.');
  const cum=[0];for(const d of frames)cum.push(cum.at(-1)+d);
  const base=samples/24000;
  if(p.fine&&frames.length===tokens.length&&cum.at(-1)*600===wave.length){
   // Token 0 is leading padding. Model durations sum exactly to waveform length; MP3 delay and acoustic boundaries are approximate.
   for(const g of p.groups){const a=base+cum[g.a+1]/40,b=base+cum[g.b+1]/40;if(b>a)words.push([g.word,a,b])}
  }else{
   coarse++;words.push([p.text,base,base+wave.length/24000]);
  }
  samples+=wave.length;waves.push(wave);
 }
 tell('Đang mã hóa MP3 trên thiết bị…');
 return {source:'Kokoro',voice,rate:percent,text:text.trim(),words,mp3:encode(waves),timing:coarse?'estimated-mixed':'estimated-token',sampleCount:samples,coarse};
}
self.onmessage=async e=>{
 if(busy)return;busy=true;
 try{const data=await synth(e.data.text,e.data.voice,e.data.rate);postMessage({type:'result',data})}
 catch(err){postMessage({type:'error',message:String(err.message||err).slice(0,260)})}
 finally{busy=false}
};
