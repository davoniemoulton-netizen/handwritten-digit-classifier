import {parseWeights,predict} from './model.js';
const $=id=>document.getElementById(id), canvas=$('canvas'),ctx=canvas.getContext('2d',{willReadFrequently:true}), size=320;
let weights, drawing=false, last=null;
const rows=Array.from({length:10},(_,i)=>{const el=document.createElement('div');el.className='barrow';el.innerHTML='<span>'+i+'</span><div class="track"><div class="fill"></div></div><span class="val">—</span>'; $('bars').append(el);return el;});
function resetResults(){$('digit').textContent='—';$('confidence').textContent='—';for(const row of rows){row.classList.remove('top');row.querySelector('.fill').style.width='0%';row.querySelector('.val').textContent='—';}$('preview').getContext('2d').clearRect(0,0,28,28);}
function clear(){ctx.fillStyle='white';ctx.fillRect(0,0,size,size);resetResults();$('hint').textContent='Use one digit and keep it well inside the canvas.';}
clear();
function point(e){const r=canvas.getBoundingClientRect();return [(e.clientX-r.left)*size/r.width,(e.clientY-r.top)*size/r.height];}
function stroke(a,b){ctx.lineCap='round';ctx.lineJoin='round';ctx.lineWidth=23;ctx.strokeStyle='#111';ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);ctx.stroke();ctx.fillStyle='#111';ctx.beginPath();ctx.arc(...b,11.5,0,2*Math.PI);ctx.fill();}
canvas.addEventListener('pointerdown',e=>{if(e.button!==0)return;canvas.setPointerCapture(e.pointerId);drawing=true;last=point(e);stroke(last,last);resetResults();});
canvas.addEventListener('pointermove',e=>{if(!drawing)return;const p=point(e);stroke(last,p);last=p;});
for(const ev of ['pointerup','pointercancel','lostpointercapture'])canvas.addEventListener(ev,()=>{drawing=false;last=null;});
$('clear').addEventListener('click',clear);
$('sample').addEventListener('click',()=>{clear();ctx.lineWidth=23;ctx.strokeStyle='#111';ctx.lineCap='round';ctx.lineJoin='round';ctx.beginPath();ctx.moveTo(205,68);ctx.lineTo(114,68);ctx.lineTo(105,155);ctx.bezierCurveTo(225,104,239,250,108,246);ctx.stroke();run();});
function preprocess(){
  const data=ctx.getImageData(0,0,size,size).data;
  const gray=new Uint8Array(size*size);
  for(let i=0;i<gray.length;i++)gray[i]=Math.round(.299*data[i*4]+.587*data[i*4+1]+.114*data[i*4+2]);
  let border=0;for(let i=0;i<size;i++)border+=gray[i]+gray[(size-1)*size+i]+gray[i*size]+gray[i*size+size-1];
  const light=border/(size*4)>127;
  let x0=size,y0=size,x1=-1,y1=-1,max=0;
  const ink=Uint8Array.from(gray,v=>light?255-v:v);
  for(let i=0;i<ink.length;i++){max=Math.max(max,ink[i]);if(ink[i]>55){const x=i%size,y=Math.floor(i/size);x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y);}}
  if(x1<x0||y1<y0||max<55)return null;
  const src=document.createElement('canvas');src.width=size;src.height=size;const sc=src.getContext('2d'), im=sc.createImageData(size,size);
  for(let i=0;i<ink.length;i++){const v=ink[i];im.data.set([v,v,v,255],i*4);}sc.putImageData(im,0,0);
  const sw=x1-x0+1,sh=y1-y0+1,scale=20/Math.max(sw,sh),dw=Math.max(1,Math.round(sw*scale)),dh=Math.max(1,Math.round(sh*scale));
  const c=document.createElement('canvas');c.width=c.height=28;const p=c.getContext('2d',{willReadFrequently:true});p.fillStyle='black';p.fillRect(0,0,28,28);p.imageSmoothingQuality='high';p.drawImage(src,x0,y0,sw,sh,Math.round((28-dw)/2),Math.round((28-dh)/2),dw,dh);
  const pixels=p.getImageData(0,0,28,28).data;
  $('preview').getContext('2d').putImageData(p.getImageData(0,0,28,28),0,0);
  return Uint8Array.from({length:784},(_,i)=>pixels[i*4]);
}
function run(){if(!weights)return;const pixels=preprocess();if(!pixels){resetResults();$('hint').textContent='Draw a digit before predicting.';return;}const probabilities=predict(pixels,weights);const top=probabilities.indexOf(Math.max(...probabilities));$('digit').textContent=top;$('confidence').textContent=(100*probabilities[top]).toFixed(1)+'%';rows.forEach((row,i)=>{row.classList.toggle('top',i===top);row.querySelector('.fill').style.width=100*probabilities[i]+'%';row.querySelector('.val').textContent=(100*probabilities[i]).toFixed(1)+'%';});$('hint').textContent='Prediction complete. Clear or edit your digit to try again.';}
$('predict').addEventListener('click',run);
$('upload').addEventListener('change',async e=>{const f=e.target.files[0];if(!f)return;try{const img=await createImageBitmap(f);clear();const tiny=document.createElement('canvas');tiny.width=tiny.height=8;const tc=tiny.getContext('2d');tc.drawImage(img,0,0,8,8);const rgba=tc.getImageData(0,0,8,8).data;const corners=[0,7,56,63].map(i=>(rgba[4*i]+rgba[4*i+1]+rgba[4*i+2])/3);ctx.fillStyle=corners.reduce((a,b)=>a+b,0)/4>127?'white':'black';ctx.fillRect(0,0,size,size);const s=Math.min(size/img.width,size/img.height),w=img.width*s,h=img.height*s;ctx.drawImage(img,(size-w)/2,(size-h)/2,w,h);img.close();run();}catch{$('hint').textContent='Could not read this image. Try a PNG or JPEG.';}e.target.value='';});
try{const response=await fetch('./weights.bin');if(!response.ok)throw Error('Model unavailable');weights=parseWeights(await response.arrayBuffer());$('status').textContent='Model ready';$('predict').disabled=false;}catch(e){$('status').textContent='Model failed to load';$('hint').textContent='Open using a local web server or GitHub Pages.';}
try{const r=await fetch('./metrics.json');if(r.ok){const m=await r.json();$('accuracy').textContent=(m.accuracy*100).toFixed(2)+'%';$('accuracy').nextElementSibling.textContent='Held-out MNIST accuracy · '+m.total.toLocaleString()+' images';}}catch{}
