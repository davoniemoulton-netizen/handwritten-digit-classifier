/* Inference for DigitCNN, using the original float32 PyTorch weights. */
export function parseWeights(buffer) {
  if (buffer.byteLength !== 1686568) throw Error("Unexpected model size");
  const data=new Float32Array(buffer);
  const sizes=[288,32,18432,64,401408,128,1280,10];
  let offset=0;
  return sizes.map(n=>{const section=data.subarray(offset,offset+n);offset+=n;return section;});
}
function convPool(x,c,h,w,oc,k,b) {
  const outH=h/2,outW=w/2;
  const out=new Float32Array(oc*outH*outW);
  for(let o=0;o<oc;o++) for(let y=0;y<outH;y++) for(let p=0;p<outW;p++){
    let max=0;
    for(let dy=0;dy<2;dy++) for(let dx=0;dx<2;dx++){
      const yy=y*2+dy,xx=p*2+dx;
      let sum=b[o];
      for(let i=0;i<c;i++) for(let ky=0;ky<3;ky++){
        const iy=yy+ky-1;if(iy<0||iy>=h)continue;
        for(let kx=0;kx<3;kx++){
          const ix=xx+kx-1;if(ix<0||ix>=w)continue;
          sum+=x[(i*h+iy)*w+ix]*k[((o*c+i)*3+ky)*3+kx];
        }
      }
      if(sum>max)max=sum;
    }
    out[(o*outH+y)*outW+p]=max;
  }
  return out;
}
function linear(x,rows,b,relu=false) {
  return Float32Array.from(b,(v,i)=>{let sum=v;for(let j=0;j<x.length;j++)sum+=rows[i*x.length+j]*x[j];return relu?Math.max(0,sum):sum;});
}
export function predict(pixels,weights) {
  if(pixels.length!==784)throw Error("Expected a 28 × 28 grayscale image");
  const [w1,b1,w2,b2,w3,b3,w4,b4]=weights;
  const x=Float32Array.from(pixels,v=>(v/255-0.1307)/0.3081);
  const a=convPool(x,1,28,28,32,w1,b1);
  const h=convPool(a,32,14,14,64,w2,b2);
  const logits=linear(linear(h,w3,b3,true),w4,b4);
  const max=Math.max(...logits);
  const e=Array.from(logits,v=>Math.exp(v-max));const sum=e.reduce((a,b)=>a+b,0);
  return e.map(v=>v/sum);
}
