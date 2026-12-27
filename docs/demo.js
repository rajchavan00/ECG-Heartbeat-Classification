/* Inference for the fitted StandardScaler + LogisticRegression and PyTorch CNN. */
function softmax(values) {
  const high = Math.max(...values);
  const exp = values.map(v => Math.exp(v - high));
  const sum = exp.reduce((a,b) => a+b, 0);
  return exp.map(v => v/sum);
}
function linearScores(x, model) {
  const logits = model.coef.map((weights,k) => weights.reduce((sum,w,i) =>
    sum + w*(x[i]-model.mean[i])/model.scale[i], model.intercept[k]));
  return softmax(logits.length === 1 ? [0, logits[0]] : logits);
}
function cnnScores(x, model, weights) {
  function param(name) {
    const [offset,length] = model.offsets[name];
    return weights.subarray(offset,offset+length);
  }
  function norm(v, layer, channel) {
    const i=channel;
    return Math.max(0,(v-param(layer+'.running_mean')[i]) /
      Math.sqrt(param(layer+'.running_var')[i]+1e-5)*param(layer+'.weight')[i]+param(layer+'.bias')[i]);
  }
  let signal=x, width=187, channels=1;
  for (const [layer,out,kernel] of [[0,16,7],[4,32,5],[8,64,5],[12,96,3]]) {
    const w=param(layer+'.weight'), nextWidth=Math.floor(width/2);
    const pooled=new Float32Array(out*nextWidth);
    for(let c=0;c<out;c++) for(let t=0;t<nextWidth*2;t++) {
      let sum=0;
      for(let j=0;j<channels;j++) for(let k=0;k<kernel;k++){
        const pos=t+k-(kernel>>1);
        if(pos>=0 && pos<width) sum+=signal[j*width+pos]*w[(c*channels+j)*kernel+k];
      }
      const p=c*nextWidth+(t>>1);
      pooled[p]=Math.max(pooled[p],norm(sum,layer+1,c));
    }
    signal=pooled; width=nextWidth; channels=out;
  }
  function dense(input,layer) {
    const w=param(layer+'.weight');
    return Array.from(param(layer+'.bias'),(bias,i)=>input.reduce((v,a,j)=>v+a*w[i*input.length+j],bias));
  }
  return softmax(dense(dense(signal,17).map((v,i)=>norm(v,18,i)),21));
}
if(typeof module!=="undefined") module.exports={linearScores,cnnScores};
if(typeof document!=="undefined"){
const widget=document.getElementById('playground');
const find=id=>document.getElementById(id);
const cache=new Map();
let revision=0, activeTask, current, exampleKey;
async function asset(path,binary=false){
  if(!cache.has(path)) cache.set(path,fetch(path).then(async r=>{
    if(!r.ok) throw Error('Model download failed. Try again.');
    return binary?new Float32Array(await r.arrayBuffer()):r.json();
  }).catch(e=>{cache.delete(path);throw e}));
  return cache.get(path);
}
async function draw(){
  const ticket=++revision, task=activeTask, model=find('liveModel').value;
  find('wave').replaceChildren();find('scores').replaceChildren();
  find('prediction').textContent='Loading model…';
  try {
    const data=await asset(task+'.json');
    if(ticket!==revision)return;
    if(current!==data){
      current=data;
      find('beat').replaceChildren(...data.examples.map((ex,i)=>new Option(ex.label,String(i))),new Option('Paste a beat','custom'));
      exampleKey=null;
    }
    const key=find('beat').value;
    const custom=key==='custom';
    find('pasteBox').hidden=!custom;
    if(key!==exampleKey){find('samples').value='';exampleKey=key;}
    let x;
    if(custom){
      const raw=find('samples').value.trim();
      const parts=raw.includes(',')?raw.split(',').map(s=>s.trim()):raw.split(/\s+/);
      if(parts.length!==187||parts.some(s=>!s||!Number.isFinite(Number(s))||Math.abs(Number(s))>1e6)) throw Error('Enter exactly 187 finite benchmark amplitudes, each within ±1,000,000. Omit the label.');
      x=parts.map(Number);
    }else{x=data.examples[Number(key)].x}
    const w=model==='cnn'?await asset(task+'.bin',true):null;
    if(ticket!==revision)return;
    const p=w?cnnScores(x,data,w):linearScores(x,data);
    const winner=p.indexOf(Math.max(...p));
    find('prediction').textContent='Predicted '+data.labels[winner]+' · '+(100*p[winner]).toFixed(2)+'% model score'+(custom?'':'  |  Synthetic example');
    const low=Math.min(...x),high=Math.max(...x);
    const points=x.map((a,i)=>(48+i*538/186).toFixed(1)+','+(105-(a-low)/(high-low||1)*79).toFixed(1)).join(' ');
    find('wave').innerHTML='<svg viewBox="0 0 600 138" role="img" aria-label="ECG waveform, amplitude by sample, 0 to 186"><path d="M48 20V106H586" fill="none" stroke="#afc5cc"/><polyline fill="none" stroke="#087d76" stroke-width="2.4" points="'+points+'"/><g fill="#42596b" font-size="12"><text x="4" y="25">'+high.toFixed(2)+'</text><text x="4" y="106">'+low.toFixed(2)+'</text><text x="48" y="128">0</text><text x="268" y="128">Sample</text><text x="562" y="128">186</text></g></svg>';
    find('scores').innerHTML=data.labels.map((l,i)=>'<div class="liveBar"><b>'+l+'</b><progress aria-label="'+l+' score" max="1" value="'+p[i]+'"></progress><span>'+(p[i]*100).toFixed(2)+'%</span></div>').join('');
  }catch(e){if(ticket===revision)find('prediction').textContent=e.message}
}
window.liveTask=key=>{activeTask=key;draw()};
find('liveModel').onchange=find('beat').onchange=find('samples').oninput=draw;
find('rerun').onclick=draw;
}
