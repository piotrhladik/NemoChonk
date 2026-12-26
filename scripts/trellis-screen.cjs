// CPU-only, Node 24. Original screening implementation of arXiv:2611.22019.
// Table 11 coefficients, local histogram quantiles, wrap-constrained second pass.
const fs=require('node:fs'), assert=require('node:assert/strict')
const root='G:/nemochonk_raw/', start=Date.now()
const index=JSON.parse(fs.readFileSync(root+'consolidated.safetensors.index.json')).weight_map
function read(fd,pos,n){
  const b=Buffer.allocUnsafe(n)
  assert.equal(fs.readSync(fd,b,0,n,pos),n)
  return b
}
let last,fd,meta,off
function groupData(key){
  const path=index[key]
  if(path!==last){
    if(fd!==undefined)fs.closeSync(fd)
    fd=fs.openSync(root+path,'r');last=path
    off=8+Number(read(fd,0,8).readBigUInt64LE());meta=JSON.parse(read(fd,8,off-8))
  }
  const [a,b]=meta[key].data_offsets
  return read(fd,off+a,b-a)
}
const pairs={'28':[0x7a00,0xbd00],'38':[0x6100,0x6100],'210':[0x41c0,0x41c0],'310':[0x8a80,0x9540]}
function trellis(k,l){
  const [a,b]=pairs[''+k+l], n=1<<l,r=1<<k,m=n/r
  const sym=Array.from({length:n},(_,i)=>(((a*i)&65535)>>10)+(((b*i)&65535)>>10))
  const hist=Array(127).fill(0)
  for(const s of sym){hist[s]++;hist[126-s]++}
  // Integrate standard Gaussian by midpoint quadrature at 0.001 sigma.
  const table=new Int8Array(64)
  let cdf=0,x=-5,below=0
  for(let i=0;i<63;i++){
    const p=(below+hist[i]/2)/(2*n)
    while(cdf<p){cdf+=Math.exp(-x*x/2)*.0003989422804014327;x+=.001}
    table[i]=Math.max(-127,Math.round(36*x));below+=hist[i]
  }
  const levels=sym.map(s=>(s<=63?table[s]:-table[126-s])/36)
  const back=new Uint16Array(64*m),cost=new Float64Array(m),next=new Float64Array(m)
  return function(x,scale){
    cost.fill(0)
    let anchor
    for(let pass=0;pass<2;pass++){
      if(pass){cost.fill(Infinity);cost[anchor]=0}
      for(let t=0;t<64;t++){
        next.fill(Infinity)
        for(let state=0;state<n;state++){
          const d=x[t]-levels[state]*scale, dest=state>>k
          const v=cost[state&(m-1)]+d*d
          if(v<next[dest]){next[dest]=v;back[t*m+dest]=state}
        }
        cost.set(next)
      }
      if(!pass)anchor=cost.indexOf(Math.min(...cost))
    }
    let node=anchor
    const stream=new Uint8Array(64)
    for(let t=63;t>=0;t--){
      const state=back[t*m+node]
      stream[t]=state&(r-1);node=state&(m-1)
    }
    assert.equal(node,anchor)
    let err=0
    for(let t=0;t<64;t++){
      let state=0
      for(let j=0;j*k<l;j++)state|=stream[(t+j)%64]<<(k*j)
      err+=(x[t]-levels[state&(n-1)]*scale)**2
    }
    assert(Math.abs(err-cost[anchor])<1e-8)
    return err
  }
}
const coders=[trellis(2,8),trellis(2,10),trellis(3,8),trellis(3,10)]
const lut=[0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6]
const pack=fs.openSync('models/nemochonk-nano-95b-fwht64.nchonk','r')
const u64=i=>Number(read(pack,i,8).readBigUInt64LE())
const dir=JSON.parse(read(pack,u64(56),u64(64)))
const sum=x=>x.reduce((s,v)=>s+v*v,0)
for(const tier of ['Vram','RamCold']) for(const part of ['w1','w2']){
  let energy=0,errors=Array(6).fill(0),blocks=0,underflow=0
  for(const layer of [5,21,43]){
    const entries=dir.filter(e=>e.tier===tier&&e.name.startsWith('layers.'+layer+'.experts.')&&e.name.endsWith('.'+part+'.weight')).slice(0,2)
    assert.equal(entries.length,2)
    for(const {name} of entries){
      const b=groupData(name),s=groupData(name+'_scale')
      for(let j=0;j<64;j++){
        const row=(j*61+layer)%4096,col=((j*7+layer)%12)*64
        const x=Array.from({length:64},(_,i)=>{
          const pos=part==='w1'?row*768+col+i:(col+i)*4096+row
          return lut[(b[pos>>1]>>((pos&1)*4))&15]*2**(s[pos>>5]-127)
        })
        const e=sum(x);energy+=e;blocks++
        if(!e)continue
        let scale=Math.f16round(Math.max(...x.map(Math.abs))/3)
        if(!scale)underflow++
        const codes=()=>x.map(v=>scale?Math.sign(v)*Math.min(3,Math.round(Math.abs(v)/scale)):0)
        for(let t=0;t<2 && scale;t++){
          const q=codes()
          scale=Math.f16round(q.reduce((z,v,i)=>z+v*x[i],0)/sum(q))
        }
        errors[0]+=sum(codes().map((v,i)=>v*scale-x[i]))
        for(let d=1;d<64;d*=2)for(let i=0;i<64;i+=2*d)for(let j=i;j<i+d;j++){
          const a=x[j],b=x[j+d];x[j]=a+b;x[j+d]=a-b
        }
        for(let i=0;i<64;i++)x[i]/=8
        const rms=Math.sqrt(e/64)
        const q=x.map(v=>(v<0?-1:1)*(Math.abs(v)<rms*.9815988?.45278004:1.5104176))
        const sc=Math.f16round(q.reduce((z,v,i)=>z+v*x[i],0)/sum(q))
        errors[1]+=sum(q.map((v,i)=>v*sc-x[i]))
        coders.forEach((encode,i)=>errors[i+2]+=encode(x,Math.f16round(rms)))
      }
    }
  }
  assert(errors.every(v=>Number.isFinite(v)&&v>0))
  console.log('[measured]',tier,part,blocks,'Q3_scale_underflow',underflow,'groups g64 SQNR dB Q3fit HLMfit C2L8 C2L10 C3L8 C3L10',...errors.map(e=>(10*Math.log10(energy/e)).toFixed(5)))
}
console.log('elapsed_ms',Date.now()-start)
