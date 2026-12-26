// Node 24, CPU only. One 512-coefficient working tile. No model execution.
const fs=require('node:fs'),assert=require('node:assert/strict')
const root='G:/nemochonk_raw/', start=Date.now(), f=Math.fround
const hot=process.argv.includes('--hot')
function read(fd,pos,n){
  const b=Buffer.allocUnsafe(n)
  assert.equal(fs.readSync(fd,b,0,n,pos),n)
  return b
}
const u64=(fd,i)=>Number(read(fd,i,8).readBigUInt64LE())
const pack=fs.openSync('models/nemochonk-nano-95b.nchonk','r')
const dir=JSON.parse(read(pack,u64(pack,56),u64(pack,64)))
const index=JSON.parse(fs.readFileSync(root+'consolidated.safetensors.index.json')).weight_map
let last,fd,meta,off
function raw(key){
  const path=index[key]
  if(path!==last){
    if(fd!==undefined)fs.closeSync(fd)
    fd=fs.openSync(root+path,'r');last=path
    off=8+u64(fd,0);meta=JSON.parse(read(fd,8,off-8))
  }
  const [a,b]=meta[key].data_offsets
  return read(fd,off+a,b-a)
}
const lut=[0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6]
function H(x){
  for(let d=1;d<64;d*=2)for(let i=0;i<64;i+=2*d)for(let j=i;j<i+d;j++){
    const a=x[j],b=x[j+d];x[j]=a+b;x[j+d]=a-b
  }
  for(let i=0;i<64;i++)x[i]/=8
}
const a=new Float32Array(64),h=a.slice(),c=a.slice()
function lm(x,refit=false){
  let ss=0
  for(let i=0;i<64;i++)ss=f(ss+f(x[i]*x[i]))
  const rms=f(Math.sqrt(ss/64)),inv=rms?f(1/rms):0
  let num=0,den=0
  for(let i=0;i<64;i++){
    const z=f(x[i]*inv)
    c[i]=z<f(-.9815988)?-1.5104176:z<0?-.45278004:z<f(.9815988)?.45278004:1.5104176
    num=f(num+f(x[i]*c[i]));den=f(den+f(c[i]*c[i]))
  }
  const scale=Math.f16round(refit?f(num/den):rms)
  let err=0
  for(let i=0;i<64;i++)err+=(x[i]-f(scale*c[i]))**2
  return err
}
function matrix(e){
  const k=e.name,w2=k.includes('.w2.'),b=raw(k),s=raw(k+'_scale')
  const q=hot?null:read(pack,e.offset,786432),sb=hot?Buffer.alloc(0):read(pack,e.offset+786432,98304)
  const scales=new Float16Array(sb.buffer,sb.byteOffset,sb.length/2)
  const res={v2:0,LM:0,HLM:0,Hfit:0,B64:0,B256:0,E3:0,D3:0,D3fit:0}
  const pair=new Float32Array(128)
  let energy=0,zeros=0,n=0
  // Full matrix in W1 row / W2 column order.
  let g1=0,g2=0,g3=0,base=0
  for(let row=0;row<4096;row++){
    for(let col=0;col<768;col+=64){
      const offset=row*768+col,sc=scales[offset/64]
      let mx=0
      for(let i=0;i<64;i++){
        const j=w2?(col+i)*4096+row:offset+i
        const v=lut[(b[j>>1]>>((j&1)*4))&15]*2**(s[j>>5]-127)
        a[i]=v;energy+=v*v;zeros+=+(v===0);n++;mx=Math.max(mx,Math.abs(v))
        if(hot)continue
        const trit=w2?(q[(offset+i)>>2]>>((i&3)*2))&3:(q[(offset>>2)+(i&15)]>>((i>>4)*2))&3
        assert(trit<3)
        const r=v-(trit-1)*sc,fix=sc?Math.max(-64,Math.min(63,Math.round(r*32/sc)))*sc/32:0
        const gain=r*r-(r-fix)**2
        base+=r*r
        if(gain>g1){g3=g2;g2=g1;g1=gain}else if(gain>g2){g3=g2;g2=gain}else if(gain>g3)g3=gain
      }
      const step=Math.f16round(mx/3)
      for(let i=0;i<64;i++)res.D3+=(a[i]-(step?Math.round(a[i]/step)*step:0))**2
      let fit=step
      for(let it=0;it<2&&fit;it++){
        let num=0,den=0
        for(let i=0;i<64;i++){
          const code=Math.min(3,Math.round(Math.abs(a[i])/fit))
          num+=code*Math.abs(a[i]);den+=code*code
        }
        fit=Math.f16round(num/den)
      }
      for(let i=0;i<64;i++)res.D3fit+=(Math.abs(a[i])-(fit?Math.min(3,Math.round(Math.abs(a[i])/fit))*fit:0))**2
      if(hot)continue
      h.set(a);H(h)
      res.LM+=lm(a);res.HLM+=lm(h);res.Hfit+=lm(h,true)
      pair.set(h,col%128)
      if(col%128){
        let sum=0
        for(let i=0;i<128;i++)sum+=pair[i]**2
        const t=Math.f16round(Math.sqrt(sum/128))
        for(let i=0;i<128;i++){
          const x=Math.abs(pair[i]),y=t*(x>.9815988*t?1.5104176:.45278004)
          res.B256+=(x-y)**2
          res.B64+=(x-(i%4<2?y:.79788456*t))**2
        }
      }
      if((offset+64)%512===0){
        res.v2+=base;res.E3+=base-g1-g2-g3;g1=g2=g3=base=0
      }
    }
  }
  return {energy,zeros,n,res:hot?{D3:res.D3,D3fit:res.D3fit}:res}
}
for(const w of ['w1','w2']){
  let energy=0,zeros=0,n=0,err={},count=0
  for(const layer of [5,21,43]){
    const entries=dir.filter(e=>e.tier===(hot?'Vram':'RamCold')&&e.name.startsWith('layers.'+layer+'.experts.')&&e.name.endsWith('.'+w+'.weight')).slice(0,2)
    assert.equal(entries.length,2)
    for(const e of entries){
      const r=matrix(e);energy+=r.energy;zeros+=r.zeros;n+=r.n;count++
      for(const [k,v] of Object.entries(r.res))err[k]=(err[k]||0)+v
      console.log(e.name,r.n,JSON.stringify(r.res),r.energy)
    }
  }
  for(const k in err){assert(Number.isFinite(err[k])&&err[k]>0);err[k]=+(10*Math.log10(energy/err[k])).toFixed(5)}
  console.log('[measured]',w,count,n,'zeros',zeros/n,'SQNR_dB',JSON.stringify(err))
}
console.log('elapsed_ms',Date.now()-start)
