// Node 24, no HIP. Calibrate a file-only R2 placement proposal, never a production route table.
const fs=require('node:fs'),assert=require('node:assert/strict')
const root='G:/nemochonk_raw/'
const index=JSON.parse(fs.readFileSync(root+'consolidated.safetensors.index.json')).weight_map
const hist=JSON.parse(fs.readFileSync('models/zipf_counts_2k.json'))
const lut=[0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6]
const cache=new Map()
function read(fd,offset,n){
  const b=Buffer.allocUnsafe(n)
  assert.equal(fs.readSync(fd,b,0,n,offset),n)
  return b
}
function slice(name,offset,n){
  const path=index[name]
  if(!cache.has(path)){
    const fd=fs.openSync(root+path,'r'),size=Number(read(fd,0,8).readBigUInt64LE())
    cache.set(path,{fd,base:8+size,h:JSON.parse(read(fd,8,size))})
  }
  const {fd,base,h}=cache.get(path),[a,b]=h[name].data_offsets
  assert(offset+n<=b-a)
  return read(fd,base+a+offset,n)
}
function sample(name,row){
  const packed=slice(name,row*384,384),s=slice(name+'_scale',row*24,24)
  let lm=0,q3=0,energy=0
  const v=new Float64Array(64)
  for(let block=0;block<12;block++){
    let m=0,ss=0
    for(let i=0;i<64;i++){
      const j=block*64+i
      const a=lut[(packed[j>>1]>>((j&1)*4))&15]*2**(s[j>>5]-127)
      v[i]=a;ss+=a*a;m=Math.max(m,Math.abs(a))
    }
    energy+=ss
    if(!ss)continue
    let scale=Math.f16round(m/3)
    for(let t=0;t<3;t++){
      let a=0,b=0
      for(let i=0;i<64;i++){
        const x=Math.abs(v[i]),c=scale?Math.min(3,Math.round(x/scale)):0
        if(t===2)q3+=(x-c*scale)**2
        a+=x*c;b+=c*c
      }
      if(b)scale=Math.f16round(a/b)
    }
    for(let d=1;d<64;d*=2)for(let j=0;j<64;j+=2*d)for(let i=j;i<j+d;i++){
      const x=v[i],y=v[i+d];v[i]=x+y;v[i+d]=x-y
    }
    let a=0,b=0
    const th=Math.sqrt(ss)*.9815988
    for(const x of v){
      const c=Math.abs(x)<th?.45278004:1.5104176
      a+=Math.abs(x)*c/8;b+=c*c
    }
    const fit=Math.f16round(a/b)
    lm+=Math.max(0,ss-2*a*fit+b*fit*fit)
  }
  return {lm,q3,energy}
}
// For fixed counts an exchange argument orders F before Q by F-Q.
// Cold items can be anywhere. Find the best split via prefix/suffix top-k sums.
function prefix(a,key,k){
  const heap=[],out=[-Infinity]
  let sum=0
  for(const item of a){
    const x=item[key]
    if(heap.length<k||heap[0]<x){
      if(heap.length===k){
        sum-=heap[0];heap[0]=heap.pop()
        for(let i=0;;){
          let j=i*2+1
          if(j>=heap.length)break
          if(j+1<heap.length&&heap[j+1]<heap[j])j++
          if(heap[j]>=heap[i])break
          ;[heap[i],heap[j]]=[heap[j],heap[i]];i=j
        }
      }
      let i=heap.length;heap.push(x);sum+=x
      while(i>0){
        const j=(i-1)>>1
        if(heap[j]<=x)break
        heap[i]=heap[j];i=j
      }
      heap[i]=x
    }
    out.push(heap.length===k?sum:-Infinity)
  }
  return out
}
function assign(items,nf,nq){
  const a=items.slice().sort((x,y)=>(y.F-y.Q)-(x.F-x.Q)),n=a.length
  const p=prefix(a,'F',nf),s=prefix(a.slice().reverse(),'Q',nq)
  let best=-Infinity,cut=-1
  for(let i=nf;i<=n-nq;i++){
    const score=p[i]+s[n-i]
    if(score>best){best=score;cut=i}
  }
  const full=a.slice(0,cut).sort((a,b)=>b.F-a.F).slice(0,nf)
  const q=a.slice(cut).sort((a,b)=>b.Q-a.Q).slice(0,nq)
  const check=full.reduce((z,x)=>z+x.F,0)+q.reduce((z,x)=>z+x.Q,0)
  assert(Math.abs(best-check)<1e-7*Math.max(1,Math.abs(check)))
  return {full,q,best}
}
for(let seed=0;seed<32;seed++){
  const a=Array.from({length:6},(_,i)=>({F:(seed*i+5*i)%17,Q:(seed+3*i*i)%13}))
  let best=-Infinity
  for(let x=0;x<729;x++){
    const t=x.toString(3).padStart(6,'0').split('')
    if(t.filter(k=>k==='1').length===2&&t.filter(k=>k==='2').length===2)
      best=Math.max(best,t.reduce((z,k,i)=>z+(k==='1'?a[i].F:k==='2'?a[i].Q:0),0))
  }
  assert.equal(assign(a,2,2).best,best)
}
const shrink=process.argv.includes('--shrink')
const all=[],layers=Object.keys(hist).map(Number),start=Date.now()
assert.equal(layers.length,28)
for(const l of layers){
  assert.equal(hist[l].length,512)
  for(let e=0;e<512;e++){
    const name='layers.'+l+'.experts.'+e+'.w1.weight'
    const row=(l*157+e*31)%4096
    const w=sample(name,row)
    const blind=sample(name,(row+(shrink?1019:2053))%4096)
    const n=hist[l][e]
    all.push({l,e,n,F:w.lm*n,Q:(w.lm-w.q3)*n,c:blind.lm*n,q:blind.q3*n})
  }
}
const total=all.reduce((z,x)=>z+x.n,0)
const fm=all.reduce((z,x)=>z+x.F,0)/total,qm=all.reduce((z,x)=>z+x.Q,0)/total
if(shrink)for(const x of all){
  x.F=.1*x.F+.9*fm*x.n
  x.Q=.1*x.Q+.9*qm*x.n
}
const plan=assign(all,24*28,178*28)
function score(full,q){
  const f=new Set(full),t=new Set(q)
  return all.reduce((z,x)=>z+(f.has(x)?0:t.has(x)?x.q:x.c),0)
}
const ordered=layers.map(l=>all.filter(x=>x.l===l).sort((a,b)=>b.n-a.n))
const base=score(ordered.flatMap(a=>a.slice(0,24)),ordered.flatMap(a=>a.slice(24,202)))
const control=assign(all.map(x=>({...x,F:x.n,Q:x.n*.6})),24*28,178*28)
const match=x=>all[layers.indexOf(x.l)*512+x.e]
const freq=score(control.full.map(match),control.q.map(match))
const tested=score(plan.full,plan.q)
const output=layers.map(layer=>({layer,full:plan.full.filter(x=>x.l===layer).map(x=>x.e),q3:plan.q.filter(x=>x.l===layer).map(x=>x.e)}))
assert(output.every(x=>new Set([...x.full,...x.q3]).size===x.full.length+x.q3.length))
console.log('[measured] brute_force_checks=32 W1 held-out row weighted SSE uniform_zipf='+base+' global_zipf='+freq+' global_distortion='+tested)
console.log('[measured] hot_counts',output.map(x=>x.full.length+x.q3.length).join(','),'elapsed_ms',Date.now()-start)
fs.writeFileSync(shrink?'target/r2-plan-shrink.json':'target/r2-plan.json',JSON.stringify({scope:'W1 proxy only',shrink,output},null,2))
