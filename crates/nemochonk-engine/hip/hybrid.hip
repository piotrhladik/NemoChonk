// K3 L8 diagnostic. Four wave32 trellises per block.
__device__ static float hy_sum(float x){
 for(int d=16;d;d/=2)x+=nce_shfl_xor(x,d,32);
 return x;
}
__device__ static void hy_h(float& a,float& b,int i){
 for(int d=1;d<32;d*=2){
  float u=nce_shfl_xor(a,d,32),v=nce_shfl_xor(b,d,32);
  a=u+((i&d)?-a:a);b=v+((i&d)?-b:b);
 }
 float t=a;a=(t+b)*.125f;b=(t-b)*.125f;
}
__device__ static float hy_mx(const uint8_t* p,const uint8_t* s,int k,int r,bool w2,bool raw){
 int j=w2&&raw?r*4096+k:k*768+r;
 int sc=w2&&!raw?(k/32)*768+r:j/32;
 return fp4_e2m1_to_f32((p[j/2]>>(4*(j%2)))&15)*e8m0_to_f32_dev(s[sc]);
}
__device__ static float hy_level(int state,const signed char* tab){
 int z=2*(((state*0x6100)&65535)>>10);
 return (z<=63?tab[z]:-tab[126-z])*(1.f/36.f);
}
__global__ void hy_pack(const uint8_t* p,const uint8_t* s,uint8_t* dst,__half* ds,
 const signed char* tab,int mode,bool w2,bool raw){
 int i=threadIdx.x&31,g=blockIdx.x*4+threadIdx.x/32,k=g/12,r=(g%12)*64+i;
 float a=hy_mx(p,s,k,r,w2,raw),b=hy_mx(p,s,k,r+32,w2,raw);
 float scale;
 if(mode==1){
  float mx=fmaxf(fabsf(a),fabsf(b));
  for(int d=16;d;d/=2)mx=fmaxf(mx,nce_shfl_xor(mx,d,32));
  scale=__half2float(__float2half(mx/3));
  int ca=0,cb=0;
  for(int it=0;it<3;it++){
   float inv=scale>0?1.f/scale:0;
   ca=max(-3,min(3,(int)roundf(a*inv)));
   cb=max(-3,min(3,(int)roundf(b*inv)));
   if(it<2){
    float den=hy_sum(float(ca*ca+cb*cb)),num=hy_sum(a*ca+b*cb);
    scale=__half2float(__float2half(den>0?num/den:0.f));
   }
  }
  for(int j=0;j<2;j++){
   unsigned bits=0;
   for(int t=0;t<8;t++)bits|=nce_shfl((j?cb:ca)+3,(i&3)*8+t,32)<<(3*t);
   if(i<4)for(int t=0;t<3;t++)dst[g*24+12*j+3*i+t]=bits>>(8*t);
  }
 }else{
  hy_h(a,b,i);
  scale=__half2float(__float2half(sqrtf(hy_sum(a*a+b*b)/64)));
  __shared__ uint8_t path[64][128];
  float levels[8];
  for(int j=0;j<8;j++)levels[j]=hy_level(i*8+j,tab)*scale;
  int anchor=0;
  for(int pass=0;pass<2;pass++){
   float cost=(!pass||i==anchor)?0:1.e30f;
   #pragma unroll 1
   for(int t=0;t<64;t++){
    float x=nce_shfl(t<32?a:b,t%32,32),best=1.e30f;
    int arg=0;
    #pragma unroll
    for(int j=0;j<8;j++){
     float d=x-levels[j];
     float v=fmaf(d,d,nce_shfl(cost,(8*i+j)&31,32));
     if(v<best){best=v;arg=j;}
    }
    if(pass)path[t][threadIdx.x]=arg;
    cost=best;
   }
   if(!pass){
    float best=cost;
    for(int d=16;d;d/=2)best=fminf(best,nce_shfl_xor(best,d,32));
    anchor=__ffs((int)nce_ballot(cost==best))-1;
   }
  }
  __syncthreads();
  if(!i){
   int n=anchor;
   for(int j=7;j>=0;j--){
    unsigned word=0;
    for(int t=7;t>=0;t--){
     unsigned q=path[8*j+t][threadIdx.x+n];
     word=(word<<3)|q;n=(8*n+q)&31;
    }
    for(int t=0;t<3;t++)dst[g*24+3*j+t]=word>>(8*t);
   }
  }
 }
 if(!i)ds[g]=__float2half(scale);
}
__device__ static float hy_decode(const uint8_t* p,const uint8_t* s,int slot,int k,int r,
 int full,int mode,bool w2,const signed char* tab){
 if(slot<full)return hy_mx(p+slot*1572864,s+slot*98304,k,r,w2,false);
 int g=(slot-full)*49152+k*12+r/64;
 int bit=3*(r%64),j=bit/8;
 const uint8_t* b=p+full*1572864+24*g;
 int state=(b[j]|(b[j==23?0:j+1]<<8))>>(bit%8);
 float v=mode==1?float((state&7)-3):hy_level(state&255,tab);
 return v*__half2float(reinterpret_cast<const __half*>(s)[full*49152+g]);
}
__global__ void hy_input(const float* x,float* rot){
 int i=threadIdx.x,idx=blockIdx.x*64+i;
 float a=x[idx],b=x[idx+32];hy_h(a,b,i);rot[idx]=a;rot[idx+32]=b;
}
__global__ void hy_first(const uint8_t* p,const uint8_t* s,const int* slots,const unsigned* count,
 const float* x,float* h,int full,int mode,const signed char* tab){
 int e=blockIdx.y,i=threadIdx.x%32,k=blockIdx.x*8+threadIdx.x/32;
 if(e>=*count)return;
 int slot=slots[e];float sum=0;
 for(int r=i;r<768;r+=32)sum=fmaf(hy_decode(p,s,slot,k,r,full,mode,false,tab),x[r],sum);
 sum=warp_reduce_sum(sum);
 if(!i)h[e*4096+k]=sqrelu_tanh_clamp(sum);
}
__global__ void hy_parts(const uint8_t* p,const uint8_t* s,const int* slots,
 const unsigned* count,const float* h,float* out,int full,int mode,const signed char* tab){
 int e=blockIdx.y;
 if(e>=*count)return;
 int i=threadIdx.x%32,part=(blockIdx.x/12)*4+threadIdx.x/32,r=(blockIdx.x%12)*64+i;
 int slot=slots[e];
 float u=0,v=0;
 // Each wave enumerates nonzero coefficients in one contiguous strip.
 for(int blk=0;blk<4;blk++){
  int base=part*128+blk*32;
  float t=h[e*4096+base+i];
  unsigned mask=nce_ballot(t!=0);
  while(mask){
   int j=__ffs(mask)-1;
   float x=nce_shfl(t,j,32);
   u=fmaf(hy_decode(p,s,slot,base+j,r,full,mode,true,tab),x,u);
   v=fmaf(hy_decode(p,s,slot,base+j,r+32,full,mode,true,tab),x,v);
   mask&=mask-1;
  }
 }
 int idx=(e*32+part)*768+r;
 out[idx]=u;out[idx+32]=v;
}
__global__ void hy_merge(const float* tmp,const float* weights,const unsigned* count,float* out,int mode){
 int i=threadIdx.x%32,part=threadIdx.x/32,r=blockIdx.x*64+i;
 __shared__ float tile[8][64];
 float a=0,b=0;
 for(int e=0;e<*count;e++){
  float u=0,v=0;
  for(int j=part;j<32;j+=8){
   int idx=(e*32+j)*768+r;
   u+=tmp[idx];v+=tmp[idx+32];
  }
  a=fmaf(weights[e],u,a); b=fmaf(weights[e],v,b);
 }
 tile[part][i]=a;tile[part][i+32]=b;
 __syncthreads();
 if(!part){
  for(int j=1;j<8;j++){a+=tile[j][i];b+=tile[j][i+32];}
  if(mode==2)hy_h(a,b,i);
  out[r]=a;out[r+32]=b;
 }
}
extern "C" NCE_API int nce_hy_pack(const uint8_t* p,const uint8_t* s,uint8_t* dst,uint8_t* ds,
 const signed char* tab,int mode,int w2,int raw,void* stream){
 if(!mode){
    auto rc=hipMemcpyAsync(dst,p,1572864,hipMemcpyDeviceToDevice,(hipStream_t)stream);
    if(rc!=hipSuccess)return check_hip(rc,"hy_copy");
    return check_hip(hipMemcpyAsync(ds,s,98304,hipMemcpyDeviceToDevice,(hipStream_t)stream),"hy_scale");
 }
 hipLaunchKernelGGL(hy_pack,dim3(12288),dim3(128),0,(hipStream_t)stream,p,s,dst,(__half*)ds,tab,mode,w2,raw);
 return check_hip(hipGetLastError(),"hy_pack");
}
extern "C" NCE_API int nce_hy_run(const uint8_t* p,const uint8_t* s,const uint8_t* q,const uint8_t* t,
 const int* ids,const float* weights,const unsigned* count,const float* x,float* h,float* out,
 int full,int mode,const signed char* tab,float* rot,void* stream){
 auto st=(hipStream_t)stream;
 if(mode==2)hipLaunchKernelGGL(hy_input,dim3(12),dim3(32),0,st,x,rot);
 hipLaunchKernelGGL(hy_first,dim3(512,10),dim3(256),0,st,p,s,ids,count,mode==2?rot:x,h,full,mode,tab);
 hipLaunchKernelGGL(hy_parts,dim3(96,10),dim3(128),0,st,q,t,ids,count,h,rot+768,full,mode,tab);
 hipLaunchKernelGGL(hy_merge,dim3(12),dim3(256),0,st,rot+768,weights,count,out,mode);
 return check_hip(hipGetLastError(),"hy_run");
}
