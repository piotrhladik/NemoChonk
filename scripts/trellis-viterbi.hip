#include <hip/hip_runtime.h>
#include <cstdint>
// L=8 K=2. A 64-node trellis for each 64-weight block, one node per lane.
// The cost buffers are ping-ponged. Only pass 2 records predecessors.
__global__ void encode(const float* x, const float* levels, unsigned char* packed) {
    __shared__ float cost[2][64];
    __shared__ unsigned char path[64][64];
    __shared__ int anchor;
    int i=threadIdx.x;
    float4 v=reinterpret_cast<const float4*>(levels)[i];
    cost[0][i]=0;
    __syncthreads();
    for (int pass=0;pass<2;pass++) {
        for (int t=0;t<64;t++) {
            int base=(4*i)&63;
            float y=x[blockIdx.x*64+t];
            float best=1.e30f;
            int arg=0;
            float vals[]={v.x,v.y,v.z,v.w};
            #pragma unroll
            for (int j=0;j<4;j++){
                float d=y-vals[j];
                float z=fmaf(d,d,cost[t&1][base+j]);
                if(z<best){best=z;arg=j;}
            }
            cost[1-(t&1)][i]=best;
            if(pass)path[t][i]=arg;
            __syncthreads();
        }
        if(!pass){
            if(!i){
                int a=0;
                for(int j=1;j<64;j++)if(cost[0][j]<cost[0][a])a=j;
                anchor=a;
            }
            __syncthreads();
            cost[0][i]=i==anchor?0.f:1.e30f;
            __syncthreads();
        }
    }
    if(!i){
        int node=anchor;
        for(int j=15;j>=0;j--){
            unsigned b=0;
            for(int t=3;t>=0;t--){
                unsigned x=path[4*j+t][node];
                b=(b<<2)|x;
                node=(4*node+x)&63;
            }
            packed[blockIdx.x*16+j]=b;
        }
    }
}
#ifndef __HIP_DEVICE_COMPILE__
static float *data,*lut;
static unsigned char *out;
static hipStream_t stream;
#define CHECK(call) do {hipError_t r=(call);if(r!=hipSuccess)return (int)r;}while(0)
extern "C" __declspec(dllexport) int init(const float* x,const float* table,int groups){
    CHECK(hipStreamCreate(&stream));
    CHECK(hipMalloc(&data,groups*256));
    CHECK(hipMalloc(&lut,1024));
    CHECK(hipMalloc(&out,groups*16));
    CHECK(hipMemcpy(data,x,groups*256,hipMemcpyHostToDevice));
    CHECK(hipMemcpy(lut,table,1024,hipMemcpyHostToDevice));
    return 0;
}
extern "C" __declspec(dllexport) int sync_run(int groups){
    if(groups){
        hipLaunchKernelGGL(encode,dim3(groups),dim3(64),0,stream,data,lut,out);
        CHECK(hipGetLastError());
    }
    CHECK(hipStreamSynchronize(stream));
    return 0;
}
extern "C" __declspec(dllexport) int finish(unsigned char* b){
    CHECK(hipMemcpy(b,out,16,hipMemcpyDeviceToHost));
    CHECK(hipFree(data));CHECK(hipFree(out));CHECK(hipFree(lut));
    CHECK(hipStreamDestroy(stream));return 0;
}
#endif
