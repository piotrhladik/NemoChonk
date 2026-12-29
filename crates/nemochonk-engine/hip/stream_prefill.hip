// Layer-major prefill. The normal 32-row mixer graphs retain causal order.
// Only routed FWHT experts are evaluated across the larger window.
namespace nc_stream {
constexpr int N = 2048, D = 768, H = 4096, R = 10;
constexpr int MAT = H * (D/4 + D/32);
struct alignas(32) Row {
    __half input[D], hot_in[D];
    float residual[4][3072], hot[D];
    float weight[R], hot_weight[R];
    int slot[R], hot_slot[R], count, hot_count;
};
struct Window {
    Row row[N];
    EngineMailbox box[32];
    int map[28][512];
    int context[N/32][34];
};
struct Work {
    float output[N*R][D];
    __half matrix[8*D*H];
    int routes[64][N], tiles[8][8*N/16];
    unsigned count[64], jobs[8];
};
static_assert(sizeof(Window) <= 112ull<<20 && sizeof(Work) <= 128ull<<20);
struct IO { float *a,*b,*c,*shared,*hot; };

template<bool Save>
__global__ void transfer(Window* w, IO io, int offset) {
    int t=blockIdx.y, k=blockIdx.x*256+threadIdx.x;
    Row& row=w->row[offset+t];
    float* src[4]={io.a,io.b,io.c,io.shared};
    #pragma unroll
    for(int j=0;j<4;j++) {
        float* v=src[j]+t*3072+k;
        if constexpr(Save) row.residual[j][k]=*v;
        else *v=row.residual[j][k];
    }
    if(k<D) {
        if constexpr(Save) row.hot[k]=io.hot[t*D+k];
        else io.hot[t*D+k]=row.hot[k];
    }
}

// One wave per 64 values. Each lane carries a pair separated by 32.
__device__ inline void rotate(float& a,float& b,int lane) {
    #pragma unroll
    for(int d=1;d<32;d*=2) {
        float u=nce_shfl_xor(a,d,32), v=nce_shfl_xor(b,d,32);
        a=lane&d ? u-a : a+u;
        b=lane&d ? v-b : b+v;
    }
    float x=(a+b)*0.125f;
    b=(a-b)*0.125f; a=x;
}

__global__ void prepare(Window* w,int offset,int layer,
    const int* hot_slots,const float* hot_weights,const unsigned* hot_count) {
    int t=blockIdx.x, g=threadIdx.x/32, lane=threadIdx.x%32;
    Row& row=w->row[t+offset];
    const EngineMailbox& box=w->box[t];
    if(!threadIdx.x) {
        row.count=box.cold_count;
        for(int j=0;j<row.count;++j) {
            row.slot[j]=w->map[layer][box.cold_ids[j]];
            row.weight[j]=box.cold_weights[j];
        }
        row.hot_count=(int)hot_count[t];
        for(int j=0;j<row.hot_count;++j) {
            row.hot_slot[j]=hot_slots[t*R+j];
            row.hot_weight[j]=hot_weights[t*R+j];
        }
    }
    auto x=reinterpret_cast<const __half*>(box.x_latent)+64*g+lane;
    row.hot_in[64*g+lane]=x[0];
    row.hot_in[64*g+lane+32]=x[32];
    float a=__half2float(x[0]),b=__half2float(x[32]);
    rotate(a,b,lane);
    #pragma unroll
    for(int i=0;i<2;++i) {
        float v=i?b:a, peak=fabsf(v);
        #pragma unroll
        for(int d=16;d;d/=2) peak=fmaxf(peak,nce_shfl_xor(peak,d,32));
        float s=peak>1.e-12f ? peak/127.f : 0.f;
        int q=(int)roundf(v*(s>0.f?1.f/s:0.f));
        row.input[g*64+i*32+lane]=__float2half((float)q*s);
    }
}

// Group by expert. The absolute token order is immaterial inside each
// independent product; the final sum still uses the original router order.
template<bool Hot>
__global__ void select_routes(Window* w,Work* z,int n,int first,int end) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=n*R) return;
    auto& r=w->row[i/R];
    int cnt=Hot?r.hot_count:r.count;
    if(i%R>=cnt) return;
    int slot=(Hot?r.hot_slot[i%R]:r.slot[i%R])-first;
    if(slot<0 || slot>=end-first) return;
    unsigned index=atomicAdd(z->count+slot,1u);
    // The top R routes are partitioned per token. Hot outputs grow from
    // the left and cold outputs from the right, with no extra workspace.
    z->routes[slot][index]=Hot ? i : (i/R)*R+(R-1-i%R);
    if(index%16==0) {
        int group=slot/8;
        unsigned job=atomicAdd(z->jobs+group,1u);
        z->tiles[group][job]=(slot%8)*N+index;
    }
}

__global__ void expand_hot_w1(const uint8_t* w1p,const uint8_t* w1s,Work* z,int first,int begin) {
    int e=blockIdx.y,r=blockIdx.x,tid=threadIdx.x;
    if(!z->count[begin+e]) return;
    int slot=first+begin+e;
    int g=tid/16,d=tid%16;
    uint8_t byte=w1p[((size_t)slot*H+(size_t)r)*384+(size_t)g*16+d];
    float sc=e8m0_to_f32_dev(w1s[((size_t)slot*H+(size_t)r)*24+g]);
    float v0=fp4_e2m1_to_f32(byte&15)*sc;
    float v1=fp4_e2m1_to_f32(byte>>4)*sc;
    int k0=g*32+2*d,k1=k0+1;
    auto base=z->matrix+e*D*H+(r/16)*16*D+(r%16)*16;
    base[(k0/16)*256+(k0%16)]=__float2half(v0);
    base[(k1/16)*256+(k1%16)]=__float2half(v1);
}

__global__ void expand_hot_w2(const uint16_t* w2p,const uint32_t* w2s,Work* z,int first,int begin) {
    int e=blockIdx.z,b=blockIdx.x,t=blockIdx.y*4+(threadIdx.x&3),kk=threadIdx.x>>2;
    if(!z->count[begin+e]) return;
    int slot=first+begin+e;
    int k=b*32+kk;
    uint32_t sc=w2s[((size_t)slot*128+(size_t)b)*192+t];
    uint16_t pk=w2p[(((size_t)slot*128+(size_t)b)*32+(size_t)kk)*192+t];
    auto base=z->matrix+e*D*H+(k/16)*256+(k%16);
    #pragma unroll
    for(int j=0;j<4;++j) {
        int r=t*4+j;
        float v=fp4_e2m1_to_f32((pk>>(4*j))&15)*e8m0_to_f32_dev(sc>>(8*j));
        base[(r/16)*16*H+(r%16)*16]=__float2half(v);
    }
}

__device__ inline float level(unsigned k) {
    float m=((k&3)==0 || (k&3)==3)?1.5104176f:0.45278004f;
    return k&2?m:-m;
}

// Unpack just eight experts at a time into contiguous 16x16 K fragments.
// W1 uses the same four signed codes as the CPU's zero-point corrected dot.
__global__ void expand_input(const unsigned char* bank,Work* z,int begin) {
    int e=blockIdx.y,r=blockIdx.x,g=threadIdx.x/16,d=threadIdx.x%16;
    if(!z->count[begin+e]) return;
    auto p=bank+(begin+e)*2*MAT;
    unsigned b=p[r*192+g*16+d];
    float scale=__half2float(reinterpret_cast<const __half*>(p+H*192)[r*12+g])*(1.5104176f/10.f);
    auto dest=z->matrix+e*D*H+(r/16)*16*D+g*1024+(r%16)*16+d;
    #pragma unroll
    for(int u=0;u<4;++u) {
        int code=(b>>(2*u))&3;
        dest[u*256]=__float2half(scale*(float)(6*code+(code+1)/2-10));
    }
}

__global__ void expand_output(const unsigned char* bank,Work* z,int begin) {
    __shared__ __half tile[64][68];
    int e=blockIdx.z, g=blockIdx.y, k0=blockIdx.x*64;
    if(!z->count[begin+e]) return;
    auto p=bank+((begin+e)*2+1)*MAT;
    auto sc=reinterpret_cast<const __half*>(p+H*192);
    int d=threadIdx.x%16;
    #pragma unroll
    for(int q=0;q<4;++q) {
        int k=threadIdx.x/16+16*q;
        unsigned b=p[(k0+k)*192+g*16+d];
        float scale=__half2float(sc[(k0+k)*12+g]);
        #pragma unroll
        for(int u=0;u<4;++u) tile[k][4*d+u]=__float2half(level(b>>(2*u))*scale);
    }
    __syncthreads();
    #pragma unroll
    for(int j=0;j<16;++j) {
        int r=g*64+(j/4)*16,k=k0+(j%4)*16;
        z->matrix[e*D*H+r*H+k*16+threadIdx.x]=tile[(j%4)*16+d][(j/4)*16+threadIdx.x/16];
    }
}

template<bool Input,bool Hot=false>
__global__ __launch_bounds__(128) void product(Window* w,Work* z,__half* hidden,int begin) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
    using Vec = _Float16 __attribute__((ext_vector_type(16)));
    using Acc = float __attribute__((ext_vector_type(8)));
    constexpr int K=Input?D:H;
    const int lane=threadIdx.x%32, sub=lane%16, group=begin/8;
    const int output=blockIdx.x*64+(threadIdx.x/32)*16+sub;
    const Vec zeros={};
    for(int job=blockIdx.y;job<z->jobs[group];job+=gridDim.y) {
        int tile=z->tiles[group][job],e=tile/N,base=tile%N,slot=begin+e;
        int n=z->count[slot];
        bool valid=base+sub<n;
        int route=z->routes[slot][valid?base+sub:base];
        auto x=Input?(Hot?w->row[route/R].hot_in:w->row[route/R].input):hidden+(tile+sub)*H;
        auto y=z->matrix+e*D*H+(output/16)*16*K+sub*16;
        Acc acc={};
        #pragma unroll 4
        for(int k=0;k<K;k+=16) {
            Vec a=valid?*reinterpret_cast<const Vec*>(x+k):zeros;
            Vec b=*reinterpret_cast<const Vec*>(y+k*16);
            acc=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a,b,acc);
        }
        #pragma unroll
        for(int i=0;i<8;++i) {
            int u=2*i+lane/16;
            if(base+u<n) {
                if constexpr(Input) hidden[(tile+u)*H+output]=__float2half(sqrelu_tanh_clamp(acc[i]));
                else z->output[z->routes[slot][base+u]][output]=acc[i];
            }
        }
    }
#endif
}

__global__ void combine_hot(Window* w,Work* z) {
    int t=blockIdx.x,k=threadIdx.x;
    Row& r=w->row[t];
    float acc=0.f;
    for(int j=0;j<r.hot_count;++j) acc=fmaf(r.hot_weight[j],z->output[t*R+j][k],acc);
    r.hot[k]=acc;
}

__global__ void combine(Window* w,Work* z) {
    int t=blockIdx.x,lane=threadIdx.x%32,k=threadIdx.x/32*64+lane;
    Row& r=w->row[t];
    float a=0,b=0;
    for(int j=0;j<r.count;++j) {
        a=fmaf(r.weight[j],z->output[t*R+R-1-j][k],a);
        b=fmaf(r.weight[j],z->output[t*R+R-1-j][k+32],b);
    }
    rotate(a,b,lane);
    r.hot[k]+=__half2float(__float2half(a));
    r.hot[k+32]+=__half2float(__float2half(b));
}
}

extern "C" NCE_API int nce_window_supported() {
#if defined(__HIP_PLATFORM_AMD__)
    hipDeviceProp_t prop{};
    if(hipGetDeviceProperties(&prop,0)!=hipSuccess) return 0;
    return strncmp(prop.gcnArchName,"gfx110",6)==0 && prop.gcnArchName[6]>='0' && prop.gcnArchName[6]<='3';
#else
    return 0;
#endif
}
extern "C" NCE_API void* nce_window_box(void* ptr) {
    return static_cast<nc_stream::Window*>(ptr)->box;
}
extern "C" NCE_API int nce_window_init(void* ptr,const int* map,const int* ctx,int chunks) {
    auto w=static_cast<nc_stream::Window*>(ptr);
    auto rc=hipMemcpy(w->map,map,sizeof(w->map),hipMemcpyHostToDevice);
    if(rc==hipSuccess) rc=hipMemcpy(w->context,ctx,chunks*34*sizeof(int),hipMemcpyHostToDevice);
    return check_hip(rc,"window setup");
}
extern "C" NCE_API int nce_window_io(void* ptr,void* context,float* a,float* b,float* c,
    float* shared,float* hot,const int* hot_slots,const float* hot_weights,const unsigned* hot_count,
    int tile,int layer,int save,void* stream) {
    using namespace nc_stream;
    auto w=static_cast<Window*>(ptr);
    auto s=(hipStream_t)stream;
    IO io{a,b,c,shared,hot};
    if(save) {
        hipLaunchKernelGGL(transfer<true>,dim3(12,32),dim3(256),0,s,w,io,tile*32);
        hipLaunchKernelGGL(prepare,dim3(32),dim3(384),0,s,w,tile*32,layer,hot_slots,hot_weights,hot_count);
    } else {
        auto rc=hipMemcpyAsync(context,w->context[tile],136,hipMemcpyDeviceToDevice,s);
        if(rc!=hipSuccess) return check_hip(rc,"tile position");
        if(layer) hipLaunchKernelGGL(transfer<false>,dim3(12,32),dim3(256),0,s,w,io,tile*32);
    }
    return check_hip(hipGetLastError(),"window io");
}
extern "C" NCE_API int nce_window_hot_range(void* ptr,void* tmp,void* h,
    const uint8_t* w1p,const uint8_t* w1s,const uint16_t* w2p,const uint32_t* w2s,
    int n,int hot_total,int start,int stop,void* stream) {
    using namespace nc_stream;
    auto s=(hipStream_t)stream;
    auto w=static_cast<Window*>(ptr);
    auto z=static_cast<Work*>(tmp);
    if(start<0 || start>=stop || stop>hot_total) return hipErrorInvalidValue;
    for(int first=start;first<stop;first+=64) {
        int end=(first+64<stop)?first+64:stop;
        auto rc=hipMemsetAsync(z->count,0,sizeof(z->count)+sizeof(z->jobs),s);
        if(rc!=hipSuccess) return check_hip(rc,"hot route counter");
        hipLaunchKernelGGL(select_routes<true>,dim3((n*10+255)/256),dim3(256),0,s,w,z,n,first,end);
        for(int begin=0;begin<end-first;begin+=8) {
            int count=(end-first-begin)<8 ? end-first-begin : 8;
            hipLaunchKernelGGL(expand_hot_w1,dim3(4096,count),dim3(384),0,s,w1p,w1s,z,first,begin);
            hipLaunchKernelGGL(HIP_KERNEL_NAME(product<true,true>),dim3(64,32),dim3(128),0,s,w,z,(__half*)h,begin);
            hipLaunchKernelGGL(expand_hot_w2,dim3(128,48,count),dim3(128),0,s,w2p,w2s,z,first,begin);
            hipLaunchKernelGGL(HIP_KERNEL_NAME(product<false,true>),dim3(12,64),dim3(128),0,s,w,z,(__half*)h,begin);
        }
    }
    if(stop==hot_total) hipLaunchKernelGGL(combine_hot,dim3(n),dim3(D),0,s,w,z);
    return check_hip(hipGetLastError(),"window hot");
}
extern "C" NCE_API int nce_window_experts(void* ptr,void* tmp,void* h,const unsigned char* bank,
    int n,int first,int end,void* stream) {
    using namespace nc_stream;
    auto s=(hipStream_t)stream;
    auto w=static_cast<Window*>(ptr);
    auto z=static_cast<Work*>(tmp);
    auto rc=hipMemsetAsync(z->count,0,sizeof(z->count)+sizeof(z->jobs),s);
    if(rc!=hipSuccess) return check_hip(rc,"route counter");
    hipLaunchKernelGGL(select_routes<false>,dim3((n*10+255)/256),dim3(256),0,s,w,z,n,first,end);
    for(int begin=0;begin<end-first;begin+=8) {
        int count=(end-first-begin)<8 ? end-first-begin : 8;
        hipLaunchKernelGGL(expand_input,dim3(4096,count),dim3(192),0,s,bank,z,begin);
        hipLaunchKernelGGL(product<true>,dim3(64,32),dim3(128),0,s,w,z,(__half*)h,begin);
        hipLaunchKernelGGL(expand_output,dim3(64,12,count),dim3(256),0,s,bank,z,begin);
        hipLaunchKernelGGL(product<false>,dim3(12,64),dim3(128),0,s,w,z,(__half*)h,begin);
    }
    if(end==355) hipLaunchKernelGGL(combine,dim3(n),dim3(384),0,s,w,z);
    return check_hip(hipGetLastError(),"window experts");
}

namespace nc_stream {
__global__ void count_cold_kernel(const Window* w, int* counts, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n * R) return;
    const Row& r = w->row[i / R];
    int j = i % R;
    if (j < r.count) {
        int s = r.slot[j];
        if (s >= 0 && s < 355) atomicAdd(&counts[s], 1);
    }
}

__global__ void select_routes_remap(Window* w, Work* z, const int* remap, int n, int first, int end) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n * R) return;
    auto& r = w->row[i / R];
    int j = i % R;
    if (j >= r.count) return;
    int mapped = remap[r.slot[j]];
    if (mapped < 0) return;
    int slot = mapped - first;
    if (slot < 0 || slot >= end - first) return;
    unsigned index = atomicAdd(z->count + slot, 1u);
    z->routes[slot][index] = (i / R) * R + (R - 1 - j);
    if (index % 16 == 0) {
        int group = slot / 8;
        unsigned job = atomicAdd(z->jobs + group, 1u);
        z->tiles[group][job] = (slot % 8) * N + index;
    }
}

__global__ void gather_rare_kernel(
    const Window* w, const int* remap, int n,
    int* out_route_ids, int* out_slots, __half* out_inputs, int* out_count, int max_out
) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n * R) return;
    const Row& r = w->row[i / R];
    int j = i % R;
    if (j >= r.count) return;
    int s = r.slot[j];
    if (remap[s] != -2) return;
    int pos = atomicAdd(out_count, 1);
    if (pos >= max_out) return;
    out_route_ids[pos] = (i / R) * R + (R - 1 - j);
    out_slots[pos] = s;
    const __half* src = r.input;
    __half* dst = out_inputs + (size_t)pos * (size_t)D;
    for (int k = 0; k < D; ++k) dst[k] = src[k];
}

__global__ void scatter_cpu_kernel(
    Work* z, const int* route_ids, const float* vals, int n_routes
) {
    int idx = blockIdx.x;
    if (idx >= n_routes) return;
    int rid = route_ids[idx];
    const float* src = vals + (size_t)idx * (size_t)D;
    float* dst = z->output[rid];
    for (int k = threadIdx.x; k < D; k += 256) {
        dst[k] = src[k];
    }
}
} // namespace nc_stream

extern "C" NCE_API int nce_window_count_cold(void* ptr, int* counts_dev, int n, void* stream) {
    auto s = (hipStream_t)stream;
    auto rc = hipMemsetAsync(counts_dev, 0, 355 * sizeof(int), s);
    if (rc != hipSuccess) return check_hip(rc, "count_cold memset");
    hipLaunchKernelGGL(nc_stream::count_cold_kernel, dim3((n * 10 + 255) / 256), dim3(256), 0, s,
        (const nc_stream::Window*)ptr, counts_dev, n);
    return check_hip(hipGetLastError(), "count_cold");
}

namespace nc_stream {
__global__ void count_hot_kernel(const Window* w, int* counts, int hot_total, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n * R) return;
    const Row& r = w->row[i / R];
    int j = i % R;
    if (j < r.hot_count) {
        int s = r.hot_slot[j];
        if (s >= 0 && s < hot_total) atomicAdd(&counts[s], 1);
    }
}
} // namespace nc_stream

extern "C" NCE_API int nce_window_count_hot(void* ptr, int* counts_dev, int hot_total, int n, void* stream) {
    auto s = (hipStream_t)stream;
    auto rc = hipMemsetAsync(counts_dev, 0, (size_t)hot_total * sizeof(int), s);
    if (rc != hipSuccess) return check_hip(rc, "count_hot memset");
    hipLaunchKernelGGL(nc_stream::count_hot_kernel, dim3((n * 10 + 255) / 256), dim3(256), 0, s,
        (const nc_stream::Window*)ptr, counts_dev, hot_total, n);
    return check_hip(hipGetLastError(), "count_hot");
}

extern "C" NCE_API int nce_window_gather_rare(
    void* ptr, const int* remap_dev, int n,
    int* route_ids_dev, int* slots_dev, void* inputs_dev, int* count_dev, int max_out, void* stream
) {
    auto s = (hipStream_t)stream;
    auto rc = hipMemsetAsync(count_dev, 0, sizeof(int), s);
    if (rc != hipSuccess) return check_hip(rc, "gather_rare memset");
    hipLaunchKernelGGL(nc_stream::gather_rare_kernel, dim3((n * 10 + 255) / 256), dim3(256), 0, s,
        (const nc_stream::Window*)ptr, remap_dev, n, route_ids_dev, slots_dev, (__half*)inputs_dev, count_dev, max_out);
    return check_hip(hipGetLastError(), "gather_rare");
}

extern "C" NCE_API int nce_window_experts_remap(
    void* ptr, void* tmp, void* h, const unsigned char* bank, const int* remap_dev,
    int n, int first, int end, void* stream
) {
    using namespace nc_stream;
    auto s = (hipStream_t)stream;
    auto w = static_cast<Window*>(ptr);
    auto z = static_cast<Work*>(tmp);
    auto rc = hipMemsetAsync(z->count, 0, sizeof(z->count) + sizeof(z->jobs), s);
    if (rc != hipSuccess) return check_hip(rc, "remap route counter");
    hipLaunchKernelGGL(select_routes_remap, dim3((n * 10 + 255) / 256), dim3(256), 0, s, w, z, remap_dev, n, first, end);
    for (int begin = 0; begin < end - first; begin += 8) {
        int count = (end - first - begin) < 8 ? end - first - begin : 8;
        hipLaunchKernelGGL(expand_input, dim3(4096, count), dim3(192), 0, s, bank, z, begin);
        hipLaunchKernelGGL(product<true>, dim3(64, 32), dim3(128), 0, s, w, z, (__half*)h, begin);
        hipLaunchKernelGGL(expand_output, dim3(64, 12, count), dim3(256), 0, s, bank, z, begin);
        hipLaunchKernelGGL(product<false>, dim3(12, 64), dim3(128), 0, s, w, z, (__half*)h, begin);
    }
    return check_hip(hipGetLastError(), "window experts remap");
}

extern "C" NCE_API int nce_window_scatter_cpu(
    void* tmp, const int* route_ids_dev, const float* vals_dev, int n_routes, void* stream
) {
    if (n_routes <= 0) return 0;
    hipLaunchKernelGGL(nc_stream::scatter_cpu_kernel, dim3(n_routes), dim3(256), 0, (hipStream_t)stream,
        (nc_stream::Work*)tmp, route_ids_dev, vals_dev, n_routes);
    return check_hip(hipGetLastError(), "scatter_cpu");
}

extern "C" NCE_API int nce_window_combine(void* ptr, void* tmp, int n, void* stream) {
    hipLaunchKernelGGL(nc_stream::combine, dim3(n), dim3(384), 0, (hipStream_t)stream,
        (nc_stream::Window*)ptr, (nc_stream::Work*)tmp);
    return check_hip(hipGetLastError(), "window combine");
}
