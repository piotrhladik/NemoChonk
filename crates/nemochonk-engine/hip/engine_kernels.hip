#include "engine_kernels.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static char g_err[512] = {0};

static inline int check_hip(hipError_t err, const char* ctx) {
    if (err != hipSuccess) {
        snprintf(g_err, sizeof(g_err), "%s: %s (%d)", ctx, hipGetErrorString(err), (int)err);
        return (int)err;
    }
    return 0;
}

static constexpr uint32_t LATENT_DIM = 768;
static constexpr uint32_t INTER_DIM = 4096;
static constexpr uint32_t TOPK_EXPERTS = 10;
static constexpr uint32_t NUM_EXPERTS = 512;
static constexpr uint32_t MQA_Q_HEADS = 16;
static constexpr uint32_t MQA_SPLIT_K = 32;

// Platform portability layer: AMD ROCm (default) vs NVIDIA CUDA (source-ported, untested without nvcc/GPU).
#if defined(__HIP_PLATFORM_NVIDIA__) || defined(__CUDACC__)
#define NCE_FULL_MASK 0xFFFFFFFFu
__device__ __forceinline__ void nce_sleep_hint() { __nanosleep(64); }
__device__ __forceinline__ float nce_shfl_down(float v, int delta, int width) { return __shfl_down_sync(NCE_FULL_MASK, v, delta, width); }
__device__ __forceinline__ int nce_shfl_down(int v, int delta, int width) { return __shfl_down_sync(NCE_FULL_MASK, v, delta, width); }
__device__ __forceinline__ float nce_shfl(float v, int src, int width) { return __shfl_sync(NCE_FULL_MASK, v, src, width); }
__device__ __forceinline__ int nce_shfl(int v, int src, int width) { return __shfl_sync(NCE_FULL_MASK, v, src, width); }
__device__ __forceinline__ float nce_shfl_xor(float v, int mask, int width) { return __shfl_xor_sync(NCE_FULL_MASK, v, mask, width); }
__device__ __forceinline__ unsigned nce_ballot(int pred) { return __ballot_sync(NCE_FULL_MASK, pred); }
__device__ __forceinline__ void nce_atomic_store_sys_rel_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t nce_atomic_load_sys_acq_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint16_t nce_atomic_load_sys_acq_u16(const uint16_t* p) {
    uint16_t v;
    asm volatile("ld.acquire.sys.global.u16 %0, [%1];" : "=h"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint16_t nce_atomic_load_sys_rlx_u16(const uint16_t* p) {
    uint16_t v;
    asm volatile("ld.relaxed.sys.global.u16 %0, [%1];" : "=h"(v) : "l"(p) : "memory");
    return v;
}
#else
__device__ __forceinline__ void nce_sleep_hint() { __builtin_amdgcn_s_sleep(1); }
__device__ __forceinline__ float nce_shfl_down(float v, int delta, int width) { return __shfl_down(v, delta, width); }
__device__ __forceinline__ int nce_shfl_down(int v, int delta, int width) { return __shfl_down(v, delta, width); }
__device__ __forceinline__ float nce_shfl(float v, int src, int width) { return __shfl(v, src, width); }
__device__ __forceinline__ int nce_shfl(int v, int src, int width) { return __shfl(v, src, width); }
__device__ __forceinline__ float nce_shfl_xor(float v, int mask, int width) { return __shfl_xor(v, mask, width); }
__device__ __forceinline__ unsigned nce_ballot(int pred) { return __ballot(pred); }
__device__ __forceinline__ void nce_atomic_store_sys_rel_u32(uint32_t* p, uint32_t v) {
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ uint32_t nce_atomic_load_sys_acq_u32(const uint32_t* p) {
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ uint16_t nce_atomic_load_sys_acq_u16(const uint16_t* p) {
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ uint16_t nce_atomic_load_sys_rlx_u16(const uint16_t* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
#endif

struct alignas(64) EngineMailbox {
    uint32_t req_seq;
    uint32_t req_pad[15];

    uint32_t ack_seq;
    uint32_t ack_pad[15];

    uint32_t layer_id;
    uint32_t cold_count;
    uint32_t cold_ids[TOPK_EXPERTS];
    float    cold_weights[TOPK_EXPERTS];
    uint32_t hot_count;
    uint32_t pad2;
    uint32_t topk_ids[TOPK_EXPERTS];
    uint16_t x_latent[LATENT_DIM];
    uint16_t y_cold[LATENT_DIM];
};

__device__ __forceinline__ float e8m0_to_f32_dev(uint8_t s) {
    if (s == 255u) return 0.0f; // engine guard for OCP NaN sentinel
    if (s == 0u) return __uint_as_float(0x00400000u); // OCP MX v1.0: 2^-127
    return __uint_as_float((uint32_t)s << 23);
}

__device__ __forceinline__ float sqrelu_tanh_clamp(float z) {
    if (z <= 0.0f) return 0.0f;
    float t = 16.0f * tanhf(z * 0.0625f);
    return t * t;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += nce_shfl_down(v, offset, 32);
    }
    return v;
}

__device__ __forceinline__ float oct_reduce_sum(float v) {
    v += nce_shfl_down(v, 4, 8);
    v += nce_shfl_down(v, 2, 8);
    v += nce_shfl_down(v, 1, 8);
    return v;
}

// Branchless FP16-trick E2M1 decode (zero scratch spill on gfx1100!)
__device__ __forceinline__ float fp4_e2m1_to_f32(uint32_t nib) {
    uint32_t s = (nib & 8u) << 12;
    uint32_t mag = nib & 7u;
    uint32_t half_bits = s | (mag << 9);
    __half h = *reinterpret_cast<__half*>(&half_bits);
    return __half2float(h) * 16384.0f;
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    uint32_t s = (b & 0x80u) << 24;
    uint32_t exp = (b >> 3) & 0x0Fu;
    uint32_t mant = b & 0x07u;
    if (exp == 0u) {
        return __uint_as_float(s) + ((s ? -1.0f : 1.0f) * (float)mant * 0.001953125f);
    }
    if (exp == 15u && mant == 7u) return 0.0f;
    uint32_t f_exp = (exp + 120u) << 23;
    return __uint_as_float(s | f_exp | (mant << 20));
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float x) {
    uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    float ax = fabsf(x);
    if (ax == 0.0f) return sign;
    if (ax >= 448.0f) return sign | 0x7Eu;
    int e;
    float m = frexpf(ax, &e); // ax = m * 2^e, m in [0.5, 1)
    int exp_unbiased = e - 1;
    int fp8_exp = exp_unbiased + 7;
    if (fp8_exp <= 0) {
        int mant = (int)rintf(ax * 512.0f);
        if (mant > 7) mant = 7;
        return sign | (uint8_t)mant;
    }
    if (fp8_exp > 15) return sign | 0x7Eu;
    float mant_f = (m * 2.0f - 1.0f) * 8.0f;
    int mant = (int)rintf(mant_f);
    if (mant >= 8) {
        mant = 0;
        fp8_exp += 1;
        if (fp8_exp > 15) return sign | 0x7Eu;
    }
    if (fp8_exp == 15 && mant == 7) mant = 6;
    return sign | (uint8_t)((fp8_exp << 3) | mant);
}

__device__ __forceinline__ float fp4_e2m1_raw(uint32_t nib) {
    uint32_t half_bits = ((nib & 8u) << 12) | ((nib & 7u) << 9);
    __half h = *reinterpret_cast<__half*>(&half_bits);
    return __half2float(h);
}

__device__ __forceinline__ float dot_mxfp4_block32_f4(uint4 w, uint8_t scale_byte, const float4* x4) {
    float scale = e8m0_to_f32_dev(scale_byte) * 16384.0f;
    const uint32_t words[4] = {w.x, w.y, w.z, w.w};
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t u = words[i];
        float4 xa = __ldg(&x4[i * 2]);
        float4 xb = __ldg(&x4[i * 2 + 1]);
        acc = fmaf(fp4_e2m1_raw((u      ) & 0xFu), xa.x, acc);
        acc = fmaf(fp4_e2m1_raw((u >>  4) & 0xFu), xa.y, acc);
        acc = fmaf(fp4_e2m1_raw((u >>  8) & 0xFu), xa.z, acc);
        acc = fmaf(fp4_e2m1_raw((u >> 12) & 0xFu), xa.w, acc);
        acc = fmaf(fp4_e2m1_raw((u >> 16) & 0xFu), xb.x, acc);
        acc = fmaf(fp4_e2m1_raw((u >> 20) & 0xFu), xb.y, acc);
        acc = fmaf(fp4_e2m1_raw((u >> 24) & 0xFu), xb.z, acc);
        acc = fmaf(fp4_e2m1_raw((u >> 28) & 0xFu), xb.w, acc);
    }
    return acc * scale;
}

// ----------------------------------------------------------------------------
// Glue kernels: Embedding, Wide-Residual 3-Stream, Norms, Elementwise
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void embed_lookup_mxfp4_kernel(
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scale,
    uint32_t token_id,
    int dim,
    float* __restrict__ r0,
    float* __restrict__ r1,
    float* __restrict__ r2
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= dim) return;
    int blk = tid >> 5;
    int off = tid & 31;
    int k_blocks = dim >> 5;
    const uint8_t* rp = w_packed + (size_t)token_id * (size_t)(dim >> 1);
    const uint8_t* rs = w_scale + (size_t)token_id * (size_t)k_blocks;
    uint8_t byte = rp[(blk << 4) + (off >> 1)];
    uint32_t nib = (off & 1) ? (byte >> 4) : (byte & 0x0Fu);
    float val = fp4_e2m1_to_f32(nib) * e8m0_to_f32_dev(rs[blk]);
    r0[tid] = val;
    r1[tid] = val;
    r2[tid] = val;
}

__device__ __forceinline__ void sigmoid3(const float l[3], float p[3]) {
    p[0] = 1.0f / (1.0f + expf(-l[0]));
    p[1] = 1.0f / (1.0f + expf(-l[1]));
    p[2] = 1.0f / (1.0f + expf(-l[2]));
}

__global__ __launch_bounds__(256) void wide_read_only_kernel(
    const float* __restrict__ r0,
    const float* __restrict__ r1,
    const float* __restrict__ r2,
    const float* __restrict__ read_logit,
    int dim,
    float* __restrict__ out_x
) {
    float l[3] = {read_logit[0], read_logit[1], read_logit[2]};
    float p[3]; sigmoid3(l, p);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        out_x[i] = p[0] * r0[i] + p[1] * r1[i] + p[2] * r2[i];
    }
}

__global__ __launch_bounds__(256) void wide_read_rmsnorm_kernel(
    const float* __restrict__ r0,
    const float* __restrict__ r1,
    const float* __restrict__ r2,
    const float* __restrict__ read_logit,
    const float* __restrict__ norm_w,
    float eps,
    int dim,
    float* __restrict__ out_x
) {
    const int base=blockIdx.y*dim; r0+=base; r1+=base; r2+=base; out_x+=base;
    __shared__ float s_part[8];
    float l[3] = {read_logit[0], read_logit[1], read_logit[2]};
    float p[3]; sigmoid3(l, p);

    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = p[0] * r0[i] + p[1] * r1[i] + p[2] * r2[i];
        out_x[i] = v;
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) s_part[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_part[lane] : 0.0f;
        v += nce_shfl_down(v, 4, 8); v += nce_shfl_down(v, 2, 8); v += nce_shfl_down(v, 1, 8);
        if (lane == 0) s_part[0] = rsqrtf(v / (float)dim + eps);
    }
    __syncthreads();
    float inv_rms = s_part[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        out_x[i] = out_x[i] * inv_rms * norm_w[i];
    }
}

__global__ __launch_bounds__(256) void rmsnorm_inplace_kernel(
    float* __restrict__ x,
    const float* __restrict__ norm_w,
    float eps,
    int dim
) {
    x+=blockIdx.y*dim;
    __shared__ float s_part[8];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = x[i];
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) s_part[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_part[lane] : 0.0f;
        v += nce_shfl_down(v, 4, 8); v += nce_shfl_down(v, 2, 8); v += nce_shfl_down(v, 1, 8);
        if (lane == 0) s_part[0] = rsqrtf(v / (float)dim + eps);
    }
    __syncthreads();
    float inv_rms = s_part[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        x[i] = x[i] * inv_rms * norm_w[i];
    }
}

__global__ __launch_bounds__(256) void layernorm_kernel(
    const float* __restrict__ x_in,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    float eps,
    int dim,
    float* __restrict__ out_x
) {
    x_in+=blockIdx.y*dim; out_x+=blockIdx.y*dim;
    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    float sum = 0.0f, sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = x_in[i];
        sum += v;
        sq = fmaf(v, v, sq);
    }
    sum = warp_reduce_sum(sum);
    sq = warp_reduce_sum(sq);
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) { s_sum[wid] = sum; s_sq[wid] = sq; }
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? s_sum[lane] : 0.0f;
        float q = (lane < 8) ? s_sq[lane] : 0.0f;
        m += nce_shfl_down(m, 4, 8); m += nce_shfl_down(m, 2, 8); m += nce_shfl_down(m, 1, 8);
        q += nce_shfl_down(q, 4, 8); q += nce_shfl_down(q, 2, 8); q += nce_shfl_down(q, 1, 8);
        if (lane == 0) {
            float mean = m / (float)dim;
            float var = fmaxf(q / (float)dim - mean * mean, 0.0f);
            s_sum[0] = mean;
            s_sq[0] = rsqrtf(var + eps);
        }
    }
    __syncthreads();
    float mean = s_sum[0];
    float inv_std = s_sq[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        out_x[i] = (x_in[i] - mean) * inv_std * ln_w[i] + ln_b[i];
    }
}

__global__ __launch_bounds__(256) void wide_write_kernel(
    float* __restrict__ r0,
    float* __restrict__ r1,
    float* __restrict__ r2,
    const float* __restrict__ u,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    int dim
) {
    const int base=blockIdx.y*dim; r0+=base; r1+=base; r2+=base; u+=base;
    float wl[3] = {write_logit[0], write_logit[1], write_logit[2]};
    float w[3]; sigmoid3(wl, w);
    w[0] *= 2.0f; w[1] *= 2.0f; w[2] *= 2.0f;
    float g0 = 1.0f - max_forget * (1.0f / (1.0f + expf(retention_logit[0])));
    float g1 = 1.0f - max_forget * (1.0f / (1.0f + expf(retention_logit[1])));
    float g2 = 1.0f - max_forget * (1.0f / (1.0f + expf(retention_logit[2])));
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < dim; i += gridDim.x * blockDim.x) {
        float ui = u[i];
        r0[i] = g0 * r0[i] + w[0] * ui;
        r1[i] = g1 * r1[i] + w[1] * ui;
        r2[i] = g2 * r2[i] + w[2] * ui;
    }
}

__global__ __launch_bounds__(256) void add_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ __launch_bounds__(256) void scale_inplace_kernel(float* __restrict__ dst, float scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] *= scale;
}

// ----------------------------------------------------------------------------
// Arbitrary-cols MXFP4 & Q8_0 GEMV kernels (wave32, 1 row/wave = 8 rows/block)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void mxfp4_gemv_indexed_kernel(
    const uint4* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ x,
    const int32_t* __restrict__ vocab_idx,
    float* __restrict__ y_short,
    int n_idx,
    int k_blocks
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int out_i = blockIdx.x * 8 + wid;
    if (out_i >= n_idx) return;
    int row = vocab_idx[out_i];
    const uint4* rw = w_packed + (size_t)row * (size_t)k_blocks;
    const uint8_t* rs = w_scale + (size_t)row * (size_t)k_blocks;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float sum = 0.0f;
    for (int b = lane; b < k_blocks; b += 32) {
        sum += dot_mxfp4_block32_f4(rw[b], rs[b], x4 + b * 8);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) y_short[out_i] = sum;
}

// Pair adjacent output rows so both dots use the same activation loads.
// Each lane still visits exactly the same columns in the same order.
__global__ __launch_bounds__(256) void project32_mx(
    const uint4* p, const uint8_t* scales, const float* x, float* y,
    int rows, int blocks, int activate, int accum) {
    extern __shared__ uint4 weights[];
    auto scale = reinterpret_cast<uint8_t*>(weights + 2 * blocks);
    const int row=2*blockIdx.x, tid=threadIdx.x, lane=tid%32;
    const int first=(tid/32)*4;
    const bool paired = row + 1 < rows;
    for(int b=tid;b<(paired ? 2 : 1)*blocks;b+=256) {
        weights[b]=p[row*blocks+b];
        scale[b]=scales[row*blocks+b];
    }
    __syncthreads();
    float sum[4]={}, other[4]={};
    for(int b=lane;b<blocks;b+=32) {
        uint4 w=weights[b];
        uint8_t s=scale[b];
        uint4 w2=paired ? weights[b+blocks] : w;
        uint8_t s2=paired ? scale[b+blocks] : s;
        #pragma unroll
        for(int i=0;i<4;i++) {
            const float4* vec=reinterpret_cast<const float4*>(x)+((first+i)*blocks+b)*8;
            sum[i]+=dot_mxfp4_block32_f4(w,s,vec);
            other[i]+=dot_mxfp4_block32_f4(w2,s2,vec);
        }
    }
    #pragma unroll
    for(int i=0;i<4;i++) {
        float v=warp_reduce_sum(sum[i]);
        float u=warp_reduce_sum(other[i]);
        if(!lane) {
            if(activate) v=sqrelu_tanh_clamp(v);
            int k=(first+i)*rows+row;
            y[k]=accum ? y[k]+v : v;
            if(paired) {
                if(activate) u=sqrelu_tanh_clamp(u);
                y[k+1]=accum ? y[k+1]+u : u;
            }
        }
    }
}

__global__ __launch_bounds__(128) void project32_q8(
    const uint8_t* p, const float* x, float* y, int rows, int blocks, int accum) {
    const int row=blockIdx.x*4+threadIdx.x/32, lane=threadIdx.x%32;
    if (row>=rows) return;
    float sum[32]={};
    for (int b=lane;b<blocks;b+=32) {
        const int offset=row*blocks+b;
        {
            const uint8_t* bp=p+offset*34;
            const float scale=__half2float(*reinterpret_cast<const __half*>(bp));
            const int8_t* q=reinterpret_cast<const int8_t*>(bp+2);
            #pragma unroll
            for(int i=0;i<32;i++) {
                float v=0;
                #pragma unroll
                for(int j=0;j<32;j++) v=fmaf(float(q[j]),x[(i*blocks+b)*32+j],v);
                sum[i]=fmaf(v,scale,sum[i]);
            }
        }
    }
    #pragma unroll
    for(int i=0;i<32;i++) {
        float v=warp_reduce_sum(sum[i]);
        if(!lane) {
            int k=i*rows+row;
            y[k]=accum ? y[k]+v : v;
        }
    }
}

__global__ __launch_bounds__(256) void mxfp4_gemv_any_kernel(
    const uint4* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int k_blocks,
    int apply_sqrelu,
    int accum
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid;
    if (row >= rows) return;
    const uint4* rw = w_packed + (size_t)row * (size_t)k_blocks;
    const uint8_t* rs = w_scale + (size_t)row * (size_t)k_blocks;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float sum = 0.0f;
    for (int b = lane; b < k_blocks; b += 32) {
        sum += dot_mxfp4_block32_f4(rw[b], rs[b], x4 + b * 8);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        if (apply_sqrelu) sum = sqrelu_tanh_clamp(sum);
        y[row] = accum ? (y[row] + sum) : sum;
    }
}

__global__ __launch_bounds__(256) void q8_0_gemv_kernel(
    const uint8_t* __restrict__ w_q8,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int k_blocks,
    int accum
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid;
    if (row >= rows) return;
    const uint8_t* row_ptr = w_q8 + (size_t)row * (size_t)k_blocks * 34ULL;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float sum = 0.0f;
    for (int b = lane; b < k_blocks; b += 32) {
        const uint8_t* bp = row_ptr + (size_t)b * 34ULL;
        uint16_t s_bits = *reinterpret_cast<const uint16_t*>(bp);
        __half hs = *reinterpret_cast<__half*>(&s_bits);
        float scale = __half2float(hs);
        float acc = 0.0f;
        const int8_t* qp = reinterpret_cast<const int8_t*>(bp + 2);
        const float4* xb4 = x4 + (size_t)b * 8ULL;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float4 xv = __ldg(&xb4[i]);
            acc = fmaf((float)qp[i * 4 + 0], xv.x, acc);
            acc = fmaf((float)qp[i * 4 + 1], xv.y, acc);
            acc = fmaf((float)qp[i * 4 + 2], xv.z, acc);
            acc = fmaf((float)qp[i * 4 + 3], xv.w, acc);
        }
        sum = fmaf(acc, scale, sum);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        y[row] = accum ? (y[row] + sum) : sum;
    }
}

// ----------------------------------------------------------------------------
// Fused GDP Decode Step (FP32 state, verified 1e-6 parity vs PyTorch!)
// ----------------------------------------------------------------------------
struct SparseHot {
    uint32_t count[10][128];
    uint32_t index[10][128][32];
    float value[10][128][32];
    float partial[10][32][768];
};
static_assert(sizeof(SparseHot) < 2 * 1024 * 1024);
__device__ __forceinline__ void hot_w1_tile(int bid, int e,
    const uint4* __restrict__ w1_p_base,
    const uint8_t* __restrict__ w1_s_base,
    const int32_t* __restrict__ hot_slots,
    const uint32_t* __restrict__ hot_count,
    const float* __restrict__ z_latent,
    float* __restrict__ h_batch, SparseHot* nz
) {
    __shared__ float tile[128];

    if (e >= *hot_count) return;
    int32_t slot = hot_slots[e];
    int k_blocks = LATENT_DIM / 32; // 24
    size_t w_stride = (size_t)INTER_DIM * (size_t)k_blocks;
    const uint4* wp = w1_p_base + (size_t)slot * w_stride;
    const uint8_t* ws = w1_s_base + (size_t)slot * w_stride;
    float* h_out = h_batch + (size_t)e * (size_t)INTER_DIM;
    const float4* x4 = reinterpret_cast<const float4*>(z_latent);
    int g = threadIdx.x >> 3, lane8 = threadIdx.x & 7;
    int base_row = bid * 128 + g * 4;
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        int row = base_row + rr;
        if (row >= (int)INTER_DIM) return;
        const uint4* rw = wp + (size_t)row * (size_t)k_blocks;
        const uint8_t* rs = ws + (size_t)row * (size_t)k_blocks;
        float sum = 0.0f;
        for (int b = lane8; b < k_blocks; b += 8) sum += dot_mxfp4_block32_f4(rw[b], rs[b], x4 + b * 8);
        sum = oct_reduce_sum(sum);
        if (!lane8) {
            float v = sqrelu_tanh_clamp(sum);
            h_out[row] = v;
            if (nz) tile[row%128] = v;
        }
    }
    if (nz) {
        __syncthreads();
        if (threadIdx.x < 128) {
            int lane = threadIdx.x % 32, b = bid * 4 + threadIdx.x / 32;
            float v = tile[threadIdx.x];
            unsigned mask = nce_ballot(v != 0.f);
            if (!lane) nz->count[e][b] = __popc(mask);
            if (v != 0.f) {
                int i = __popc(mask & ((1u<<lane)-1));
                nz->index[e][b][i] = b*32+lane;
                nz->value[e][b][i] = v;
            }
        }
    }
}
struct RoutedW1 {
    const uint4* p;
    const uint8_t* s;
    const int32_t* slots;
    const uint32_t* count;
    const float* z;
    float* h;
    SparseHot* nz;
};

__global__ __launch_bounds__(256) void gdp_conv_prologue_kernel(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    float* __restrict__ conv_q_state,
    float* __restrict__ conv_k_state,
    float* __restrict__ conv_v_state,
    const float* __restrict__ conv_q_w,
    const float* __restrict__ conv_k_w,
    const float* __restrict__ conv_v_w,
    const float* __restrict__ beta_raw,
    const float* __restrict__ decay_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ tmp
) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float q_s[128];
    __shared__ float k_s[3][128];
    __shared__ float norm_s[4];

    if (tid < 128) {
        int cq = h * 128 + tid;
        float s0 = conv_q_state[cq * 3 + 0];
        float s1 = conv_q_state[cq * 3 + 1];
        float s2 = conv_q_state[cq * 3 + 2];
        float u = q_in[cq];
        q_s[tid] = silu_f32(s0 * conv_q_w[cq * 4 + 0] + s1 * conv_q_w[cq * 4 + 1]
                          + s2 * conv_q_w[cq * 4 + 2] + u * conv_q_w[cq * 4 + 3]);
        conv_q_state[cq * 3 + 0] = s1;
        conv_q_state[cq * 3 + 1] = s2;
        conv_q_state[cq * 3 + 2] = u;
    }
    for (int idx = tid; idx < 3 * 128; idx += 256) {
        int j = idx >> 7; int d = idx & 127;
        int ck = (h * 3 + j) * 128 + d;
        float s0 = conv_k_state[ck * 3 + 0];
        float s1 = conv_k_state[ck * 3 + 1];
        float s2 = conv_k_state[ck * 3 + 2];
        float u = k_in[ck];
        k_s[j][d] = silu_f32(s0 * conv_k_w[ck * 4 + 0] + s1 * conv_k_w[ck * 4 + 1]
                           + s2 * conv_k_w[ck * 4 + 2] + u * conv_k_w[ck * 4 + 3]);
        conv_k_state[ck * 3 + 0] = s1;
        conv_k_state[ck * 3 + 1] = s2;
        conv_k_state[ck * 3 + 2] = u;
    }
    float* v_out = tmp + (24 * 128 + 24 * 3 * 128);
    if (tid < 3 * 64) {
        int j = tid >> 6; int d = tid & 63;
        int cv = (h * 3 + j) * 64 + d;
        float s0 = conv_v_state[cv * 3 + 0];
        float s1 = conv_v_state[cv * 3 + 1];
        float s2 = conv_v_state[cv * 3 + 2];
        float u = v_in[cv];
        v_out[cv] = silu_f32(s0 * conv_v_w[cv * 4 + 0] + s1 * conv_v_w[cv * 4 + 1]
                           + s2 * conv_v_w[cv * 4 + 2] + u * conv_v_w[cv * 4 + 3]);
        conv_v_state[cv * 3 + 0] = s1;
        conv_v_state[cv * 3 + 1] = s2;
        conv_v_state[cv * 3 + 2] = u;
    }
    if (tid == 0) {
        float* sc_out = tmp + (24 * 128 + 24 * 3 * 128 + 24 * 3 * 64) + h * 4;
        sc_out[0] = expf(-expf(a_log[h]) * softplus_f32(decay_raw[h] + dt_bias[h]));
        sc_out[1] = 1.0f / (1.0f + expf(-beta_raw[h * 3 + 0]));
        sc_out[2] = 1.0f / (1.0f + expf(-beta_raw[h * 3 + 1]));
        sc_out[3] = 1.0f / (1.0f + expf(-beta_raw[h * 3 + 2]));
    }
    __syncthreads();
    if (tid < 128) {
        int vec_id = tid >> 5; int lane = tid & 31;
        const float* src = (vec_id == 0) ? q_s : k_s[vec_id - 1];
        float ss = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) { float v = src[lane + i * 32]; ss = fmaf(v, v, ss); }
        ss = warp_reduce_sum(ss);
        if (lane == 0) {
            float inv = 1.0f / (sqrtf(ss) + 1e-6f);
            if (vec_id == 0) inv *= 0.08838834764831845f;
            norm_s[vec_id] = inv;
        }
    }
    __syncthreads();
    if (tid < 128) {
        float* q_out = tmp + h * 128;
        float* k_out = tmp + 24 * 128 + h * 3 * 128;
        q_out[tid] = q_s[tid] * norm_s[0];
        k_out[0 * 128 + tid] = k_s[0][tid] * norm_s[1];
        k_out[1 * 128 + tid] = k_s[1][tid] * norm_s[2];
        k_out[2 * 128 + tid] = k_s[2][tid] * norm_s[3];
    }
}

__global__ __launch_bounds__(64) void gdp_state_split4_kernel(
    const float* __restrict__ tmp,
    const float* __restrict__ o_gate_raw,
    float* __restrict__ state,
    float* __restrict__ y_out
) {
    const int h = blockIdx.x >> 2;
    const int g = blockIdx.x & 3;
    const int tid = threadIdx.x;
    const int row = tid >> 4;    // 0..3 (exact 4-way row reduction!)
    const int col_l = tid & 15;  // 0..15
    const int col = g * 16 + col_l;

    const float* q_g = tmp + h * 128;
    const float* k_g = tmp + 24 * 128 + h * 3 * 128;
    const float* v_g = tmp + (24 * 128 + 24 * 3 * 128) + h * 3 * 64;
    const float* sc_g = tmp + (24 * 128 + 24 * 3 * 128 + 24 * 3 * 64) + h * 4;

    __shared__ float q_s[128];
    __shared__ float k_s[3][128];
    __shared__ float red[4][16];

    #pragma unroll
    for (int i = tid; i < 128; i += 64) {
        q_s[i] = q_g[i];
        k_s[0][i] = k_g[0 * 128 + i];
        k_s[1][i] = k_g[1 * 128 + i];
        k_s[2][i] = k_g[2 * 128 + i];
    }
    __syncthreads();

    float alpha = sc_g[0];
    float* s_base = state + (size_t)h * (128ULL * 64ULL);
    float s_reg[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) s_reg[i] = s_base[(row + i * 4) * 64 + col] * alpha;
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        float pred_p = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) pred_p = fmaf(s_reg[i], k_s[j][row + i * 4], pred_p);
        red[row][col_l] = pred_p;
        __syncthreads();
        float delta = (red[0][col_l] + red[1][col_l] + red[2][col_l] + red[3][col_l]) - v_g[j * 64 + col];
        float bj = sc_g[1 + j];
        #pragma unroll
        for (int i = 0; i < 32; ++i) s_reg[i] = fmaf(-bj * k_s[j][row + i * 4], delta, s_reg[i]);
        __syncthreads();
    }
    float o_p = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        int r = row + i * 4;
        o_p = fmaf(s_reg[i], q_s[r], o_p);
        s_base[r * 64 + col] = s_reg[i];
    }
    red[row][col_l] = o_p;
    __syncthreads();
    if (row == 0) {
        int out_idx = h * 64 + col;
        y_out[out_idx] = (red[0][col_l] + red[1][col_l] + red[2][col_l] + red[3][col_l]) * silu_f32(o_gate_raw[out_idx]);
    }
}

__global__ __launch_bounds__(64) void gdp_onorm_epilogue_kernel(
    const float* __restrict__ o_norm_w,
    float* __restrict__ y_out
) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int out_idx = h * 64 + tid;
    __shared__ float s_part[2];
    float o_val = y_out[out_idx];
    float v2 = warp_reduce_sum(o_val * o_val);
    if ((tid & 31) == 0) s_part[tid >> 5] = v2;
    __syncthreads();
    float inv_rms = rsqrtf((s_part[0] + s_part[1]) * (1.0f / 64.0f) + 1e-5f);
    y_out[out_idx] = o_val * inv_rms * o_norm_w[out_idx];
}

template<bool Fuse>
__global__ __launch_bounds__(256) void dense_gdp_fused_kernel(RoutedW1 w1,
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    float* __restrict__ conv_q_state,
    float* __restrict__ conv_k_state,
    float* __restrict__ conv_v_state,
    const float* __restrict__ conv_q_w,
    const float* __restrict__ conv_k_w,
    const float* __restrict__ conv_v_w,
    const float* __restrict__ beta_raw,
    const float* __restrict__ decay_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ o_gate_raw,
    const float* __restrict__ o_norm_w,
    float* __restrict__ state,
    float* __restrict__ y_out
) {
    if (Fuse && blockIdx.x>=24) {
        const int i=blockIdx.x-24;
        hot_w1_tile(i%32,i/32,w1.p,w1.s,w1.slots,w1.count,w1.z,w1.h,w1.nz);
        return;
    }
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int row = tid >> 6;
    const int col = tid & 63;
    // A block owns one head for all time steps, preserving the recurrence.
    // Each lane owns the same state cells throughout the chunk. Only the
    // final state is observable by the next graph or a prefix checkpoint.
    float* s_base = state + (size_t)h * (128ULL * 64ULL);
    float s_reg[32];
    if constexpr (!Fuse) {
        #pragma unroll
        for (int i = 0; i < 32; ++i) s_reg[i] = s_base[(row + i * 4) * 64 + col];
    }
    #pragma unroll 1
    for(int t=0;t<(Fuse?1:32);++t) {

    __shared__ float q_s[128];
    __shared__ float k_s[3][128];
    __shared__ float v_s[3][64];
    __shared__ float red[4][64];
    __shared__ float scalar_s[4];
    __shared__ float norm_s[4];

    if (tid < 128) {
        int cq = h * 128 + tid;
        float s0 = conv_q_state[cq * 3 + 0];
        float s1 = conv_q_state[cq * 3 + 1];
        float s2 = conv_q_state[cq * 3 + 2];
        float u = q_in[cq];
        q_s[tid] = silu_f32(s0 * conv_q_w[cq * 4 + 0] + s1 * conv_q_w[cq * 4 + 1]
                          + s2 * conv_q_w[cq * 4 + 2] + u * conv_q_w[cq * 4 + 3]);
        conv_q_state[cq * 3 + 0] = s1;
        conv_q_state[cq * 3 + 1] = s2;
        conv_q_state[cq * 3 + 2] = u;
    }
    for (int idx = tid; idx < 3 * 128; idx += 256) {
        int j = idx >> 7; int d = idx & 127;
        int ck = (h * 3 + j) * 128 + d;
        float s0 = conv_k_state[ck * 3 + 0];
        float s1 = conv_k_state[ck * 3 + 1];
        float s2 = conv_k_state[ck * 3 + 2];
        float u = k_in[ck];
        k_s[j][d] = silu_f32(s0 * conv_k_w[ck * 4 + 0] + s1 * conv_k_w[ck * 4 + 1]
                           + s2 * conv_k_w[ck * 4 + 2] + u * conv_k_w[ck * 4 + 3]);
        conv_k_state[ck * 3 + 0] = s1;
        conv_k_state[ck * 3 + 1] = s2;
        conv_k_state[ck * 3 + 2] = u;
    }
    if (tid < 3 * 64) {
        int j = tid >> 6; int d = tid & 63;
        int cv = (h * 3 + j) * 64 + d;
        float s0 = conv_v_state[cv * 3 + 0];
        float s1 = conv_v_state[cv * 3 + 1];
        float s2 = conv_v_state[cv * 3 + 2];
        float u = v_in[cv];
        v_s[j][d] = silu_f32(s0 * conv_v_w[cv * 4 + 0] + s1 * conv_v_w[cv * 4 + 1]
                           + s2 * conv_v_w[cv * 4 + 2] + u * conv_v_w[cv * 4 + 3]);
        conv_v_state[cv * 3 + 0] = s1;
        conv_v_state[cv * 3 + 1] = s2;
        conv_v_state[cv * 3 + 2] = u;
    }
    if (tid == 0) {
        scalar_s[0] = expf(-expf(a_log[h]) * softplus_f32(decay_raw[h] + dt_bias[h]));
        scalar_s[1] = 1.0f / (1.0f + expf(-beta_raw[h * 3 + 0]));
        scalar_s[2] = 1.0f / (1.0f + expf(-beta_raw[h * 3 + 1]));
        scalar_s[3] = 1.0f / (1.0f + expf(-beta_raw[h * 3 + 2]));
    }
    __syncthreads();
    if (tid < 128) {
        int vec_id = tid >> 5; int lane = tid & 31;
        const float* src = (vec_id == 0) ? q_s : k_s[vec_id - 1];
        float ss = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) { float v = src[lane + i * 32]; ss = fmaf(v, v, ss); }
        ss = warp_reduce_sum(ss);
        if (lane == 0) {
            float inv = 1.0f / (sqrtf(ss) + 1e-6f);
            if (vec_id == 0) inv *= 0.08838834764831845f;
            norm_s[vec_id] = inv;
        }
    }
    __syncthreads();
    if (tid < 128) {
        q_s[tid] *= norm_s[0];
        k_s[0][tid] *= norm_s[1];
        k_s[1][tid] *= norm_s[2];
        k_s[2][tid] *= norm_s[3];
    }
    __syncthreads();

    float alpha = scalar_s[0];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        if constexpr (Fuse) s_reg[i] = s_base[(row + i * 4) * 64 + col];
        s_reg[i] *= alpha;
    }
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        float pred_p = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) pred_p = fmaf(s_reg[i], k_s[j][row + i * 4], pred_p);
        red[row][col] = pred_p;
        __syncthreads();
        float delta = (red[0][col] + red[1][col] + red[2][col] + red[3][col]) - v_s[j][col];
        float bj = scalar_s[1 + j];
        #pragma unroll
        for (int i = 0; i < 32; ++i) s_reg[i] = fmaf(-bj * k_s[j][row + i * 4], delta, s_reg[i]);
        __syncthreads();
    }
    float o_p = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        int r = row + i * 4;
        o_p = fmaf(s_reg[i], q_s[r], o_p);
        if constexpr (Fuse) s_base[r * 64 + col] = s_reg[i];
    }
    red[row][col] = o_p;
    __syncthreads();
    // Wave 1 can publish its norm before wave 0 reads red[2][1].
    __shared__ float norm_partial[2];
    float o_val = 0.0f;
    int out_idx = h * 64 + col;
    if (tid < 64) {
        o_val = (red[0][col] + red[1][col] + red[2][col] + red[3][col]) * silu_f32(o_gate_raw[out_idx]);
        float v2 = warp_reduce_sum(o_val * o_val);
        if ((tid & 31) == 0) norm_partial[tid >> 5] = v2;
    }
    __syncthreads();
    if (tid < 64) {
        float inv_rms = rsqrtf((norm_partial[0] + norm_partial[1]) * (1.0f / 64.0f) + 1e-5f);
        y_out[out_idx] = o_val * inv_rms * o_norm_w[out_idx];
    }
    if constexpr(!Fuse) {
        __syncthreads();
        q_in+=3072; k_in+=9216; v_in+=4608;
        beta_raw+=72; decay_raw+=24; o_gate_raw+=1536; y_out+=1536;
    }
    }
    if constexpr (!Fuse) {
        #pragma unroll
        for (int i = 0; i < 32; ++i) s_base[(row + i * 4) * 64 + col] = s_reg[i];
    }
}

// ----------------------------------------------------------------------------
// Sparse MQA + DSA Indexer (FP8 KV & Indexer Cache + 16-Q-Head Fused FlashDecode)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void kv_append_fp8_kernel(
    const float* __restrict__ src,
    uint8_t* __restrict__ cache_fp8,
    float* __restrict__ cache_scales,
    int pos,
    int dim
) {
    __shared__ float s_max[8];
    float local_max = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(src[i]));
    }
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, nce_shfl_down(local_max, off, 32));
    if (lane == 0) s_max[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_max[lane] : 0.0f;
        v = fmaxf(v, nce_shfl_down(v, 4, 8));
        v = fmaxf(v, nce_shfl_down(v, 2, 8));
        v = fmaxf(v, nce_shfl_down(v, 1, 8));
        if (lane == 0) {
            float sc = (v > 1e-12f) ? (v / 448.0f) : 1.0f;
            s_max[0] = sc;
            cache_scales[pos] = sc;
        }
    }
    __syncthreads();
    float inv = 1.0f / s_max[0];
    uint8_t* dst = cache_fp8 + (size_t)pos * (size_t)dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        dst[i] = f32_to_fp8_e4m3(src[i] * inv);
    }
}

__global__ __launch_bounds__(256) void write_seq_indices_kernel(int32_t* __restrict__ idx_out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) idx_out[i] = i;
}

__device__ __forceinline__ uint32_t float_to_sortable_u32(float f);
__global__ __launch_bounds__(256) void dsa_score_and_hist_fp8_kernel(
    const float* __restrict__ q_idx,
    const float* __restrict__ w_idx,
    const uint8_t* __restrict__ k_idx_fp8,
    const float* __restrict__ k_scales,
    float* __restrict__ out_scores, uint32_t* hist,
    int seq_len, const int32_t* length
) {
    if (length) {
        q_idx += 512*blockIdx.y;
        w_idx += 4*blockIdx.y;
        out_scores += (size_t)seq_len * (size_t)blockIdx.y;
        hist += 264*blockIdx.y;
        seq_len = *length + blockIdx.y;
        if (seq_len <= 2048) return;
    }
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int t = blockIdx.x * 8 + wid;
    if (t >= seq_len) return;
    float4 q0 = reinterpret_cast<const float4*>(q_idx + 0 * 128)[lane];
    float4 q1 = reinterpret_cast<const float4*>(q_idx + 1 * 128)[lane];
    float4 q2 = reinterpret_cast<const float4*>(q_idx + 2 * 128)[lane];
    float4 q3 = reinterpret_cast<const float4*>(q_idx + 3 * 128)[lane];
    for (; t < seq_len; t += gridDim.x*8) {
    uchar4 kb = reinterpret_cast<const uchar4*>(k_idx_fp8 + (size_t)t * 128ULL)[lane];
    float ks = __ldg(&k_scales[t]) * 0.08838834764831845f;
    float kv0 = fp8_e4m3_to_f32(kb.x) * ks;
    float kv1 = fp8_e4m3_to_f32(kb.y) * ks;
    float kv2 = fp8_e4m3_to_f32(kb.z) * ks;
    float kv3 = fp8_e4m3_to_f32(kb.w) * ks;
    float d0 = warp_reduce_sum(fmaf(q0.x, kv0, fmaf(q0.y, kv1, fmaf(q0.z, kv2, q0.w * kv3))));
    float d1 = warp_reduce_sum(fmaf(q1.x, kv0, fmaf(q1.y, kv1, fmaf(q1.z, kv2, q1.w * kv3))));
    float d2 = warp_reduce_sum(fmaf(q2.x, kv0, fmaf(q2.y, kv1, fmaf(q2.z, kv2, q2.w * kv3))));
    float d3 = warp_reduce_sum(fmaf(q3.x, kv0, fmaf(q3.y, kv1, fmaf(q3.z, kv2, q3.w * kv3))));
    if (lane == 0) {
        float sc = 0.0f;
        if (d0 > 0.0f) sc += w_idx[0] * d0;
        if (d1 > 0.0f) sc += w_idx[1] * d1;
        if (d2 > 0.0f) sc += w_idx[2] * d2;
        if (d3 > 0.0f) sc += w_idx[3] * d3;
        out_scores[t] = sc;
        atomicAdd(hist+(float_to_sortable_u32(sc)>>24),1u);
    }
    }
}

__device__ __forceinline__ uint32_t float_to_sortable_u32(float f) {
    uint32_t bits = __float_as_uint(f);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__global__ void dsa_topk_init_kernel(uint32_t* __restrict__ scratch) {
    scratch+=264*blockIdx.y;
    int tid = threadIdx.x;
    if (tid < 256) scratch[tid] = 0u;
    if (tid == 0) { scratch[256] = 0xFFFFFFFFu; scratch[257] = 0u; scratch[258] = 0u; scratch[259] = 0u; }
}

// Refine the cutoff to all 32 sortable bits. A fixed coarse bin with
// unordered atomic appends can silently drop higher-scoring positions.
__global__ __launch_bounds__(256) void dsa_compact_fixed_kernel(
    const float* scores, const uint32_t* hist, int32_t* out, int n, int topk, const int32_t* length
) {
    if (length) {
        scores += (size_t)n * (size_t)blockIdx.y;
        hist += 264*blockIdx.y;
        out += 2048*blockIdx.y;
        n = *length + blockIdx.y;
        if (n <= 2048) {
            for (int i=threadIdx.x;i<n;i+=256) out[i]=i;
            return;
        }
    }
    __shared__ uint32_t bins[256], prefix, remaining, written, offsets[8];
    const unsigned tid=threadIdx.x, lane=tid%32, wave=tid/32;
    if (!tid) {prefix=0;remaining=topk;written=0;}
    bins[tid]=hist[tid];
    __syncthreads();
    for(int shift=24;shift>=0;shift-=8) {
        if(shift<24) {
            bins[tid]=0;
            __syncthreads();
            for(int i=tid;i<n;i+=256) {
                unsigned v=float_to_sortable_u32(scores[i]);
                if((v>>(shift+8))==(prefix>>(shift+8)))
                    atomicAdd(&bins[(v>>shift)&255],1u);
            }
            __syncthreads();
        }
        if(!tid) {
            for(int j=255;j>=0;j--) {
                if(remaining<=bins[j]) { prefix|=unsigned(j)<<shift; break; }
                remaining-=bins[j];
            }
        }
        __syncthreads();
    }
    // Greater scores first. Equal scores are taken in increasing token order.
    for(int pass=0;pass<2;pass++) {
        for(int base=0;base<n && written<(unsigned)topk;base+=256) {
            int i=base+tid;
            unsigned v=i<n ? float_to_sortable_u32(scores[i]) : 0;
            bool keep=i<n && (pass ? v==prefix : v>prefix);
            unsigned mask=nce_ballot(keep);
            if(!lane) offsets[wave]=__popc(mask);
            __syncthreads();
            if(!tid) {
                for(int w=0;w<8;w++){
                    unsigned size=offsets[w];offsets[w]=written;written+=size;
                }
            }
            __syncthreads();
            unsigned j=offsets[wave]+__popc(mask&((1u<<lane)-1));
            if(keep && j<(unsigned)topk) out[j]=i;
            __syncthreads();
        }
    }
}

__global__ __launch_bounds__(256) void sparse_mqa_fused16_splitk_fp8_kernel(
    const float* __restrict__ q_attn,
    const uint8_t* __restrict__ k_fp8,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_fp8,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ topk_idx,
    float* __restrict__ split_partials,
    int n_selected
) {
    const int sk = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float q_scale = 0.0625f * 1.4426950408889634f;
    const int h0 = wid * 2, h1 = h0 + 1;
    const float4* q0_4 = reinterpret_cast<const float4*>(q_attn + h0 * 256);
    const float4* q1_4 = reinterpret_cast<const float4*>(q_attn + h1 * 256);
    float4 q0a = q0_4[lane], q0b = q0_4[lane + 32], q1a = q1_4[lane], q1b = q1_4[lane + 32];
    q0a.x *= q_scale; q0a.y *= q_scale; q0a.z *= q_scale; q0a.w *= q_scale;
    q0b.x *= q_scale; q0b.y *= q_scale; q0b.z *= q_scale; q0b.w *= q_scale;
    q1a.x *= q_scale; q1a.y *= q_scale; q1a.z *= q_scale; q1a.w *= q_scale;
    q1b.x *= q_scale; q1b.y *= q_scale; q1b.z *= q_scale; q1b.w *= q_scale;

    float o0a0 = 0, o0a1 = 0, o0a2 = 0, o0a3 = 0, o0b0 = 0, o0b1 = 0, o0b2 = 0, o0b3 = 0;
    float o1a0 = 0, o1a1 = 0, o1a2 = 0, o1a3 = 0, o1b0 = 0, o1b1 = 0, o1b2 = 0, o1b3 = 0;
    float m0 = -3.4e38f, l0 = 0.0f, m1 = -3.4e38f, l1 = 0.0f;

    __shared__ float sk_tile[4][256];
    __shared__ float sv_tile[4][256];

    const int chunk = (n_selected + (int)MQA_SPLIT_K - 1) / (int)MQA_SPLIT_K;
    const int s_start = sk * chunk;
    const int s_end = min(s_start + chunk, n_selected);
    for (int base = s_start; base < s_end; base += 4) {
        const int nt = min(4, s_end - base);
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < nt) {
                int tok = __ldg(&topk_idx[base + t]);
                float ks = __ldg(&k_scales[tok]);
                float vs = __ldg(&v_scales[tok]);
                sk_tile[t][tid] = fp8_e4m3_to_f32(k_fp8[(size_t)tok * 256ULL + tid]) * ks;
                sv_tile[t][tid] = fp8_e4m3_to_f32(v_fp8[(size_t)tok * 256ULL + tid]) * vs;
            }
        }
        __syncthreads();
        for (int t = 0; t < nt; ++t) {
            const float4* k4 = reinterpret_cast<const float4*>(sk_tile[t]);
            float4 ka = k4[lane], kb = k4[lane + 32];
            float d0 = fmaf(q0a.x, ka.x, fmaf(q0a.y, ka.y, fmaf(q0a.z, ka.z, q0a.w * ka.w)));
            d0 = fmaf(q0b.x, kb.x, fmaf(q0b.y, kb.y, fmaf(q0b.z, kb.z, fmaf(q0b.w, kb.w, d0))));
            float d1 = fmaf(q1a.x, ka.x, fmaf(q1a.y, ka.y, fmaf(q1a.z, ka.z, q1a.w * ka.w)));
            d1 = fmaf(q1b.x, kb.x, fmaf(q1b.y, kb.y, fmaf(q1b.z, kb.z, fmaf(q1b.w, kb.w, d1))));
            float log0 = nce_shfl(warp_reduce_sum(d0), 0, 32);
            float log1 = nce_shfl(warp_reduce_sum(d1), 0, 32);
            const float4* v4 = reinterpret_cast<const float4*>(sv_tile[t]);
            float4 va = v4[lane], vb = v4[lane + 32];
            float m0_n = fmaxf(m0, log0), a0 = exp2f(m0 - m0_n), p0 = exp2f(log0 - m0_n);
            o0a0 = fmaf(p0, va.x, o0a0 * a0); o0a1 = fmaf(p0, va.y, o0a1 * a0); o0a2 = fmaf(p0, va.z, o0a2 * a0); o0a3 = fmaf(p0, va.w, o0a3 * a0);
            o0b0 = fmaf(p0, vb.x, o0b0 * a0); o0b1 = fmaf(p0, vb.y, o0b1 * a0); o0b2 = fmaf(p0, vb.z, o0b2 * a0); o0b3 = fmaf(p0, vb.w, o0b3 * a0);
            l0 = l0 * a0 + p0; m0 = m0_n;
            float m1_n = fmaxf(m1, log1), a1 = exp2f(m1 - m1_n), p1 = exp2f(log1 - m1_n);
            o1a0 = fmaf(p1, va.x, o1a0 * a1); o1a1 = fmaf(p1, va.y, o1a1 * a1); o1a2 = fmaf(p1, va.z, o1a2 * a1); o1a3 = fmaf(p1, va.w, o1a3 * a1);
            o1b0 = fmaf(p1, vb.x, o1b0 * a1); o1b1 = fmaf(p1, vb.y, o1b1 * a1); o1b2 = fmaf(p1, vb.z, o1b2 * a1); o1b3 = fmaf(p1, vb.w, o1b3 * a1);
            l1 = l1 * a1 + p1; m1 = m1_n;
        }
        __syncthreads();
    }
    const size_t stride_h = 260ULL, stride_sk = 16ULL * stride_h;
    float* p0_ptr = split_partials + (size_t)sk * stride_sk + (size_t)h0 * stride_h;
    float* p1_ptr = split_partials + (size_t)sk * stride_sk + (size_t)h1 * stride_h;
    if (lane == 0) { p0_ptr[0] = m0; p0_ptr[1] = l0; p1_ptr[0] = m1; p1_ptr[1] = l1; }
    float4* o0_4 = reinterpret_cast<float4*>(p0_ptr + 4);
    float4* o1_4 = reinterpret_cast<float4*>(p1_ptr + 4);
    o0_4[lane] = make_float4(o0a0, o0a1, o0a2, o0a3); o0_4[lane + 32] = make_float4(o0b0, o0b1, o0b2, o0b3);
    o1_4[lane] = make_float4(o1a0, o1a1, o1a2, o1a3); o1_4[lane + 32] = make_float4(o1b0, o1b1, o1b2, o1b3);
}

__global__ __launch_bounds__(256) void sparse_mqa_splitk_reduce_kernel(
    const float* __restrict__ split_partials, float* __restrict__ out, int n_selected
) {
    const int h = blockIdx.x, tid = threadIdx.x;
    const size_t stride_h = 260ULL, stride_sk = 16ULL * stride_h;
    const int chunk = (n_selected + (int)MQA_SPLIT_K - 1) / (int)MQA_SPLIT_K;
    const int active_sk = (n_selected + chunk - 1) / chunk;
    float m_glob = -3.4e38f;
    for (int sk = 0; sk < active_sk; ++sk) {
        m_glob = fmaxf(m_glob, split_partials[(size_t)sk * stride_sk + (size_t)h * stride_h]);
    }
    float l_glob = 0.0f, o_glob = 0.0f;
    for (int sk = 0; sk < active_sk; ++sk) {
        const float* p = split_partials + (size_t)sk * stride_sk + (size_t)h * stride_h;
        float w = exp2f(p[0] - m_glob);
        l_glob += p[1] * w;
        o_glob += p[4 + tid] * w;
    }
    out[h * 256 + tid] = o_glob / fmaxf(l_glob, 1e-12f);
}

// ----------------------------------------------------------------------------
// Router Top-10 (NORMALIZED_SIGMOID + routed_scale=3.16) + CPU Mailbox Dispatch
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void router_topk10_cpu_dispatch_kernel(
    const float* __restrict__ gate_logits,
    const float* __restrict__ router_biases,
    const int16_t* __restrict__ expert_to_slot,
    const float* __restrict__ z_latent,
    EngineMailbox* __restrict__ mb,
    uint32_t layer_id,
    uint32_t seq,
    int32_t* __restrict__ out_hot_slots,
    float* __restrict__ out_hot_weights,
    uint32_t* __restrict__ out_hot_count
) {
    gate_logits+=512*blockIdx.y; z_latent+=768*blockIdx.y; mb+=blockIdx.y;
    out_hot_slots+=10*blockIdx.y; out_hot_weights+=10*blockIdx.y; out_hot_count+=blockIdx.y;
    int tid = threadIdx.x;
    for (int i = tid; i < (int)LATENT_DIM; i += blockDim.x) {
        __half hv = __float2half(z_latent[i]);
        mb->x_latent[i] = *reinterpret_cast<uint16_t*>(&hv);
    }
    if (tid == 0) {
        int top_ids[TOPK_EXPERTS];
        float top_sc[TOPK_EXPERTS];
        float top_sig[TOPK_EXPERTS];
        #pragma unroll
        for (int k = 0; k < (int)TOPK_EXPERTS; ++k) { top_ids[k] = 0; top_sc[k] = -3.4e38f; top_sig[k] = 0.0f; }
        for (int e = 0; e < (int)NUM_EXPERTS; ++e) {
            float sig = 1.0f / (1.0f + expf(-gate_logits[e]));
            float sc = sig + router_biases[e];
            if (sc > top_sc[TOPK_EXPERTS - 1]) {
                int pos = TOPK_EXPERTS - 1;
                while (pos > 0 && sc > top_sc[pos - 1]) {
                    top_sc[pos] = top_sc[pos - 1];
                    top_sig[pos] = top_sig[pos - 1];
                    top_ids[pos] = top_ids[pos - 1];
                    --pos;
                }
                top_sc[pos] = sc;
                top_sig[pos] = sig;
                top_ids[pos] = e;
            }
        }
        float sum_sig = 0.0f;
        #pragma unroll
        for (int k = 0; k < (int)TOPK_EXPERTS; ++k) sum_sig += top_sig[k];
        float scale = 3.16f / (sum_sig + 1e-12f);

        uint32_t hc = 0, cc = 0;
        for (int k = 0; k < (int)TOPK_EXPERTS; ++k) {
            int eid = top_ids[k];
            float w = top_sig[k] * scale;
            mb->topk_ids[k] = (uint32_t)eid;
            int16_t slot = expert_to_slot[eid];
            if (slot >= 0) {
                out_hot_slots[hc] = (int32_t)slot;
                out_hot_weights[hc] = w;
                ++hc;
            } else {
                mb->cold_ids[cc] = (uint32_t)eid;
                mb->cold_weights[cc] = w;
                ++cc;
            }
        }
        *out_hot_count = hc;
        mb->hot_count = hc;
        mb->cold_count = cc;
        mb->layer_id = layer_id;
    }
    // Each lane published part of the latent. Drain all mapped writes
    // before lane zero releases the request to the CPU.
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        nce_atomic_store_sys_rel_u32(&mb->req_seq, seq);
    }
}



__device__ __forceinline__ void wait_cold(const EngineMailbox* mb, uint32_t seq) {
    if (threadIdx.x == 0) {
        while (nce_atomic_load_sys_acq_u32(&mb->ack_seq) < seq)
            nce_sleep_hint();
    }
    __syncthreads();
    __threadfence_system();
}
__device__ __forceinline__ float cold_value(const EngineMailbox* mb, int row) {
    uint16_t bits = nce_atomic_load_sys_acq_u16(&mb->y_cold[row]);
    return __half2float(*reinterpret_cast<__half*>(&bits));
}

// Keep one partial per original dense lane. Each wave reads a 384 B column
// with 24 uint4 loads. Do not combine exponents from adjacent output rows.
__global__ __launch_bounds__(32) void hot_w2_columns_kernel(
    const uint4* packed, const uint8_t* scales, const int32_t* slots,
    const uint32_t* count, SparseHot* nz) {
    const int e = blockIdx.y, lane = blockIdx.x, t = threadIdx.x;
    if (e >= *count || t >= 24) return;
    const int slot = slots[e];
    float sum[32] = {};
    for (int b = lane; b < 128; b += 32) {
        int n = nz->count[e][b];
        if (!n) continue;
        float acc[32] = {};
        for (int i = 0; i < n; ++i) {
            int k = nz->index[e][b][i];
            float h = nz->value[e][b][i];
            uint4 p = packed[(slot * 4096 + k) * 24 + t];
            const unsigned words[] = {p.x,p.y,p.z,p.w};
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                unsigned code = (words[j/8] >> ((j%8)*4)) & 15u;
                acc[j] = fmaf(fp4_e2m1_to_f32(code), h, acc[j]);
            }
        }
        const uint8_t* scale = scales + (slot * 128 + b) * 768 + t*32;
        #pragma unroll
        for (int j = 0; j < 32; ++j)
            sum[j] += acc[j] * e8m0_to_f32_dev(scale[j]);
    }
    #pragma unroll
    for (int j = 0; j < 32; ++j) nz->partial[e][lane][t*32+j] = sum[j];
}

__global__ __launch_bounds__(256) void hot_w2_zeroskip_wait_add_kernel(
    const SparseHot* nz, const float* weights, const uint32_t* count,
    float* y, const EngineMailbox* mb, uint32_t seq) {
    // Transpose 8 rows in LDS so the wave reduction is identical to dense.
    __shared__ float tile[8][33];
    int wid = threadIdx.x / 32, lane = threadIdx.x % 32;
    int row = blockIdx.x * 8 + threadIdx.x % 8;
    int part = threadIdx.x / 8;
    float acc = 0;
    for (int e = 0; e < *count; ++e) acc += weights[e] * nz->partial[e][part][row];
    tile[threadIdx.x%8][part] = acc;
    __syncthreads();
    acc = warp_reduce_sum(tile[wid][lane]);
    if (mb) wait_cold(mb,seq);
    row = blockIdx.x * 8 + wid;
    if (!lane) y[row] = mb ? acc + cold_value(mb,row) : acc;
}

// A 64 B wave load maps one output tile. Keep all four original input
// blocks for a given lane together, just as in the uint4 implementation.
__global__ __launch_bounds__(128) void hot_w2_tiles_kernel(
    const uint16_t* packed, const uint32_t* scales, const int32_t* slots,
    const uint32_t* count, SparseHot* nz) {
    const int e=blockIdx.y;
    if (e>=*count) return;
    const int lane=blockIdx.x/6, group=blockIdx.x%6;
    const int t=group*32+(threadIdx.x%32);
    const int slot=slots[e];
    const int b=lane+(threadIdx.x/32)*32;
    const int n=nz->count[e][b];
    const uint32_t sc=scales[(slot*128+b)*192+t];
    float sum[4]={};
    #pragma unroll 4
    for(int i=0;i<n;++i) {
        const int k=nz->index[e][b][i];
        const float h=nz->value[e][b][i];
        const uint32_t v=packed[(slot*4096+k)*192+t];
        #pragma unroll
        for(int j=0;j<4;++j)
            sum[j]=fmaf(fp4_e2m1_to_f32((v>>(4*j))&15),h,sum[j]);
    }
    __shared__ float4 part[128];
    float4 vec;
    vec.x=sum[0]*e8m0_to_f32_dev(sc);
    vec.y=sum[1]*e8m0_to_f32_dev(sc>>8);
    vec.z=sum[2]*e8m0_to_f32_dev(sc>>16);
    vec.w=sum[3]*e8m0_to_f32_dev(sc>>24);
    part[threadIdx.x]=vec;
    __syncthreads();
    if(threadIdx.x<32){
        #pragma unroll
        for(int i=1;i<4;i++){
            const float4 v=part[threadIdx.x+i*32];
            vec.x+=v.x; vec.y+=v.y; vec.z+=v.z; vec.w+=v.w;
        }
        reinterpret_cast<float4*>(nz->partial[e][lane])[t]=vec;
    }
}

// Restore the dense reference layout from the same resident v2 weights.
__global__ void w2_layout_kernel(const uint8_t* src, const uint8_t* ss,
                                 uint8_t* dst, uint8_t* ds, bool inverse) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int r = (t % 384)*2, k = (t/384%2048)*2, slot = t/(384*2048);
    int i = slot*1572864 + r*2048 + k/2, j = slot*1572864 + k*384 + r/2;
    uint8_t a = src[inverse ? j : i], b = src[inverse ? j+384 : i+2048];
    dst[inverse ? i : j] = (a & 15) | (b << 4);
    dst[inverse ? i+2048 : j+384] = (a >> 4) | (b & 240);
    if (k % 32 == 0) {
        for(int z=0;z<2;z++){
            int u=slot*98304+(r+z)*128+k/32, v=slot*98304+k/32*768+r+z;
            ds[inverse ? u : v]=ss[inverse ? v : u];
        }
    }
}

#include "hybrid.hip"
__global__ __launch_bounds__(256) void hot_experts_w1_kernel(
    const uint4* __restrict__ w1_p_base,
    const uint8_t* __restrict__ w1_s_base,
    const int32_t* __restrict__ hot_slots,
    const uint32_t* __restrict__ hot_count,
    const float* __restrict__ z_latent,
    float* __restrict__ h_batch, SparseHot* nz
) {
    hot_w1_tile(blockIdx.x,blockIdx.y,w1_p_base,w1_s_base,hot_slots,hot_count,z_latent,h_batch,nz);
}

__global__ __launch_bounds__(256) void mxfp4_indirected_hot_w2_wait_add_kernel(
    const uint4* __restrict__ w2_p_base,
    const uint8_t* __restrict__ w2_s_base,
    const int32_t* __restrict__ hot_slots,
    const float* __restrict__ hot_weights,
    const uint32_t* __restrict__ hot_count,
    const float* __restrict__ h_batch,
    float* __restrict__ y_accum, const EngineMailbox* mb, uint32_t seq
) {
    uint32_t n_hot = *hot_count;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid;
    if (row >= (int)LATENT_DIM) return;
    int k_blocks = INTER_DIM / 32; // 128
    size_t w_stride = (size_t)LATENT_DIM * (size_t)k_blocks;
    float acc = 0.0f;
    for (uint32_t e = 0; e < n_hot; ++e) {
        int32_t slot = hot_slots[e];
        float rw_val = hot_weights[e];
        const uint4* rw = w2_p_base + (size_t)slot * w_stride + (size_t)row * (size_t)k_blocks;
        const uint8_t* rs = w2_s_base + (size_t)slot * w_stride + (size_t)row * (size_t)k_blocks;
        const float4* h4 = reinterpret_cast<const float4*>(h_batch + (size_t)e * (size_t)INTER_DIM);
        float sum = 0.0f;
        for (int b = lane; b < k_blocks; b += 32) sum += dot_mxfp4_block32_f4(rw[b], rs[b], h4 + b * 8);
        acc += rw_val * sum;
    }
    acc = warp_reduce_sum(acc);
    if (mb) wait_cold(mb,seq);
    if (!lane) y_accum[row] = mb ? acc+cold_value(mb,row) : acc;
}

// One compact list per GPU slot. Route IDs retain the router order within
// each token, so the final weighted reduction is identical to decode.
struct ChunkHot {
    int route[157][33];
    float partial[320][32][768];
};
__global__ void group_hot(ChunkHot* g,const int* slots,const unsigned* counts) {
    int slot=blockIdx.x, t=threadIdx.x;
    int id=-1;
    for(int j=0;j<counts[t];++j) if(slots[t*10+j]==slot) id=t*10+j;
    unsigned mask=nce_ballot(id>=0);
    if(!t) g->route[slot][32]=__popc(mask);
    if(id>=0) g->route[slot][__popc(mask&((1u<<t)-1))]=id;
}

__global__ __launch_bounds__(256) void chunk_w1(const uint4* p,const uint8_t* s,
    const float* x,float* h,const ChunkHot* g) {
    int slot=blockIdx.y, n=g->route[slot][32];
    if(!n) return;
    int row=blockIdx.x*32+threadIdx.x/8, lane=threadIdx.x%8;
    int off=(slot*4096+row)*24+lane;
    uint4 a=p[off],b=p[off+8],c=p[off+16];
    uint8_t sa=s[off],sb=s[off+8],sc=s[off+16];
    for(int i=0;i<n;++i) {
        int id=g->route[slot][i];
        auto z=reinterpret_cast<const float4*>(x+(id/10)*768)+lane*8;
        float sum=dot_mxfp4_block32_f4(a,sa,z);
        sum+=dot_mxfp4_block32_f4(b,sb,z+64);
        sum+=dot_mxfp4_block32_f4(c,sc,z+128);
        sum=oct_reduce_sum(sum);
        if(!lane) h[id*4096+row]=sqrelu_tanh_clamp(sum);
    }
}

__global__ __launch_bounds__(128) void chunk_w2(const uint16_t* p,const uint32_t* scales,
    const float* h,ChunkHot* g) {
    int slot=blockIdx.y, n=g->route[slot][32];
    if(!n) return;
    int lane=blockIdx.x/6, b=lane+(threadIdx.x/32)*32;
    int t=(blockIdx.x%6)*32+threadIdx.x%32;
    uint32_t sc=scales[(slot*128+b)*192+t];
    uint16_t weights[32];
    #pragma unroll
    for(int k=0;k<32;k++) weights[k]=p[((slot*128+b)*32+k)*192+t];
    __shared__ float4 part[128];
    for(int i=0;i<n;i++) {
        int id=g->route[slot][i];
        float sum[4]={};
        #pragma unroll
        for(int k=0;k<32;k++) {
            float v=h[id*4096+b*32+k];
            if(v!=0.f) {
                #pragma unroll
                for(int j=0;j<4;j++) sum[j]=fmaf(fp4_e2m1_to_f32((weights[k]>>(4*j))&15),v,sum[j]);
            }
        }
        float4 v=make_float4(sum[0]*e8m0_to_f32_dev(sc),sum[1]*e8m0_to_f32_dev(sc>>8),
            sum[2]*e8m0_to_f32_dev(sc>>16),sum[3]*e8m0_to_f32_dev(sc>>24));
        part[threadIdx.x]=v;
        __syncthreads();
        if(threadIdx.x<32) {
            #pragma unroll
            for(int j=1;j<4;j++){
                float4 u=part[threadIdx.x+j*32];
                v.x+=u.x; v.y+=u.y; v.z+=u.z; v.w+=u.w;
            }
            reinterpret_cast<float4*>(g->partial[id][lane])[t]=v;
        }
        __syncthreads();
    }
}

__global__ void chunk_merge(const ChunkHot* g,const float* weights,const unsigned* counts,
    float* out,const EngineMailbox* mb,unsigned seq) {
    const int t=blockIdx.y,row=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
    float sum=0;
    for(int i=0;i<counts[t];i++) sum+=weights[t*10+i]*g->partial[t*10+i][lane][row];
    sum=warp_reduce_sum(sum);
    if(mb) wait_cold(mb+t,seq);
    if(!lane) out[t*768+row]=mb ? sum+cold_value(mb+t,row) : sum;
}

#include "stream_prefill.hip"
#include "window_dense.hip"
#include "pair_prefill.hip"

__global__ __launch_bounds__(256) void argmax_f32_kernel(
    const float* __restrict__ logits, int n, int32_t* __restrict__ out_idx, float* __restrict__ out_val
) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    float best_v = -3.4e38f;
    int32_t best_i = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = nce_shfl_down(best_v, off, 32);
        int32_t oi = nce_shfl_down(best_i, off, 32);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { s_val[wid] = best_v; s_idx[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_val[lane] : -3.4e38f;
        int32_t idx = (lane < 8) ? s_idx[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = nce_shfl_down(v, off, 8);
            int32_t oi = nce_shfl_down(idx, off, 8);
            if (ov > v) { v = ov; idx = oi; }
        }
        if (lane == 0) { *out_idx = idx; *out_val = v; }
    }
}

extern "C" {

// Only consulted while recording a graph on the submit thread.
static thread_local int batch_width = 1;
void nce_capture_width(int width) { batch_width = width; }

static float* g_gdp_split_tmp = nullptr;

int nce_init_device(char* name_buf, int name_len, uint64_t* total_mem, int* wall_clk_khz) {
    int rc = check_hip(hipSetDevice(0), "hipSetDevice");
    if (rc) return rc;
    hipDeviceProp_t prop;
    rc = check_hip(hipGetDeviceProperties(&prop, 0), "hipGetDeviceProperties");
    if (rc) return rc;
    if (!g_gdp_split_tmp) {
        size_t bytes = (24 * 128 + 24 * 3 * 128 + 24 * 3 * 64 + 24 * 4) * sizeof(float);
        rc = check_hip(hipMalloc(&g_gdp_split_tmp, bytes), "gdp_split_tmp");
        if (rc) return rc;
    }
    if (name_buf && name_len > 0) {
        strncpy(name_buf, prop.name, (size_t)(name_len - 1));
        name_buf[name_len - 1] = '\0';
    }
    if (total_mem) *total_mem = (uint64_t)prop.totalGlobalMem;
    if (wall_clk_khz) {
        int wk = 100000;
        (void)hipDeviceGetAttribute(&wk, hipDeviceAttributeWallClockRate, 0);
        *wall_clk_khz = wk;
    }
    return 0;
}

int nce_mem_get_info(uint64_t* free_mem, uint64_t* total_mem) {
    size_t f = 0, t = 0;
    int rc = check_hip(hipMemGetInfo(&f, &t), "hipMemGetInfo");
    if (rc) return rc;
    if (free_mem) *free_mem = (uint64_t)f;
    if (total_mem) *total_mem = (uint64_t)t;
    return 0;
}

int nce_gpu_arch(char* buf, int buf_len) {
    hipDeviceProp_t prop;
    int rc = check_hip(hipGetDeviceProperties(&prop, 0), "hipGetDeviceProperties");
    if (rc) return rc;
    if (buf && buf_len > 0) {
        strncpy(buf, prop.gcnArchName, (size_t)(buf_len - 1));
        buf[buf_len - 1] = '\0';
    }
    return 0;
}

int nce_alloc_device(uint64_t bytes, void** out_ptr) {
    return check_hip(hipMalloc(out_ptr, (size_t)bytes), "hipMalloc");
}

int nce_free_device(void* ptr) {
    return ptr ? check_hip(hipFree(ptr), "hipFree") : 0;
}

int nce_memset_zero(void* ptr, uint64_t bytes, void* stream) {
    return check_hip(hipMemsetAsync(ptr, 0, (size_t)bytes, (hipStream_t)stream), "hipMemsetAsync");
}

int nce_memcpy_h2d(void* dst, const void* src, uint64_t bytes) {
    return check_hip(hipMemcpy(dst, src, (size_t)bytes, hipMemcpyHostToDevice), "hipMemcpy H2D");
}

int nce_memcpy_h2d_async(void* dst, const void* src, uint64_t bytes, void* stream) {
    return check_hip(hipMemcpyAsync(dst, src, (size_t)bytes, hipMemcpyHostToDevice, (hipStream_t)stream), "hipMemcpyAsync H2D");
}

int nce_memcpy_d2h(void* dst, const void* src, uint64_t bytes) {
    return check_hip(hipMemcpy(dst, src, (size_t)bytes, hipMemcpyDeviceToHost), "hipMemcpy D2H");
}

int nce_stream_create(void** out_stream) {
    hipStream_t s = nullptr;
    int rc = check_hip(hipStreamCreate(&s), "hipStreamCreate");
    *out_stream = (void*)s;
    return rc;
}

int nce_stream_destroy(void* stream) {
    return stream ? check_hip(hipStreamDestroy((hipStream_t)stream), "hipStreamDestroy") : 0;
}

int nce_stream_sync(void* stream) {
    return check_hip(hipStreamSynchronize((hipStream_t)stream), "hipStreamSynchronize");
}

int nce_last_error(char* buf, int buf_len) {
    if (!buf || buf_len <= 0) return -1;
    strncpy(buf, g_err, (size_t)(buf_len - 1));
    buf[buf_len - 1] = '\0';
    return 0;
}

int nce_alloc_mapped_buf(uint64_t bytes, void** out_host, void** out_dev) {
    void* host = nullptr;
    int rc = check_hip(hipHostMalloc(&host, (size_t)bytes, hipHostMallocMapped | hipHostMallocCoherent), "hipHostMalloc(mapped)");
    if (rc) {
        rc = check_hip(hipHostMalloc(&host, (size_t)bytes, hipHostMallocMapped), "hipHostMalloc(mapped fallback)");
        if (rc) return rc;
    }
    memset(host, 0, (size_t)bytes);
    void* dev = nullptr;
    rc = check_hip(hipHostGetDevicePointer(&dev, host, 0), "hipHostGetDevicePointer");
    if (rc) { (void)hipHostFree(host); return rc; }
    *out_host = host;
    *out_dev = dev;
    return 0;
}

int nce_free_mapped_buf(void* host_ptr) {
    return host_ptr ? check_hip(hipHostFree(host_ptr), "hipHostFree") : 0;
}

int nce_embed_lookup_mxfp4(
    const uint8_t* w_packed, const uint8_t* w_scale, uint32_t token_id, int dim,
    float* r0, float* r1, float* r2, void* stream
) {
    hipLaunchKernelGGL(embed_lookup_mxfp4_kernel, dim3((dim + 255) / 256), dim3(256), 0, (hipStream_t)stream,
        w_packed, w_scale, token_id, dim, r0, r1, r2);
    return check_hip(hipGetLastError(), "embed_lookup_mxfp4");
}

int nce_wide_read_only(
    const float* r0, const float* r1, const float* r2, const float* read_logit,
    int dim, float* out_x, void* stream
) {
    hipLaunchKernelGGL(wide_read_only_kernel, dim3(1), dim3(256), 0, (hipStream_t)stream,
        r0, r1, r2, read_logit, dim, out_x);
    return check_hip(hipGetLastError(), "wide_read_only");
}

int nce_wide_read_rmsnorm(
    const float* r0, const float* r1, const float* r2, const float* read_logit,
    const float* norm_w, float eps, int dim, float* out_x, void* stream
) {
    hipLaunchKernelGGL(wide_read_rmsnorm_kernel, dim3(1, batch_width), dim3(256), 0, (hipStream_t)stream,
        r0, r1, r2, read_logit, norm_w, eps, dim, out_x);
    return check_hip(hipGetLastError(), "wide_read_rmsnorm");
}

int nce_wide_read_layernorm(
    const float* x_in, const float* ln_w, const float* ln_b, float eps, int dim,
    float* out_x, void* stream
) {
    hipLaunchKernelGGL(layernorm_kernel, dim3(1, batch_width), dim3(256), 0, (hipStream_t)stream,
        x_in, ln_w, ln_b, eps, dim, out_x);
    return check_hip(hipGetLastError(), "layernorm");
}

int nce_rmsnorm_inplace(float* x, const float* norm_w, float eps, int dim, void* stream) {
    hipLaunchKernelGGL(rmsnorm_inplace_kernel, dim3(1, batch_width), dim3(256), 0, (hipStream_t)stream,
        x, norm_w, eps, dim);
    return check_hip(hipGetLastError(), "rmsnorm_inplace");
}

int nce_wide_write(
    float* r0, float* r1, float* r2, const float* u,
    const float* write_logit, const float* retention_logit, float max_forget, int dim, void* stream
) {
    hipLaunchKernelGGL(wide_write_kernel, dim3((dim + 255) / 256, batch_width), dim3(256), 0, (hipStream_t)stream,
        r0, r1, r2, u, write_logit, retention_logit, max_forget, dim);
    return check_hip(hipGetLastError(), "wide_write");
}

int nce_add_inplace(float* dst, const float* src, int n, void* stream) {
    n *= batch_width;
    hipLaunchKernelGGL(add_inplace_kernel, dim3((n + 255) / 256), dim3(256), 0, (hipStream_t)stream, dst, src, n);
    return check_hip(hipGetLastError(), "add_inplace");
}

int nce_scale_inplace(float* dst, float scale, int n, void* stream) {
    n *= batch_width;
    hipLaunchKernelGGL(scale_inplace_kernel, dim3((n + 255) / 256), dim3(256), 0, (hipStream_t)stream, dst, scale, n);
    return check_hip(hipGetLastError(), "scale_inplace");
}

int nce_mxfp4_gemv_indexed(
    const uint8_t* w_packed, const uint8_t* w_scale, const float* x,
    const int32_t* vocab_idx, float* y_short, int n_idx, int cols, void* stream
) {
    if (cols % 32 != 0) return -1;
    int k_blocks = cols / 32;
    hipLaunchKernelGGL(mxfp4_gemv_indexed_kernel, dim3((n_idx + 7) / 8), dim3(256), 0, (hipStream_t)stream,
        (const uint4*)w_packed, w_scale, x, vocab_idx, y_short, n_idx, k_blocks);
    return check_hip(hipGetLastError(), "mxfp4_gemv_indexed");
}

int nce_mxfp4_gemv(
    const uint8_t* w_packed, const uint8_t* w_scale, const float* x, float* y,
    int rows, int cols, int apply_sqrelu, int accum, void* stream
) {
    if (cols % 32 != 0) return -1;
    int k_blocks = cols / 32;
    if(batch_width==32 && k_blocks>384) return -1;
    if(batch_width==32) hipLaunchKernelGGL(project32_mx,dim3((rows+1)/2),dim3(256),2*k_blocks*(sizeof(uint4)+1),(hipStream_t)stream,
        (const uint4*)w_packed,w_scale,x,y,rows,k_blocks,apply_sqrelu,accum);
    else hipLaunchKernelGGL(mxfp4_gemv_any_kernel, dim3((rows + 7) / 8), dim3(256), 0, (hipStream_t)stream,
        (const uint4*)w_packed, w_scale, x, y, rows, k_blocks, apply_sqrelu, accum);
    return check_hip(hipGetLastError(), "mxfp4_gemv");
}

int nce_q8_0_gemv(
    const uint8_t* w_q8, const float* x, float* y, int rows, int cols, int accum, void* stream
) {
    if (cols % 32 != 0) return -1;
    int k_blocks = cols / 32;
    if(batch_width==32) hipLaunchKernelGGL(project32_q8,dim3((rows+3)/4),dim3(128),0,(hipStream_t)stream,
        w_q8,x,y,rows,k_blocks,accum);
    else hipLaunchKernelGGL(q8_0_gemv_kernel, dim3((rows + 7) / 8), dim3(256), 0, (hipStream_t)stream,
        w_q8, x, y, rows, k_blocks, accum);
    return check_hip(hipGetLastError(), "q8_0_gemv");
}

int nce_gdp_decode_step_fp32(
    const float* q_in, const float* k_in, const float* v_in,
    float* conv_q_state, float* conv_k_state, float* conv_v_state,
    const float* conv_q_w, const float* conv_k_w, const float* conv_v_w,
    const float* beta_raw, const float* decay_raw, const float* a_log, const float* dt_bias,
    const float* o_gate_raw, const float* o_norm_w, float* state, float* y_out, const void* const* hot, void* stream
) {
    hipStream_t s = (hipStream_t)stream;
    if (batch_width==32) {
        RoutedW1 unused{};
        hipLaunchKernelGGL(dense_gdp_fused_kernel<false>,dim3(24),dim3(256),0,s,unused,
            q_in,k_in,v_in,conv_q_state,conv_k_state,conv_v_state,
            conv_q_w,conv_k_w,conv_v_w,beta_raw,decay_raw,a_log,dt_bias,
            o_gate_raw,o_norm_w,state,y_out);
        return check_hip(hipGetLastError(),"gdp_chunk");
    }
    if (!hot) {
        hipLaunchKernelGGL(gdp_conv_prologue_kernel, dim3(24), dim3(256), 0, s,
            q_in, k_in, v_in, conv_q_state, conv_k_state, conv_v_state,
            conv_q_w, conv_k_w, conv_v_w, beta_raw, decay_raw, a_log, dt_bias, g_gdp_split_tmp);
        hipLaunchKernelGGL(gdp_state_split4_kernel, dim3(96), dim3(64), 0, s,
            g_gdp_split_tmp, o_gate_raw, state, y_out);
        hipLaunchKernelGGL(gdp_onorm_epilogue_kernel, dim3(24), dim3(64), 0, s,
            o_norm_w, y_out);
        return check_hip(hipGetLastError(), "gdp_decode_step_split4");
    }
    RoutedW1 w1 = {(const uint4*)hot[0],(const uint8_t*)hot[1],(const int32_t*)hot[2],
        (const uint32_t*)hot[3],(const float*)hot[4],(float*)hot[5],(SparseHot*)hot[6]};
    hipLaunchKernelGGL(dense_gdp_fused_kernel<true>, dim3(344), dim3(256), 0, s, w1,
        q_in, k_in, v_in, conv_q_state, conv_k_state, conv_v_state,
        conv_q_w, conv_k_w, conv_v_w, beta_raw, decay_raw, a_log, dt_bias,
        o_gate_raw, o_norm_w, state, y_out);
    return check_hip(hipGetLastError(), "gdp_decode_step_fp32");
}

int nce_kv_append_fp8(
    const float* src, uint8_t* cache_fp8, float* cache_scales, int pos, int dim, void* stream
) {
    hipLaunchKernelGGL(kv_append_fp8_kernel, dim3(1), dim3(256), 0, (hipStream_t)stream,
        src, cache_fp8, cache_scales, pos, dim);
    return check_hip(hipGetLastError(), "kv_append_fp8");
}

int nce_write_seq_indices(int32_t* idx_out, int n, void* stream) {
    hipLaunchKernelGGL(write_seq_indices_kernel, dim3((n + 255) / 256), dim3(256), 0, (hipStream_t)stream, idx_out, n);
    return check_hip(hipGetLastError(), "write_seq_indices");
}

int nce_dsa_indexer_score_fp8(
    const float* q_idx, const float* w_idx, const uint8_t* k_idx_fp8, const float* k_idx_scales,
    float* out_scores, uint32_t* scratch, int seq_len, void* stream
) {
    hipLaunchKernelGGL(dsa_topk_init_kernel,dim3(1),dim3(256),0,(hipStream_t)stream,scratch);
    hipLaunchKernelGGL(dsa_score_and_hist_fp8_kernel, dim3((seq_len + 7) / 8), dim3(256), 0, (hipStream_t)stream,
        q_idx, w_idx, k_idx_fp8, k_idx_scales, out_scores, scratch, seq_len, nullptr);
    return check_hip(hipGetLastError(), "dsa_score_and_hist_fp8");
}

int nce_dsa_topk_2048_multiblock(
    const float* scores, int32_t* out_indices, uint32_t* scratch, int seq_len, int topk, void* stream
) {
    hipLaunchKernelGGL(dsa_compact_fixed_kernel,dim3(1),dim3(256),0,(hipStream_t)stream,scores,scratch,out_indices,seq_len,topk,nullptr);
    return check_hip(hipGetLastError(), "dsa_compact_fixed");
}

int nce_sparse_mqa_fused16_fp8(
    const float* q_attn, const uint8_t* k_cache_fp8, const float* k_scales,
    const uint8_t* v_cache_fp8, const float* v_scales, const int32_t* topk_indices,
    float* split_partials, float* out, int n_selected, void* stream
) {
    hipStream_t s = (hipStream_t)stream;
    hipLaunchKernelGGL(sparse_mqa_fused16_splitk_fp8_kernel, dim3(MQA_SPLIT_K), dim3(256), 0, s,
        q_attn, k_cache_fp8, k_scales, v_cache_fp8, v_scales, topk_indices, split_partials, n_selected);
    hipLaunchKernelGGL(sparse_mqa_splitk_reduce_kernel, dim3(MQA_Q_HEADS), dim3(256), 0, s,
        split_partials, out, n_selected);
    return check_hip(hipGetLastError(), "sparse_mqa_fused16_fp8");
}

int nce_router_topk10_cpu_dispatch(
    const float* gate_logits, const float* router_biases, const int16_t* expert_to_slot,
    const float* z_latent, void* mb_dev, uint32_t layer_id, uint32_t seq,
    int32_t* out_hot_slots, float* out_hot_weights, uint32_t* out_hot_count, void* stream
) {
    hipLaunchKernelGGL(router_topk10_cpu_dispatch_kernel, dim3(1, batch_width), dim3(256), 0, (hipStream_t)stream,
        gate_logits, router_biases, expert_to_slot, z_latent, (EngineMailbox*)mb_dev, layer_id, seq,
        out_hot_slots, out_hot_weights, out_hot_count);
    return check_hip(hipGetLastError(), "router_topk10_cpu_dispatch");
}

// The six projections share the same pre-mixer input. The recurrent
// update and output projection must observe all six completed results.
struct GdpInputs {
    const uint4* p[6];
    const uint8_t* s[6];
    float* y[6];
    const float* x;
};

__device__ __forceinline__ void project_gdp_row(GdpInputs a, int row) {
    constexpr int sizes[] = {3072,9216,4608,72,24,1536};
    int j=0;
    #pragma unroll
    for(int i=0;i<5;i++) {
        if(row < sizes[i]) break;
        row -= sizes[i];
        ++j;
    }
    int lane=threadIdx.x%32;
    float sum=0;
    const auto x=reinterpret_cast<const float4*>(a.x);
    for(int b=lane;b<96;b+=32)
        sum+=dot_mxfp4_block32_f4(a.p[j][row*96+b],a.s[j][row*96+b],x+b*8);
    sum=warp_reduce_sum(sum);
    if(!lane) a.y[j][row]=sum;
}

__global__ __launch_bounds__(256) void gdp_projections_kernel(GdpInputs a) {
    project_gdp_row(a,blockIdx.x*8+threadIdx.x/32);
}

// The 12 GDP-only layers are nonconsecutive. Reuse a persistent grid
// separately at each dependency boundary, without a cross-WGP spin barrier.
__global__ __launch_bounds__(256) void gdp_only_12_super_kernel(GdpInputs a) {
    for(int row=blockIdx.x*8+threadIdx.x/32;row<18528;row+=gridDim.x*8)
        project_gdp_row(a,row);
}

int nce_gdp_inputs(const uint8_t* const* p, const uint8_t* const* scales,
                   float* const* out, const float* x,int solo,void* stream) {
    if(batch_width==32) {
        constexpr int sizes[]={3072,9216,4608,72,24,1536};
        for(int i=0;i<6;i++) {
            int rc=nce_mxfp4_gemv(p[i],scales[i],x,out[i],sizes[i],3072,0,0,stream);
            if(rc) return rc;
        }
        return 0;
    }
    GdpInputs a{};
    for(int i=0;i<6;i++) {
        a.p[i]=reinterpret_cast<const uint4*>(p[i]);
        a.s[i]=scales[i];
        a.y[i]=out[i];
    }
    a.x=x;
    if(solo) hipLaunchKernelGGL(gdp_only_12_super_kernel,dim3(672),dim3(256),0,(hipStream_t)stream,a);
    else hipLaunchKernelGGL(gdp_projections_kernel,dim3(18528/8),dim3(256),0,(hipStream_t)stream,a);
    return check_hip(hipGetLastError(),"gdp_inputs");
}

int nce_layout_inplace(uint8_t* src, uint8_t* scales, uint8_t* tmp, uint8_t* ts,
                       int slots, int capacity, int inverse, void* stream) {
    auto st=(hipStream_t)stream;
    for(int i=0;i<slots;i+=capacity) {
        int n=(slots-i<capacity) ? slots-i : capacity;
        auto p=src+i*1572864;
        auto s=scales+i*98304;
        hipLaunchKernelGGL(w2_layout_kernel,dim3(n*3072),dim3(256),0,st,p,s,tmp,ts,inverse!=0);
        int rc=check_hip(hipGetLastError(),"w2_layout_inplace");
        if(rc) return rc;
        rc=check_hip(hipMemcpyAsync(p,tmp,n*1572864,hipMemcpyDeviceToDevice,st),"w2_copy");
        if(rc) return rc;
        rc=check_hip(hipMemcpyAsync(s,ts,n*98304,hipMemcpyDeviceToDevice,st),"w2_exponents");
        if(rc) return rc;
    }
    return 0;
}

int nce_layout(const uint8_t* src, const uint8_t* ss, uint8_t* dst, uint8_t* ds, int slots, int inverse, void* stream) {
    hipLaunchKernelGGL(w2_layout_kernel,dim3(slots*3072),dim3(256),0,(hipStream_t)stream,src,ss,dst,ds,inverse!=0);
    return check_hip(hipGetLastError(),"w2_layout");
}

int nce_hot_experts_mxfp4_run(
    const uint8_t* w1_p_base, const uint8_t* w1_s_base,
    const uint8_t* w2_p_base, const uint8_t* w2_s_base,
    const int32_t* hot_slots, const float* hot_weights, const uint32_t* hot_count,
    const float* z_latent, float* h_batch, float* y_accum, void* workspace, void* mailbox, uint32_t seq, int phase, void* stream
) {
    hipStream_t s = (hipStream_t)stream;
    if(batch_width==32) {
        static_assert(sizeof(ChunkHot)<=32000000);
        auto g=(ChunkHot*)workspace;
        hipLaunchKernelGGL(group_hot,dim3(157),dim3(32),0,s,g,hot_slots,hot_count);
        hipLaunchKernelGGL(chunk_w1,dim3(128,157),dim3(256),0,s,
            (const uint4*)w1_p_base,w1_s_base,z_latent,h_batch,g);
        hipLaunchKernelGGL(chunk_w2,dim3(192,157),dim3(128),0,s,
            (const uint16_t*)w2_p_base,(const uint32_t*)w2_s_base,h_batch,g);
        hipLaunchKernelGGL(chunk_merge,dim3(96,32),dim3(256),0,s,
            g,hot_weights,hot_count,y_accum,(const EngineMailbox*)mailbox,seq);
        return check_hip(hipGetLastError(),"chunk_hot");
    }
    dim3 g1((INTER_DIM + 127) / 128, TOPK_EXPERTS);
    SparseHot* nz = (SparseHot*)workspace;
    auto mb = (const EngineMailbox*)mailbox;
    if ((phase & 3) != 2) hipLaunchKernelGGL(hot_experts_w1_kernel, g1, dim3(256), 0, s,
        (const uint4*)w1_p_base, w1_s_base, hot_slots, hot_count, z_latent, h_batch,nz);
    if ((phase & 3) == 1) return check_hip(hipGetLastError(),"hot_w1");
    dim3 g2((LATENT_DIM + 7) / 8);
    if (nz) {
        if (phase & 4) hipLaunchKernelGGL(hot_w2_columns_kernel,dim3(32,10),dim3(32),0,s,
            (const uint4*)w2_p_base,w2_s_base,hot_slots,hot_count,nz);
        else hipLaunchKernelGGL(hot_w2_tiles_kernel,dim3(32*6,10),dim3(128),0,s,
            (const uint16_t*)w2_p_base,(const uint32_t*)w2_s_base,hot_slots,hot_count,nz);
        hipLaunchKernelGGL(hot_w2_zeroskip_wait_add_kernel,g2,dim3(256),0,s,nz,hot_weights,hot_count,y_accum,mb,seq);
    } else hipLaunchKernelGGL(mxfp4_indirected_hot_w2_wait_add_kernel, g2, dim3(256), 0, s,
        (const uint4*)w2_p_base, w2_s_base, hot_slots, hot_weights, hot_count, h_batch, y_accum, mb, seq);
    return check_hip(hipGetLastError(), "hot_experts_mxfp4_run");
}

int nce_argmax_f32(const float* logits, int n, int32_t* out_idx, float* out_val, void* stream) {
    hipLaunchKernelGGL(argmax_f32_kernel, dim3(1), dim3(256), 0, (hipStream_t)stream, logits, n, out_idx, out_val);
    return check_hip(hipGetLastError(), "argmax_f32");
}

} // extern "C"

__global__ __launch_bounds__(256) void wait_mailbox_and_add_cold_kernel(
    const EngineMailbox* __restrict__ mb,
    uint32_t expected_seq,
    float* __restrict__ y_hot
) {
    if (threadIdx.x == 0) {
        while (nce_atomic_load_sys_acq_u32(&mb->ack_seq) < expected_seq) {
            nce_sleep_hint();
        }
    }
    __syncthreads();
    __threadfence_system();
    for (int i = threadIdx.x; i < (int)LATENT_DIM; i += blockDim.x) {
        uint16_t bits = nce_atomic_load_sys_rlx_u16(&mb->y_cold[i]);
        __half hv = *reinterpret_cast<__half*>(&bits);
        y_hot[i] += __half2float(hv);
    }
}

__global__ __launch_bounds__(256) void embed_lookup_mxfp4_dev_kernel(
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scale,
    const uint32_t* __restrict__ d_token_id,
    int dim,
    float* __restrict__ r0,
    float* __restrict__ r1,
    float* __restrict__ r2
) {
    const int base=blockIdx.y*dim; r0+=base; r1+=base; r2+=base; 
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= dim) return;
    uint32_t token_id = d_token_id[blockIdx.y];
    int blk = tid >> 5;
    int off = tid & 31;
    int k_blocks = dim >> 5;
    const uint8_t* rp = w_packed + (size_t)token_id * (size_t)(dim >> 1);
    const uint8_t* rs = w_scale + (size_t)token_id * (size_t)k_blocks;
    uint8_t byte = rp[(blk << 4) + (off >> 1)];
    uint32_t nib = (off & 1) ? (byte >> 4) : (byte & 0x0Fu);
    float val = fp4_e2m1_to_f32(nib) * e8m0_to_f32_dev(rs[blk]);
    r0[tid] = val;
    r1[tid] = val;
    r2[tid] = val;
}

__global__ __launch_bounds__(256) void kv_append_fp8_dev_kernel(
    const float* __restrict__ src,
    uint8_t* __restrict__ cache_fp8,
    float* __restrict__ cache_scales,
    const int32_t* __restrict__ d_pos,
    int dim
) {
    
    int pos = *d_pos + blockIdx.y;
    src += blockIdx.y * dim;
    __shared__ float s_max[8];
    float local_max = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(src[i]));
    }
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, nce_shfl_down(local_max, off, 32));
    if (lane == 0) s_max[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_max[lane] : 0.0f;
        v = fmaxf(v, nce_shfl_down(v, 4, 8));
        v = fmaxf(v, nce_shfl_down(v, 2, 8));
        v = fmaxf(v, nce_shfl_down(v, 1, 8));
        if (lane == 0) {
            float sc = (v > 1e-12f) ? (v / 448.0f) : 1.0f;
            s_max[0] = sc;
            cache_scales[pos] = sc;
        }
    }
    __syncthreads();
    float inv = 1.0f / s_max[0];
    uint8_t* dst = cache_fp8 + (size_t)pos * (size_t)dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        dst[i] = f32_to_fp8_e4m3(src[i] * inv);
    }
}

__global__ __launch_bounds__(256) void write_seq_indices_dev_kernel(
    int32_t* __restrict__ idx_out,
    const int32_t* __restrict__ d_pos
) {
    int n = *d_pos + 1;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) idx_out[i] = i;
}

__global__ __launch_bounds__(256) void sparse_mqa_fused16_splitk_fp8_dev_kernel(
    const float* __restrict__ q_attn,
    const uint8_t* __restrict__ k_fp8,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_fp8,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ topk_idx,
    float* __restrict__ split_partials,
    const int32_t* __restrict__ d_pos
) {
    q_attn+=blockIdx.y*4096; topk_idx+=blockIdx.y*2048; split_partials+=blockIdx.y*MQA_SPLIT_K*16*260;
    const int n_selected = min(*d_pos + int(blockIdx.y) + 1, 2048);
    const int sk = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float q_scale = 0.0625f * 1.4426950408889634f;
    const int h0 = wid * 2, h1 = h0 + 1;
    const float4* q0_4 = reinterpret_cast<const float4*>(q_attn + h0 * 256);
    const float4* q1_4 = reinterpret_cast<const float4*>(q_attn + h1 * 256);
    float4 q0a = q0_4[lane], q0b = q0_4[lane + 32], q1a = q1_4[lane], q1b = q1_4[lane + 32];
    q0a.x *= q_scale; q0a.y *= q_scale; q0a.z *= q_scale; q0a.w *= q_scale;
    q0b.x *= q_scale; q0b.y *= q_scale; q0b.z *= q_scale; q0b.w *= q_scale;
    q1a.x *= q_scale; q1a.y *= q_scale; q1a.z *= q_scale; q1a.w *= q_scale;
    q1b.x *= q_scale; q1b.y *= q_scale; q1b.z *= q_scale; q1b.w *= q_scale;

    float o0a0 = 0, o0a1 = 0, o0a2 = 0, o0a3 = 0, o0b0 = 0, o0b1 = 0, o0b2 = 0, o0b3 = 0;
    float o1a0 = 0, o1a1 = 0, o1a2 = 0, o1a3 = 0, o1b0 = 0, o1b1 = 0, o1b2 = 0, o1b3 = 0;
    float m0 = -3.4e38f, l0 = 0.0f, m1 = -3.4e38f, l1 = 0.0f;

    __shared__ float sk_tile[4][256];
    __shared__ float sv_tile[4][256];

    const int chunk = (n_selected + (int)MQA_SPLIT_K - 1) / (int)MQA_SPLIT_K;
    const int s_start = sk * chunk;
    const int s_end = min(s_start + chunk, n_selected);
    for (int base = s_start; base < s_end; base += 4) {
        const int nt = min(4, s_end - base);
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < nt) {
                int tok = __ldg(&topk_idx[base + t]);
                float ks = __ldg(&k_scales[tok]);
                float vs = __ldg(&v_scales[tok]);
                sk_tile[t][tid] = fp8_e4m3_to_f32(k_fp8[(size_t)tok * 256ULL + tid]) * ks;
                sv_tile[t][tid] = fp8_e4m3_to_f32(v_fp8[(size_t)tok * 256ULL + tid]) * vs;
            }
        }
        __syncthreads();
        for (int t = 0; t < nt; ++t) {
            const float4* k4 = reinterpret_cast<const float4*>(sk_tile[t]);
            float4 ka = k4[lane], kb = k4[lane + 32];
            float d0 = fmaf(q0a.x, ka.x, fmaf(q0a.y, ka.y, fmaf(q0a.z, ka.z, q0a.w * ka.w)));
            d0 = fmaf(q0b.x, kb.x, fmaf(q0b.y, kb.y, fmaf(q0b.z, kb.z, fmaf(q0b.w, kb.w, d0))));
            float d1 = fmaf(q1a.x, ka.x, fmaf(q1a.y, ka.y, fmaf(q1a.z, ka.z, q1a.w * ka.w)));
            d1 = fmaf(q1b.x, kb.x, fmaf(q1b.y, kb.y, fmaf(q1b.z, kb.z, fmaf(q1b.w, kb.w, d1))));
            float log0 = nce_shfl(warp_reduce_sum(d0), 0, 32);
            float log1 = nce_shfl(warp_reduce_sum(d1), 0, 32);
            const float4* v4 = reinterpret_cast<const float4*>(sv_tile[t]);
            float4 va = v4[lane], vb = v4[lane + 32];
            float m0_n = fmaxf(m0, log0), a0 = exp2f(m0 - m0_n), p0 = exp2f(log0 - m0_n);
            o0a0 = fmaf(p0, va.x, o0a0 * a0); o0a1 = fmaf(p0, va.y, o0a1 * a0); o0a2 = fmaf(p0, va.z, o0a2 * a0); o0a3 = fmaf(p0, va.w, o0a3 * a0);
            o0b0 = fmaf(p0, vb.x, o0b0 * a0); o0b1 = fmaf(p0, vb.y, o0b1 * a0); o0b2 = fmaf(p0, vb.z, o0b2 * a0); o0b3 = fmaf(p0, vb.w, o0b3 * a0);
            l0 = l0 * a0 + p0; m0 = m0_n;
            float m1_n = fmaxf(m1, log1), a1 = exp2f(m1 - m1_n), p1 = exp2f(log1 - m1_n);
            o1a0 = fmaf(p1, va.x, o1a0 * a1); o1a1 = fmaf(p1, va.y, o1a1 * a1); o1a2 = fmaf(p1, va.z, o1a2 * a1); o1a3 = fmaf(p1, va.w, o1a3 * a1);
            o1b0 = fmaf(p1, vb.x, o1b0 * a1); o1b1 = fmaf(p1, vb.y, o1b1 * a1); o1b2 = fmaf(p1, vb.z, o1b2 * a1); o1b3 = fmaf(p1, vb.w, o1b3 * a1);
            l1 = l1 * a1 + p1; m1 = m1_n;
        }
        __syncthreads();
    }
    const size_t stride_h = 260ULL, stride_sk = 16ULL * stride_h;
    float* p0_ptr = split_partials + (size_t)sk * stride_sk + (size_t)h0 * stride_h;
    float* p1_ptr = split_partials + (size_t)sk * stride_sk + (size_t)h1 * stride_h;
    if (lane == 0) { p0_ptr[0] = m0; p0_ptr[1] = l0; p1_ptr[0] = m1; p1_ptr[1] = l1; }
    float4* o0_4 = reinterpret_cast<float4*>(p0_ptr + 4);
    float4* o1_4 = reinterpret_cast<float4*>(p1_ptr + 4);
    o0_4[lane] = make_float4(o0a0, o0a1, o0a2, o0a3); o0_4[lane + 32] = make_float4(o0b0, o0b1, o0b2, o0b3);
    o1_4[lane] = make_float4(o1a0, o1a1, o1a2, o1a3); o1_4[lane + 32] = make_float4(o1b0, o1b1, o1b2, o1b3);
}

__global__ __launch_bounds__(256) void sparse_mqa_splitk_reduce_dev_kernel(
    const float* __restrict__ split_partials, float* __restrict__ out, const int32_t* __restrict__ d_pos
) {
    out+=blockIdx.y*4096; split_partials+=blockIdx.y*MQA_SPLIT_K*16*260;
    const int n_selected = min(*d_pos + int(blockIdx.y) + 1, 2048);
    const int h = blockIdx.x, tid = threadIdx.x;
    const size_t stride_h = 260ULL, stride_sk = 16ULL * stride_h;
    const int chunk = (n_selected + (int)MQA_SPLIT_K - 1) / (int)MQA_SPLIT_K;
    const int active_sk = (n_selected + chunk - 1) / chunk;
    float m_glob = -3.4e38f;
    for (int sk = 0; sk < active_sk; ++sk) {
        m_glob = fmaxf(m_glob, split_partials[(size_t)sk * stride_sk + (size_t)h * stride_h]);
    }
    float l_glob = 0.0f, o_glob = 0.0f;
    for (int sk = 0; sk < active_sk; ++sk) {
        const float* p = split_partials + (size_t)sk * stride_sk + (size_t)h * stride_h;
        float w = exp2f(p[0] - m_glob);
        l_glob += p[1] * w;
        o_glob += p[4 + tid] * w;
    }
    out[h * 256 + tid] = o_glob / fmaxf(l_glob, 1e-12f);
}

extern "C" {

int nce_wait_mailbox_and_add_cold(void* mb_dev, uint32_t expected_seq, float* y_hot, void* stream) {
    hipLaunchKernelGGL(wait_mailbox_and_add_cold_kernel, dim3(1), dim3(256), 0, (hipStream_t)stream,
        (const EngineMailbox*)mb_dev, expected_seq, y_hot);
    return check_hip(hipGetLastError(), "wait_mailbox_and_add_cold");
}

int nce_embed_lookup_mxfp4_dev(
    const uint8_t* w_packed, const uint8_t* w_scale, const uint32_t* d_token_id, int dim,
    float* r0, float* r1, float* r2, void* stream
) {
    hipLaunchKernelGGL(embed_lookup_mxfp4_dev_kernel, dim3((dim + 255) / 256, batch_width), dim3(256), 0, (hipStream_t)stream,
        w_packed, w_scale, d_token_id, dim, r0, r1, r2);
    return check_hip(hipGetLastError(), "embed_lookup_mxfp4_dev");
}

int nce_kv_append_fp8_dev(
    const float* src, uint8_t* cache_fp8, float* cache_scales, const int32_t* d_pos, int dim, void* stream
) {
    hipLaunchKernelGGL(kv_append_fp8_dev_kernel, dim3(1, batch_width), dim3(256), 0, (hipStream_t)stream,
        src, cache_fp8, cache_scales, d_pos, dim);
    return check_hip(hipGetLastError(), "kv_append_fp8_dev");
}

int nce_dsa_dynamic(const float* q, const float* w, const uint8_t* k, const float* scales,
    float* scores, uint32_t* scratch, int32_t* out, const int32_t* length, int capacity, void* stream) {
    hipStream_t s = (hipStream_t)stream;
    hipLaunchKernelGGL(dsa_topk_init_kernel, dim3(1,batch_width), dim3(256), 0, s, scratch);
    hipLaunchKernelGGL(dsa_score_and_hist_fp8_kernel, dim3(batch_width==32 ? 512 : (capacity+7)/8,batch_width), dim3(256), 0, s,
        q,w,k,scales,scores,scratch,capacity,length);
    hipLaunchKernelGGL(dsa_compact_fixed_kernel, dim3(1,batch_width), dim3(256), 0, s,
        scores,scratch,out,capacity,2048,length);
    return check_hip(hipGetLastError(), "dsa_dynamic");
}

int nce_write_seq_indices_dev(int32_t* idx_out, const int32_t* d_pos, void* stream) {
    hipLaunchKernelGGL(write_seq_indices_dev_kernel, dim3(2048 / 256), dim3(256), 0, (hipStream_t)stream,
        idx_out, d_pos);
    return check_hip(hipGetLastError(), "write_seq_indices_dev");
}

int nce_sparse_mqa_fused16_fp8_dev(
    const float* q_attn, const uint8_t* k_cache_fp8, const float* k_scales,
    const uint8_t* v_cache_fp8, const float* v_scales, const int32_t* topk_indices,
    float* split_partials, float* out, const int32_t* d_pos, void* stream
) {
    hipStream_t s = (hipStream_t)stream;
    hipLaunchKernelGGL(sparse_mqa_fused16_splitk_fp8_dev_kernel, dim3(MQA_SPLIT_K, batch_width), dim3(256), 0, s,
        q_attn, k_cache_fp8, k_scales, v_cache_fp8, v_scales, topk_indices, split_partials, d_pos);
    hipLaunchKernelGGL(sparse_mqa_splitk_reduce_dev_kernel, dim3(MQA_Q_HEADS, batch_width), dim3(256), 0, s,
        split_partials, out, d_pos);
    return check_hip(hipGetLastError(), "sparse_mqa_fused16_fp8_dev");
}

int nce_stream_query(void* stream) {
    hipError_t e = hipStreamQuery((hipStream_t)stream);
    if (e == hipSuccess) return 0;
    if (e == hipErrorNotReady) return 1;
    return check_hip(e, "hipStreamQuery");
}

NCE_API int nce_event_create(void** out_event) {
    hipEvent_t ev = nullptr;
    int rc = check_hip(hipEventCreateWithFlags(&ev, hipEventDisableTiming), "hipEventCreateWithFlags");
    *out_event = (void*)ev;
    return rc;
}

NCE_API int nce_event_destroy(void* event) {
    if (event) (void)hipEventDestroy((hipEvent_t)event);
    return 0;
}

NCE_API int nce_event_record(void* event, void* stream) {
    return check_hip(hipEventRecord((hipEvent_t)event, (hipStream_t)stream), "hipEventRecord");
}

NCE_API int nce_stream_wait_event(void* stream, void* event) {
    return check_hip(hipStreamWaitEvent((hipStream_t)stream, (hipEvent_t)event, 0), "hipStreamWaitEvent");
}

int nce_stream_begin_capture(void* stream) {
    return check_hip(hipStreamBeginCapture((hipStream_t)stream, hipStreamCaptureModeGlobal), "hipStreamBeginCapture");
}

int nce_stream_end_capture(void* stream, void** out_graph) {
    hipGraph_t g = nullptr;
    int rc = check_hip(hipStreamEndCapture((hipStream_t)stream, &g), "hipStreamEndCapture");
    *out_graph = (void*)g;
    return rc;
}

int nce_graph_instantiate(void* graph, void** out_exec) {
    hipGraphExec_t ge = nullptr;
    int rc = check_hip(hipGraphInstantiate(&ge, (hipGraph_t)graph, nullptr, nullptr, 0), "hipGraphInstantiate");
    *out_exec = (void*)ge;
    return rc;
}

int nce_graph_launch(void* graph_exec, void* stream) {
    return check_hip(hipGraphLaunch((hipGraphExec_t)graph_exec, (hipStream_t)stream), "hipGraphLaunch");
}

int nce_graph_destroy(void* graph, void* graph_exec) {
    if (graph_exec) (void)hipGraphExecDestroy((hipGraphExec_t)graph_exec);
    if (graph) (void)hipGraphDestroy((hipGraph_t)graph);
    return 0;
}

} // extern "C"
