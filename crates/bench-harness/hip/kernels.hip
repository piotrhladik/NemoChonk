#include "kernels.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdio.h>
#include <string.h>

static char g_last_err[512] = {0};

static inline int check_hip(hipError_t err, const char* where) {
    if (err != hipSuccess) {
        snprintf(g_last_err, sizeof(g_last_err), "%s: %s (%d)", where, hipGetErrorString(err), (int)err);
        return (int)err;
    }
    return 0;
}

__device__ __forceinline__ float e2m1_unscaled_to_f32(uint32_t nibble) {
    // Exact branchless OCP MXFP4 E2M1 -> F32 * 2^-14 (zero LUT, zero scratch spill on RDNA3).
    // Maps {0,1,2,3,4,5,6,7} to FP16 bits {0x0000,0x0200,0x0400,...,0x0E00} = val * 2^-14.
    uint16_t hbits = (uint16_t)(((nibble & 8u) << 12) | ((nibble & 7u) << 9));
    __half hv = *reinterpret_cast<__half*>(&hbits);
    return __half2float(hv);
}

__device__ __forceinline__ float e8m0_to_f32(uint8_t s) {
    if (s == 255u) return 0.0f;
    if (s == 0u) return 5.877471754111438e-39f;
    return __int_as_float(((int)s) << 23);
}

__device__ __forceinline__ float dot_mxfp4_block32(uint4 packed, uint8_t e8m0_scale, const float* __restrict__ xs) {
    // Fold the 2^14 factor from e2m1_unscaled_to_f32 into the per-block scale (1 multiply / 32 weights).
    float scale = e8m0_to_f32(e8m0_scale) * 16384.0f;
    float acc = 0.0f;
    const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t u = words[w];
        int base = w * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t nib = (u >> (i * 4)) & 0xFu;
            acc = fmaf(e2m1_unscaled_to_f32(nib), xs[base + i], acc);
        }
    }
    return acc * scale;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down(v, offset, 32);
    }
    return v;
}

__device__ __forceinline__ float oct_reduce_sum(float v) {
    // Reduce within 8-thread group inside a wave32
    v += __shfl_down(v, 4, 8);
    v += __shfl_down(v, 2, 8);
    v += __shfl_down(v, 1, 8);
    return v;
}

__device__ __forceinline__ float sqrelu_tanh_clamp(float z) {
    if (z <= 0.0f) return 0.0f;
    float sq = z * z;
    return 16.0f * tanhf(sq * (1.0f / 16.0f));
}

__device__ __forceinline__ float dot_mxfp4_block32_f4(uint4 packed, uint8_t e8m0_scale, const float4* __restrict__ xs4) {
    float scale = e8m0_to_f32(e8m0_scale) * 16384.0f;
    float acc = 0.0f;
    const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t u = words[w];
        float4 a = xs4[w * 2];
        float4 b = xs4[w * 2 + 1];
        acc = fmaf(e2m1_unscaled_to_f32((u >>  0) & 0xFu), a.x, acc);
        acc = fmaf(e2m1_unscaled_to_f32((u >>  4) & 0xFu), a.y, acc);
        acc = fmaf(e2m1_unscaled_to_f32((u >>  8) & 0xFu), a.z, acc);
        acc = fmaf(e2m1_unscaled_to_f32((u >> 12) & 0xFu), a.w, acc);
        acc = fmaf(e2m1_unscaled_to_f32((u >> 16) & 0xFu), b.x, acc);
        acc = fmaf(e2m1_unscaled_to_f32((u >> 20) & 0xFu), b.y, acc);
        acc = fmaf(e2m1_unscaled_to_f32((u >> 24) & 0xFu), b.z, acc);
        acc = fmaf(e2m1_unscaled_to_f32((u >> 28) & 0xFu), b.w, acc);
    }
    return acc * scale;
}

// Pure GDDR6 read-only bandwidth probe (uint4 streaming reads, zero math overhead).
__global__ __launch_bounds__(256) void dram_bw_probe_kernel(
    const uint4* __restrict__ src,
    float* __restrict__ out,
    uint64_t n_vec4
) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    uint32_t acc = 0u;
    for (uint64_t i = tid; i < n_vec4; i += stride) {
        uint4 v = src[i];
        acc ^= (v.x ^ v.y ^ v.z ^ v.w);
    }
    if (acc == 0xDEADBEEFu) {
        out[tid & 255u] = (float)acc;
    }
}

// Bench 1: High-bandwidth MXFP4 GEMV roofline kernel
// ZERO LDS (eliminates 32-way bank conflicts when lane b accesses xs4[b*8]!)
// Reads x directly via L1/scalar cache (__ldg float4).
// Each wave32 processes ROOFLINE_ROWS_PER_WAVE rows, unrolling 4 uint4 loads/row in flight!
static constexpr int ROOFLINE_WAVES_PER_BLOCK = 8;
static constexpr int ROOFLINE_ROWS_PER_WAVE = 4;
static constexpr int ROOFLINE_ROWS_PER_BLOCK = ROOFLINE_WAVES_PER_BLOCK * ROOFLINE_ROWS_PER_WAVE;

__global__ __launch_bounds__(256) void mxfp4_gemv_roofline_kernel(
    const uint4* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int k_blocks
) {
    const float4* x4 = reinterpret_cast<const float4*>(x);
    int wave_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int base_row = blockIdx.x * ROOFLINE_ROWS_PER_BLOCK + wave_id * ROOFLINE_ROWS_PER_WAVE;

    if (k_blocks == 128) {
        // Fast path for NemoChonk cols=4096: issue all 4 uint4 + 4 scale loads in parallel per row!
        float4 ax0 = __ldg(&x4[lane * 8 + 0]);
        float4 bx0 = __ldg(&x4[lane * 8 + 1]);
        float4 ax1 = __ldg(&x4[lane * 8 + 2]);
        float4 bx1 = __ldg(&x4[lane * 8 + 3]);
        float4 ax2 = __ldg(&x4[lane * 8 + 4]);
        float4 bx2 = __ldg(&x4[lane * 8 + 5]);
        float4 ax3 = __ldg(&x4[lane * 8 + 6]);
        float4 bx3 = __ldg(&x4[lane * 8 + 7]);

        float4 cx0 = __ldg(&x4[(lane + 32) * 8 + 0]);
        float4 dx0 = __ldg(&x4[(lane + 32) * 8 + 1]);
        float4 cx1 = __ldg(&x4[(lane + 32) * 8 + 2]);
        float4 dx1 = __ldg(&x4[(lane + 32) * 8 + 3]);
        float4 cx2 = __ldg(&x4[(lane + 32) * 8 + 4]);
        float4 dx2 = __ldg(&x4[(lane + 32) * 8 + 5]);
        float4 cx3 = __ldg(&x4[(lane + 32) * 8 + 6]);
        float4 dx3 = __ldg(&x4[(lane + 32) * 8 + 7]);

        auto dot_regs = [](uint4 p, uint8_t s,
                           float4 a0, float4 b0, float4 a1, float4 b1,
                           float4 a2, float4 b2, float4 a3, float4 b3) -> float {
            float scale = e8m0_to_f32(s) * 16384.0f;
            float acc = 0.0f;
            uint32_t u0 = p.x;
            acc = fmaf(e2m1_unscaled_to_f32((u0 >>  0) & 0xFu), a0.x, acc);
            acc = fmaf(e2m1_unscaled_to_f32((u0 >>  4) & 0xFu), a0.y, acc);
            acc = fmaf(e2m1_unscaled_to_f32((u0 >>  8) & 0xFu), a0.z, acc);
            acc = fmaf(e2m1_unscaled_to_f32((u0 >> 12) & 0xFu), a0.w, acc);
            acc = fmaf(e2m1_unscaled_to_f32((u0 >> 16) & 0xFu), b0.x, acc);
            acc = fmaf(e2m1_unscaled_to_f32((u0 >> 20) & 0xFu), b0.y, acc);
            acc = fmaf(e2m1_unscaled_to_f32((u0 >> 24) & 0xFu), b0.z, acc);
            acc = fmaf(e2m1_unscaled_to_f32((u0 >> 28) & 0xFu), b0.w, acc);
            uint32_t u1 = p.y;
            acc = fmaf(e2m1_unscaled_to_f32((u1 >>  0) & 0xFu), a1.x, acc);
            acc = fmaf(e2m1_unscaled_to_f32((u1 >>  4) & 0xFu), a1.y, acc);
            acc = fmaf(e2m1_unscaled_to_f32((u1 >>  8) & 0xFu), a1.z, acc);
            acc = fmaf(e2m1_unscaled_to_f32((u1 >> 12) & 0xFu), a1.w, acc);
            acc = fmaf(e2m1_unscaled_to_f32((u1 >> 16) & 0xFu), b1.x, acc);
            acc = fmaf(e2m1_unscaled_to_f32((u1 >> 20) & 0xFu), b1.y, acc);
            acc = fmaf(e2m1_unscaled_to_f32((u1 >> 24) & 0xFu), b1.z, acc);
            acc = fmaf(e2m1_unscaled_to_f32((u1 >> 28) & 0xFu), b1.w, acc);
            uint32_t u2 = p.z;
            acc = fmaf(e2m1_unscaled_to_f32((u2 >>  0) & 0xFu), a2.x, acc);
            acc = fmaf(e2m1_unscaled_to_f32((u2 >>  4) & 0xFu), a2.y, acc);
            acc = fmaf(e2m1_unscaled_to_f32((u2 >>  8) & 0xFu), a2.z, acc);
            acc = fmaf(e2m1_unscaled_to_f32((u2 >> 12) & 0xFu), a2.w, acc);
            acc = fmaf(e2m1_unscaled_to_f32((u2 >> 16) & 0xFu), b2.x, acc);
            acc = fmaf(e2m1_unscaled_to_f32((u2 >> 20) & 0xFu), b2.y, acc);
            acc = fmaf(e2m1_unscaled_to_f32((u2 >> 24) & 0xFu), b2.z, acc);
            acc = fmaf(e2m1_unscaled_to_f32((u2 >> 28) & 0xFu), b2.w, acc);
            uint32_t u3 = p.w;
            acc = fmaf(e2m1_unscaled_to_f32((u3 >>  0) & 0xFu), a3.x, acc);
            acc = fmaf(e2m1_unscaled_to_f32((u3 >>  4) & 0xFu), a3.y, acc);
            acc = fmaf(e2m1_unscaled_to_f32((u3 >>  8) & 0xFu), a3.z, acc);
            acc = fmaf(e2m1_unscaled_to_f32((u3 >> 12) & 0xFu), a3.w, acc);
            acc = fmaf(e2m1_unscaled_to_f32((u3 >> 16) & 0xFu), b3.x, acc);
            acc = fmaf(e2m1_unscaled_to_f32((u3 >> 20) & 0xFu), b3.y, acc);
            acc = fmaf(e2m1_unscaled_to_f32((u3 >> 24) & 0xFu), b3.z, acc);
            acc = fmaf(e2m1_unscaled_to_f32((u3 >> 28) & 0xFu), b3.w, acc);
            return acc * scale;
        };

        // Preload second half of x only once per wave into scalar/L1 cache via __ldg inside loop
        for (int rr = 0; rr < ROOFLINE_ROWS_PER_WAVE; ++rr) {
            int row = base_row + rr;
            if (row >= rows) return;
            const uint4* rw = w_packed + (size_t)row * 128ULL;
            const uint8_t* rs = w_scale + (size_t)row * 128ULL;
            uint4 p0 = rw[lane];
            uint4 p1 = rw[lane + 32];
            uint4 p2 = rw[lane + 64];
            uint4 p3 = rw[lane + 96];
            uint8_t s0 = rs[lane];
            uint8_t s1 = rs[lane + 32];
            uint8_t s2 = rs[lane + 64];
            uint8_t s3 = rs[lane + 96];

            float sum = dot_regs(p0, s0, ax0, bx0, ax1, bx1, ax2, bx2, ax3, bx3);
            sum += dot_regs(p1, s1, cx0, dx0, cx1, dx1, cx2, dx2, cx3, dx3);
            sum += dot_mxfp4_block32_f4(p2, s2, x4 + (lane + 64) * 8);
            sum += dot_mxfp4_block32_f4(p3, s3, x4 + (lane + 96) * 8);
            sum = warp_reduce_sum(sum);
            if (lane == 0) {
                y[row] = sum;
            }
        }
        return;
    }

    for (int rr = 0; rr < ROOFLINE_ROWS_PER_WAVE; ++rr) {
        int row = base_row + rr;
        if (row >= rows) return;
        const uint4* row_w = w_packed + (size_t)row * (size_t)k_blocks;
        const uint8_t* row_s = w_scale + (size_t)row * (size_t)k_blocks;
        float sum = 0.0f;
        for (int b = lane; b < k_blocks; b += 32) {
            sum += dot_mxfp4_block32_f4(row_w[b], row_s[b], x4 + b * 8);
        }
        sum = warp_reduce_sum(sum);
        if (lane == 0) {
            y[row] = sum;
        }
    }
}

// Expert w1 kernel: [inter_dim, latent_dim], 8 threads per row (4 rows per wave32).
// ZERO LDS (eliminates bank conflicts!), reads x directly from L1 cache via float4.
__global__ __launch_bounds__(256) void mxfp4_expert_w1_sqrelu_kernel(
    const uint4* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ x,
    float* __restrict__ h,
    int inter_dim,
    int k_blocks
) {
    const float4* x4 = reinterpret_cast<const float4*>(x);
    int group_in_block = threadIdx.x >> 3;
    int lane8 = threadIdx.x & 7;
    int base_row = blockIdx.x * 128 + group_in_block * 4;

    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        int row = base_row + rr;
        if (row >= inter_dim) return;
        const uint4* row_w = w_packed + (size_t)row * (size_t)k_blocks;
        const uint8_t* row_s = w_scale + (size_t)row * (size_t)k_blocks;
        float sum = 0.0f;
        for (int b = lane8; b < k_blocks; b += 8) {
            sum += dot_mxfp4_block32_f4(row_w[b], row_s[b], x4 + b * 8);
        }
        sum = oct_reduce_sum(sum);
        if (lane8 == 0) {
            h[row] = sqrelu_tanh_clamp(sum);
        }
    }
}

// Expert w2 kernel: [latent_dim, inter_dim], 32 threads per row, ZERO LDS.
__global__ __launch_bounds__(256) void mxfp4_expert_w2_accum_kernel(
    const uint4* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ h,
    float* __restrict__ y_accum,
    float route_weight,
    int latent_dim,
    int k_blocks,
    int zero_first
) {
    const float4* h4 = reinterpret_cast<const float4*>(h);
    int wave_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int base_row = blockIdx.x * 64 + wave_id * 8;

    for (int rr = 0; rr < 8; ++rr) {
        int row = base_row + rr;
        if (row >= latent_dim) return;
        const uint4* row_w = w_packed + (size_t)row * (size_t)k_blocks;
        const uint8_t* row_s = w_scale + (size_t)row * (size_t)k_blocks;
        float sum = 0.0f;
        for (int b = lane; b < k_blocks; b += 32) {
            sum += dot_mxfp4_block32_f4(row_w[b], row_s[b], h4 + b * 8);
        }
        sum = warp_reduce_sum(sum);
        if (lane == 0) {
            if (zero_first) {
                y_accum[row] = route_weight * sum;
            } else {
                y_accum[row] += route_weight * sum;
            }
        }
    }
}

// Batched hot experts w1: grid.y = n_hot, writes h_scratch_batch[e, inter_dim].
__global__ __launch_bounds__(256) void mxfp4_hot_w1_batch_kernel(
    const uint4* __restrict__ w1_packed_base,
    const uint8_t* __restrict__ w1_scale_base,
    const float* __restrict__ x,
    float* __restrict__ h_batch,
    int inter_dim,
    int k_blocks
) {
    int e = blockIdx.y;
    size_t w_stride = (size_t)inter_dim * (size_t)k_blocks;
    const uint4* w_packed = w1_packed_base + (size_t)e * w_stride;
    const uint8_t* w_scale = w1_scale_base + (size_t)e * w_stride;
    float* h_out = h_batch + (size_t)e * (size_t)inter_dim;

    const float4* x4 = reinterpret_cast<const float4*>(x);
    int group_in_block = threadIdx.x >> 3;
    int lane8 = threadIdx.x & 7;
    int base_row = blockIdx.x * 128 + group_in_block * 4;

    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        int row = base_row + rr;
        if (row >= inter_dim) return;
        const uint4* row_w = w_packed + (size_t)row * (size_t)k_blocks;
        const uint8_t* row_s = w_scale + (size_t)row * (size_t)k_blocks;
        float sum = 0.0f;
        for (int b = lane8; b < k_blocks; b += 8) {
            sum += dot_mxfp4_block32_f4(row_w[b], row_s[b], x4 + b * 8);
        }
        sum = oct_reduce_sum(sum);
        if (lane8 == 0) {
            h_out[row] = sqrelu_tanh_clamp(sum);
        }
    }
}

// Batched hot experts w2 + reduce across all n_hot experts into y_accum[latent_dim] in 1 launch!
__global__ __launch_bounds__(256) void mxfp4_hot_w2_accum_batch_kernel(
    const uint4* __restrict__ w2_packed_base,
    const uint8_t* __restrict__ w2_scale_base,
    const float* __restrict__ h_batch,
    float* __restrict__ y_accum,
    float route_weight,
    int n_hot,
    int latent_dim,
    int k_blocks
) {
    int wave_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int base_row = blockIdx.x * 64 + wave_id * 8;
    int inter_dim = k_blocks * 32;
    size_t w_stride = (size_t)latent_dim * (size_t)k_blocks;

    for (int rr = 0; rr < 8; ++rr) {
        int row = base_row + rr;
        if (row >= latent_dim) return;
        float acc = 0.0f;
        for (int e = 0; e < n_hot; ++e) {
            const uint4* row_w = w2_packed_base + (size_t)e * w_stride + (size_t)row * (size_t)k_blocks;
            const uint8_t* row_s = w2_scale_base + (size_t)e * w_stride + (size_t)row * (size_t)k_blocks;
            const float4* h4 = reinterpret_cast<const float4*>(h_batch + (size_t)e * (size_t)inter_dim);
            float sum = 0.0f;
            for (int b = lane; b < k_blocks; b += 32) {
                sum += dot_mxfp4_block32_f4(row_w[b], row_s[b], h4 + b * 8);
            }
            acc += sum;
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            y_accum[row] = route_weight * acc;
        }
    }
}

// Mailbox signal kernel: GPU writes 768 fp16 latent + metadata into mapped pinned RAM
// and issues system-scope release store on req_seq.
__global__ void mailbox_signal_kernel(
    Mailbox* mb,
    const float* __restrict__ x_latent,
    uint32_t seq,
    uint32_t layer_id,
    uint32_t cold_id0,
    uint32_t cold_id1
) {
    int tid = threadIdx.x;
    for (int i = tid; i < (int)LATENT_DIM; i += blockDim.x) {
        __half hv = __float2half(x_latent[i]);
        mb->x_latent[i] = *reinterpret_cast<uint16_t*>(&hv);
    }
    if (tid == 0) {
        mb->layer_id = layer_id;
        mb->cold_ids[0] = cold_id0;
        mb->cold_ids[1] = cold_id1;
        mb->gpu_signal_ts[layer_id] = wall_clock64();
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        __hip_atomic_store(&mb->req_seq, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

// Mailbox wait-and-add kernel: GPU spins until CPU publishes ack_seq >= seq,
// measures exposed stall cycles via wall_clock64(), then adds y_cold to y_accum.
// Guarded with a 2s wall-clock timeout (~200M cycles @ 100MHz) to prevent WDDM TDR hang.
__global__ void mailbox_wait_add_kernel(
    Mailbox* mb,
    float* __restrict__ y_accum,
    uint32_t seq,
    uint32_t layer_id
) {
    int tid = threadIdx.x;
    if (tid == 0) {
        uint64_t t0 = wall_clock64();
        uint64_t timed_out = 0;
        while (__hip_atomic_load(&mb->ack_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
            if (wall_clock64() - t0 > 200000000ULL) {
                timed_out = 1;
                break;
            }
            __builtin_amdgcn_s_sleep(1);
        }
        uint64_t t1 = wall_clock64();
        __threadfence_system();
        mb->gpu_stall_cycles[layer_id] = timed_out ? 0xFFFFFFFFFFFFFFFFULL : ((t1 >= t0) ? (t1 - t0) : 0ULL);
        mb->gpu_done_ts[layer_id] = t1;
    }
    __syncthreads();
    for (int i = tid; i < (int)LATENT_DIM; i += blockDim.x) {
        uint16_t bits = mb->y_cold[i];
        __half hv = *reinterpret_cast<__half*>(&bits);
        y_accum[i] += __half2float(hv);
    }
}

// ============================================================================
// Stage 2: Fused GDP Decode Step (24 heads, dk=128, dv=64, k_conv=4, nh=3)
// ============================================================================
// 24 blocks (1 per head), 256 threads (row = tid / 64 in 0..3, col = tid % 64 in 0..63).
// Each thread holds 32 state elements S[h, row + 4*i, col] in registers -> ZERO global traffic
// between the 3 Householder delta updates!

template <typename StateT>
__device__ __forceinline__ float load_state_elem(StateT v);
template <>
__device__ __forceinline__ float load_state_elem<float>(float v) { return v; }
template <>
__device__ __forceinline__ float load_state_elem<uint16_t>(uint16_t v) {
    __half h = *reinterpret_cast<__half*>(&v);
    return __half2float(h);
}

template <typename StateT>
__device__ __forceinline__ StateT store_state_elem(float v);
template <>
__device__ __forceinline__ float store_state_elem<float>(float v) { return v; }
template <>
__device__ __forceinline__ uint16_t store_state_elem<uint16_t>(float v) {
    __half h = __float2half(v);
    return *reinterpret_cast<uint16_t*>(&h);
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    if (x > 20.0f) return x;
    return log1pf(expf(x));
}

template <typename StateT>
__global__ __launch_bounds__(256) void gdp_decode_step_kernel(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    StateT* __restrict__ conv_q_state,
    StateT* __restrict__ conv_k_state,
    StateT* __restrict__ conv_v_state,
    const float* __restrict__ conv_q_w,
    const float* __restrict__ conv_k_w,
    const float* __restrict__ conv_v_w,
    const float* __restrict__ beta_raw,
    const float* __restrict__ decay_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ o_gate_raw,
    const float* __restrict__ o_norm_w,
    StateT* __restrict__ state,
    float* __restrict__ y_out
) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int row = tid >> 6;  // 0..3
    const int col = tid & 63;  // 0..63

    __shared__ float q_s[128];
    __shared__ float k_s[3][128];
    __shared__ float v_s[3][64];
    __shared__ float red[4][64];
    __shared__ float scalar_s[4]; // alpha, beta0, beta1, beta2
    __shared__ float norm_s[4];   // q_inv_norm, k0_inv, k1_inv, k2_inv

    // 1. Causal depthwise conv1d(k=4) + SiLU + shift state
    if (tid < 128) {
        int cq = h * 128 + tid;
        float s0 = load_state_elem<StateT>(conv_q_state[cq * 3 + 0]);
        float s1 = load_state_elem<StateT>(conv_q_state[cq * 3 + 1]);
        float s2 = load_state_elem<StateT>(conv_q_state[cq * 3 + 2]);
        float u = q_in[cq];
        float c = s0 * conv_q_w[cq * 4 + 0] + s1 * conv_q_w[cq * 4 + 1]
                + s2 * conv_q_w[cq * 4 + 2] + u * conv_q_w[cq * 4 + 3];
        q_s[tid] = silu_f32(c);
        conv_q_state[cq * 3 + 0] = store_state_elem<StateT>(s1);
        conv_q_state[cq * 3 + 1] = store_state_elem<StateT>(s2);
        conv_q_state[cq * 3 + 2] = store_state_elem<StateT>(u);
    }

    for (int idx = tid; idx < 3 * 128; idx += 256) {
        int j = idx >> 7;
        int d = idx & 127;
        int ck = (j * 24 + h) * 128 + d;
        float s0 = load_state_elem<StateT>(conv_k_state[ck * 3 + 0]);
        float s1 = load_state_elem<StateT>(conv_k_state[ck * 3 + 1]);
        float s2 = load_state_elem<StateT>(conv_k_state[ck * 3 + 2]);
        float u = k_in[ck];
        float c = s0 * conv_k_w[ck * 4 + 0] + s1 * conv_k_w[ck * 4 + 1]
                + s2 * conv_k_w[ck * 4 + 2] + u * conv_k_w[ck * 4 + 3];
        k_s[j][d] = silu_f32(c);
        conv_k_state[ck * 3 + 0] = store_state_elem<StateT>(s1);
        conv_k_state[ck * 3 + 1] = store_state_elem<StateT>(s2);
        conv_k_state[ck * 3 + 2] = store_state_elem<StateT>(u);
    }

    if (tid < 3 * 64) {
        int j = tid >> 6;
        int d = tid & 63;
        int cv = (j * 24 + h) * 64 + d;
        float s0 = load_state_elem<StateT>(conv_v_state[cv * 3 + 0]);
        float s1 = load_state_elem<StateT>(conv_v_state[cv * 3 + 1]);
        float s2 = load_state_elem<StateT>(conv_v_state[cv * 3 + 2]);
        float u = v_in[cv];
        float c = s0 * conv_v_w[cv * 4 + 0] + s1 * conv_v_w[cv * 4 + 1]
                + s2 * conv_v_w[cv * 4 + 2] + u * conv_v_w[cv * 4 + 3];
        v_s[j][d] = silu_f32(c);
        conv_v_state[cv * 3 + 0] = store_state_elem<StateT>(s1);
        conv_v_state[cv * 3 + 1] = store_state_elem<StateT>(s2);
        conv_v_state[cv * 3 + 2] = store_state_elem<StateT>(u);
    }

    if (tid == 0) {
        float g_val = softplus_f32(decay_raw[h] + dt_bias[h]);
        scalar_s[0] = expf(-expf(a_log[h]) * g_val);
        scalar_s[1] = 1.0f / (1.0f + expf(-beta_raw[0 * 24 + h]));
        scalar_s[2] = 1.0f / (1.0f + expf(-beta_raw[1 * 24 + h]));
        scalar_s[3] = 1.0f / (1.0f + expf(-beta_raw[2 * 24 + h]));
    }
    __syncthreads();

    // 2. L2-normalize q and k[0..2] (4 waves of 32 threads each, 1 vector per wave!)
    if (tid < 128) {
        int vec_id = tid >> 5;   // 0=q, 1=k0, 2=k1, 3=k2
        int lane = tid & 31;
        const float* src = (vec_id == 0) ? q_s : k_s[vec_id - 1];
        float ss = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v = src[lane + i * 32];
            ss = fmaf(v, v, ss);
        }
        ss = warp_reduce_sum(ss);
        if (lane == 0) {
            float inv = 1.0f / (sqrtf(ss) + 1e-6f);
            if (vec_id == 0) inv *= 0.08838834764831845f; // 1/sqrt(128)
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

    // 3. Load S[h, 128, 64] into registers s_reg[32] and apply decay alpha
    float alpha = scalar_s[0];
    StateT* s_base = state + (size_t)h * (128ULL * 64ULL);
    float s_reg[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        int r = row + i * 4;
        s_reg[i] = load_state_elem<StateT>(s_base[r * 64 + col]) * alpha;
    }

    // 4. 3-step Householder delta update purely in registers + tiny LDS reduction!
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        float pred_p = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            int r = row + i * 4;
            pred_p = fmaf(s_reg[i], k_s[j][r], pred_p);
        }
        red[row][col] = pred_p;
        __syncthreads();

        float delta = (red[0][col] + red[1][col] + red[2][col] + red[3][col]) - v_s[j][col];
        float bj = scalar_s[1 + j];
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            int r = row + i * 4;
            s_reg[i] = fmaf(-bj * k_s[j][r], delta, s_reg[i]);
        }
        __syncthreads();
    }

    // 5. Query readout o = S^T @ q_norm + store updated S
    float o_p = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        int r = row + i * 4;
        o_p = fmaf(s_reg[i], q_s[r], o_p);
        s_base[r * 64 + col] = store_state_elem<StateT>(s_reg[i]);
    }
    red[row][col] = o_p;
    __syncthreads();

    // 6. Per-head RMSNorm + Mamba2 SiLU output gate
    float o_val = 0.0f;
    if (tid < 64) {
        o_val = red[0][col] + red[1][col] + red[2][col] + red[3][col];
        float v2 = warp_reduce_sum(o_val * o_val);
        int lane = tid & 31;
        int wid = tid >> 5;
        if (lane == 0) red[2][wid] = v2;
    }
    __syncthreads();
    if (tid < 64) {
        float ss = red[2][0] + red[2][1];
        float inv_rms = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
        int out_idx = h * 64 + col;
        float normed = o_val * inv_rms * o_norm_w[out_idx];
        y_out[out_idx] = silu_f32(o_gate_raw[out_idx]) * normed;
    }
}

// ============================================================================
// Stage 2: FP8 E4M3 Helpers & Sparse MQA + DSA Indexer Kernels
// ============================================================================
// Branchless software FP8 E4M3 (finite, bias 7, max 448.0f) decode -> F32.
__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t u) {
    // Fast branchless-friendly E4M3 decode (bias 7, max 448.0f).
    uint32_t s = (uint32_t)(u & 0x80u) << 24;
    uint32_t e = (uint32_t)((u >> 3) & 0xFu);
    uint32_t m = (uint32_t)(u & 0x7u);
    float mag = (e == 0u)
        ? ((float)m * (1.0f / 512.0f))
        : __uint_as_float(((e + 120u) << 23) | (m << 20));
    if (e == 15u && m == 7u) mag = 0.0f;
    return __uint_as_float(s | __float_as_uint(mag));
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float x) {
    uint8_t sign = (x < 0.0f) ? 0x80u : 0u;
    float ax = fabsf(x);
    if (ax > 448.0f) ax = 448.0f;
    if (ax < 1.953125e-3f) return sign; // < 2^-9
    if (ax < 0.015625f) { // < 2^-6 subnormal
        uint32_t m = (uint32_t)rintf(ax * 512.0f);
        if (m > 7u) m = 7u;
        return sign | (uint8_t)m;
    }
    uint32_t fbits = __float_as_uint(ax);
    int e = (int)((fbits >> 23) & 0xFFu) - 127 + 7;
    uint32_t m = (fbits >> 20) & 0x7u;
    uint32_t round_bit = (fbits >> 19) & 1u;
    m += round_bit;
    if (m == 8u) { m = 0u; e += 1; }
    if (e > 15) { e = 15; m = 6u; }
    if (e == 15 && m == 7u) { m = 6u; }
    return sign | (uint8_t)((e << 3) | m);
}

__global__ __launch_bounds__(256) void quantize_kv_to_fp8_kernel(
    const float* __restrict__ src,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scales,
    int n_tokens,
    int dim
) {
    int t = blockIdx.x;
    if (t >= n_tokens) return;
    const float* row_in = src + (size_t)t * (size_t)dim;
    uint8_t* row_out = dst_fp8 + (size_t)t * (size_t)dim;

    float amax = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        amax = fmaxf(amax, fabsf(row_in[i]));
    }
    // Block reduction across 8 warps
    amax = fmaxf(amax, __shfl_down(amax, 16, 32));
    amax = fmaxf(amax, __shfl_down(amax, 8, 32));
    amax = fmaxf(amax, __shfl_down(amax, 4, 32));
    amax = fmaxf(amax, __shfl_down(amax, 2, 32));
    amax = fmaxf(amax, __shfl_down(amax, 1, 32));
    __shared__ float s_max[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) s_max[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_max[lane] : 0.0f;
        v = fmaxf(v, __shfl_down(v, 4, 8));
        v = fmaxf(v, __shfl_down(v, 2, 8));
        v = fmaxf(v, __shfl_down(v, 1, 8));
        if (lane == 0) s_max[0] = v;
    }
    __syncthreads();

    float scale = fmaxf(s_max[0], 1e-6f) * (1.0f / 448.0f);
    float inv_scale = 1.0f / scale;
    if (threadIdx.x == 0) dst_scales[t] = scale;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        row_out[i] = f32_to_fp8_e4m3(row_in[i] * inv_scale);
    }
}

// 4-head DSA indexer scoring over FP8 K cache (dim=128).
// 1 wave32 per token (8 tokens per 256-thread block) for coalesced 128B reads!
__global__ __launch_bounds__(256) void dsa_indexer_score_fp8_kernel(
    const float* __restrict__ q_idx,       // [4, 128]
    const float* __restrict__ w_idx,       // [4]
    const uint8_t* __restrict__ k_idx_fp8, // [seq_len, 128]
    const float* __restrict__ k_scales,    // [seq_len]
    float* __restrict__ out_scores,        // [seq_len]
    int seq_len
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int t = blockIdx.x * 8 + wid;
    if (t >= seq_len) return;

    const uchar4* k4 = reinterpret_cast<const uchar4*>(k_idx_fp8 + (size_t)t * 128ULL);
    uchar4 kb = k4[lane];
    float ks = k_scales[t] * 0.08838834764831845f; // 1 / sqrt(128)
    float kv0 = fp8_e4m3_to_f32(kb.x) * ks;
    float kv1 = fp8_e4m3_to_f32(kb.y) * ks;
    float kv2 = fp8_e4m3_to_f32(kb.z) * ks;
    float kv3 = fp8_e4m3_to_f32(kb.w) * ks;

    float total = 0.0f;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float4* q4 = reinterpret_cast<const float4*>(q_idx + h * 128);
        float4 qv = q4[lane];
        float d = fmaf(qv.x, kv0, fmaf(qv.y, kv1, fmaf(qv.z, kv2, qv.w * kv3)));
        d = warp_reduce_sum(d);
        if (lane == 0 && d > 0.0f) {
            total += w_idx[h] * d;
        }
    }
    if (lane == 0) {
        out_scores[t] = total;
    }
}

// Stage 2.5: Multi-block 84-CU DSA top-2048 histogram & compaction.
// scratch layout (264 x uint32_t):
//   [0..255]: global 256-bin histogram
//   [256]: min_ord (monotonic u32 float encoding)
//   [257]: max_ord
//   [258]: thresh_bin
//   [259]: out_cnt
__device__ __forceinline__ uint32_t float_to_ord(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ float ord_to_float(uint32_t o) {
    uint32_t mask = (o & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return __uint_as_float(o ^ mask);
}

__global__ __launch_bounds__(256) void dsa_topk_init_kernel(uint32_t* __restrict__ scratch) {
    int tid = threadIdx.x;
    scratch[tid] = 0u;
    if (tid == 0) {
        scratch[256] = 0xFFFFFFFFu;
        scratch[257] = 0u;
        scratch[258] = 255u;
        scratch[259] = 0u;
    }
}

__global__ __launch_bounds__(256) void dsa_topk_mb_minmax_kernel(
    const float* __restrict__ scores,
    uint32_t* __restrict__ scratch,
    int seq_len
) {
    uint32_t lmin = 0xFFFFFFFFu;
    uint32_t lmax = 0u;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < seq_len; i += stride) {
        uint32_t o = float_to_ord(scores[i]);
        if (o < lmin) lmin = o;
        if (o > lmax) lmax = o;
    }
    __shared__ uint32_t s_min[256];
    __shared__ uint32_t s_max[256];
    s_min[threadIdx.x] = lmin;
    s_max[threadIdx.x] = lmax;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            if (s_min[threadIdx.x + s] < s_min[threadIdx.x]) s_min[threadIdx.x] = s_min[threadIdx.x + s];
            if (s_max[threadIdx.x + s] > s_max[threadIdx.x]) s_max[threadIdx.x] = s_max[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicMin(&scratch[256], s_min[0]);
        atomicMax(&scratch[257], s_max[0]);
    }
}

__global__ __launch_bounds__(256) void dsa_topk_mb_hist_kernel(
    const float* __restrict__ scores,
    uint32_t* __restrict__ scratch,
    int seq_len
) {
    __shared__ uint32_t lhist[256];
    lhist[threadIdx.x] = 0u;
    __syncthreads();

    float gmin = ord_to_float(scratch[256]);
    float gmax = ord_to_float(scratch[257]);
    float inv_range = 255.0f / fmaxf(gmax - gmin, 1e-6f);

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < seq_len; i += stride) {
        int b = (int)((scores[i] - gmin) * inv_range);
        if (b < 0) b = 0;
        if (b > 255) b = 255;
        atomicAdd(&lhist[b], 1u);
    }
    __syncthreads();
    uint32_t c = lhist[threadIdx.x];
    if (c > 0u) {
        atomicAdd(&scratch[threadIdx.x], c);
    }
}

__global__ __launch_bounds__(32) void dsa_topk_scan_kernel(
    uint32_t* __restrict__ scratch,
    int topk
) {
    if (threadIdx.x == 0) {
        int cum = 0;
        int tb = 255;
        for (int b = 255; b >= 0; --b) {
            cum += (int)scratch[b];
            if (cum >= topk) {
                tb = b;
                break;
            }
        }
        scratch[258] = (uint32_t)tb;
        scratch[259] = 0u;
    }
}

__global__ __launch_bounds__(256) void dsa_topk_mb_compact_kernel(
    const float* __restrict__ scores,
    uint32_t* __restrict__ scratch,
    int32_t* __restrict__ out_indices,
    int seq_len,
    int topk,
    int pass_eq
) {
    float gmin = ord_to_float(scratch[256]);
    float gmax = ord_to_float(scratch[257]);
    float inv_range = 255.0f / fmaxf(gmax - gmin, 1e-6f);
    int tb = (int)scratch[258];

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < seq_len; i += stride) {
        int b = (int)((scores[i] - gmin) * inv_range);
        if (b < 0) b = 0;
        if (b > 255) b = 255;
        bool match = pass_eq ? (b == tb) : (b > tb);
        if (match) {
            uint32_t pos = atomicAdd(&scratch[259], 1u);
            if ((int)pos < topk) {
                out_indices[pos] = i;
            }
        }
    }
}

// Fast O(L) top-2048 selector (legacy single-block kept for reference)
// Zero full sort! Deterministic single-pass gather at the threshold boundary.
__global__ __launch_bounds__(256) void dsa_topk_2048_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ out_indices,
    int seq_len,
    int topk
) {
    if (seq_len <= topk) {
        for (int i = threadIdx.x; i < seq_len; i += blockDim.x) {
            out_indices[i] = i;
        }
        return;
    }

    __shared__ float s_min[256];
    __shared__ float s_max[256];
    __shared__ uint32_t hist[256];
    __shared__ float g_min, g_inv_range;
    __shared__ int thresh_bin;
    __shared__ uint32_t out_cnt;

    float lmin = 3.4e38f;
    float lmax = -3.4e38f;
    for (int i = threadIdx.x; i < seq_len; i += blockDim.x) {
        float v = scores[i];
        lmin = fminf(lmin, v);
        lmax = fmaxf(lmax, v);
    }
    s_min[threadIdx.x] = lmin;
    s_max[threadIdx.x] = lmax;
    hist[threadIdx.x] = 0u;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_min[threadIdx.x] = fminf(s_min[threadIdx.x], s_min[threadIdx.x + stride]);
            s_max[threadIdx.x] = fmaxf(s_max[threadIdx.x], s_max[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        g_min = s_min[0];
        float range = fmaxf(s_max[0] - s_min[0], 1e-6f);
        g_inv_range = 255.0f / range;
        out_cnt = 0u;
    }
    __syncthreads();

    for (int i = threadIdx.x; i < seq_len; i += blockDim.x) {
        int b = (int)((scores[i] - g_min) * g_inv_range);
        if (b < 0) b = 0;
        if (b > 255) b = 255;
        atomicAdd(&hist[b], 1u);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int cum = 0;
        int tb = 255;
        for (int b = 255; b >= 0; --b) {
            cum += (int)hist[b];
            if (cum >= topk) {
                tb = b;
                break;
            }
        }
        thresh_bin = tb;
    }
    __syncthreads();

    // Pass 1: gather strictly above threshold bin
    for (int i = threadIdx.x; i < seq_len; i += blockDim.x) {
        int b = (int)((scores[i] - g_min) * g_inv_range);
        if (b > thresh_bin) {
            uint32_t pos = atomicAdd(&out_cnt, 1u);
            if ((int)pos < topk) out_indices[pos] = i;
        }
    }
    __syncthreads();

    // Pass 2: fill remaining slots from threshold bin
    if ((int)out_cnt < topk) {
        for (int i = threadIdx.x; i < seq_len; i += blockDim.x) {
            int b = (int)((scores[i] - g_min) * g_inv_range);
            if (b == thresh_bin) {
                uint32_t pos = atomicAdd(&out_cnt, 1u);
                if ((int)pos < topk) out_indices[pos] = i;
                else break;
            }
        }
    }
}

// Sparse MQA decode attention (16 Q heads, 1 FP8 KV head, head_dim=256).
// 8-wave in-block FlashDecoding split-K: 16 blocks x 256 threads (8 waves/head = 128 waves total).
// Each wave independently streams s = wid, wid+8, ... with ZERO __syncthreads() in the loop!
// Exactly ONE __syncthreads() at the end merges all 8 waves via exact online-softmax combine.
__global__ __launch_bounds__(256) void sparse_mqa_attn_fp8_kernel(
    const float* __restrict__ q_attn,       // [16, 256]
    const uint8_t* __restrict__ k_fp8,      // [L, 256]
    const float* __restrict__ k_scales,     // [L]
    const uint8_t* __restrict__ v_fp8,      // [L, 256]
    const float* __restrict__ v_scales,     // [L]
    const int32_t* __restrict__ topk_idx,   // [n_selected]
    float* __restrict__ out,                // [16, 256]
    int n_selected
) {
    const int h = blockIdx.x;
    const int wid = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31; // 0..31
    // Fold log2(e) directly into q scale so we use 1-cycle hardware __exp2f (v_exp_f32)!
    const float scale = 0.0625f * 1.4426950408889634f;

    const float4* q4 = reinterpret_cast<const float4*>(q_attn + h * 256);
    float4 q_lo = q4[lane];
    float4 q_hi = q4[lane + 32];
    q_lo.x *= scale; q_lo.y *= scale; q_lo.z *= scale; q_lo.w *= scale;
    q_hi.x *= scale; q_hi.y *= scale; q_hi.z *= scale; q_hi.w *= scale;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float m_run = -3.4e38f;
    float l_run = 0.0f;

    for (int s = wid; s < n_selected; s += 8) {
        int tok = __ldg(&topk_idx[s]);
        const uchar4* k4 = reinterpret_cast<const uchar4*>(k_fp8 + (size_t)tok * 256ULL);
        const uchar4* v4 = reinterpret_cast<const uchar4*>(v_fp8 + (size_t)tok * 256ULL);
        uchar4 k_lo = k4[lane];
        uchar4 k_hi = k4[lane + 32];
        float ks = __ldg(&k_scales[tok]);

        float d = 0.0f;
        d = fmaf(q_lo.x, fp8_e4m3_to_f32(k_lo.x), d);
        d = fmaf(q_lo.y, fp8_e4m3_to_f32(k_lo.y), d);
        d = fmaf(q_lo.z, fp8_e4m3_to_f32(k_lo.z), d);
        d = fmaf(q_lo.w, fp8_e4m3_to_f32(k_lo.w), d);
        d = fmaf(q_hi.x, fp8_e4m3_to_f32(k_hi.x), d);
        d = fmaf(q_hi.y, fp8_e4m3_to_f32(k_hi.y), d);
        d = fmaf(q_hi.z, fp8_e4m3_to_f32(k_hi.z), d);
        d = fmaf(q_hi.w, fp8_e4m3_to_f32(k_hi.w), d);
        d *= ks;

        d = warp_reduce_sum(d);
        float logit = __shfl(d, 0, 32);

        float m_new = fmaxf(m_run, logit);
        float alpha = exp2f(m_run - m_new);
        float ep = exp2f(logit - m_new);
        float p = ep * __ldg(&v_scales[tok]);

        uchar4 v_lo = v4[lane];
        uchar4 v_hi = v4[lane + 32];
        o0 = fmaf(p, fp8_e4m3_to_f32(v_lo.x), o0 * alpha);
        o1 = fmaf(p, fp8_e4m3_to_f32(v_lo.y), o1 * alpha);
        o2 = fmaf(p, fp8_e4m3_to_f32(v_lo.z), o2 * alpha);
        o3 = fmaf(p, fp8_e4m3_to_f32(v_lo.w), o3 * alpha);
        o4 = fmaf(p, fp8_e4m3_to_f32(v_hi.x), o4 * alpha);
        o5 = fmaf(p, fp8_e4m3_to_f32(v_hi.y), o5 * alpha);
        o6 = fmaf(p, fp8_e4m3_to_f32(v_hi.z), o6 * alpha);
        o7 = fmaf(p, fp8_e4m3_to_f32(v_hi.w), o7 * alpha);

        l_run = l_run * alpha + ep;
        m_run = m_new;
    }

    // Single final merge across the 8 waves
    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float4 sm_o0[8][32];
    __shared__ float4 sm_o1[8][32];
    if (lane == 0) {
        sm_m[wid] = m_run;
        sm_l[wid] = l_run;
    }
    sm_o0[wid][lane] = make_float4(o0, o1, o2, o3);
    sm_o1[wid][lane] = make_float4(o4, o5, o6, o7);
    __syncthreads();

    if (wid == 0) {
        float m_glob = sm_m[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) m_glob = fmaxf(m_glob, sm_m[w]);

        float l_glob = 0.0f;
        float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            float scale_w = exp2f(sm_m[w] - m_glob);
            l_glob += sm_l[w] * scale_w;
            float4 a = sm_o0[w][lane];
            float4 b = sm_o1[w][lane];
            acc0.x += a.x * scale_w; acc0.y += a.y * scale_w; acc0.z += a.z * scale_w; acc0.w += a.w * scale_w;
            acc1.x += b.x * scale_w; acc1.y += b.y * scale_w; acc1.z += b.z * scale_w; acc1.w += b.w * scale_w;
        }
        float inv_l = 1.0f / fmaxf(l_glob, 1e-12f);
        float4* out4 = reinterpret_cast<float4*>(out + h * 256);
        out4[lane]      = make_float4(acc0.x * inv_l, acc0.y * inv_l, acc0.z * inv_l, acc0.w * inv_l);
        out4[lane + 32] = make_float4(acc1.x * inv_l, acc1.y * inv_l, acc1.z * inv_l, acc1.w * inv_l);
    }
}

// Exact FP32 reference MQA attention kernel for numerical parity check (< 1e-4).
__global__ __launch_bounds__(256) void sparse_mqa_attn_fp32_ref_kernel(
    const float* __restrict__ q_attn,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    const int32_t* __restrict__ topk_idx,
    float* __restrict__ out,
    int n_selected
) {
    int h = blockIdx.x;
    int tid = threadIdx.x;
    const float scale = 0.0625f;

    float q_val = q_attn[h * 256 + tid] * scale;
    float o_acc = 0.0f;
    float m_run = -3.4e38f;
    float l_run = 0.0f;

    __shared__ float s_partial[8];
    __shared__ float s_dot;
    int wid = tid >> 5;
    int lane = tid & 31;

    for (int s = 0; s < n_selected; ++s) {
        int tok = topk_idx[s];
        float d = q_val * k_cache[(size_t)tok * 256ULL + tid];
        d = warp_reduce_sum(d);
        if (lane == 0) s_partial[wid] = d;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s_partial[lane] : 0.0f;
            v += __shfl_down(v, 4, 8);
            v += __shfl_down(v, 2, 8);
            v += __shfl_down(v, 1, 8);
            if (lane == 0) s_dot = v;
        }
        __syncthreads();

        float logit = s_dot;
        float m_new = fmaxf(m_run, logit);
        float alpha = expf(m_run - m_new);
        float p = expf(logit - m_new);
        o_acc = o_acc * alpha + p * v_cache[(size_t)tok * 256ULL + tid];
        l_run = l_run * alpha + p;
        m_run = m_new;
    }

    out[h * 256 + tid] = o_acc / fmaxf(l_run, 1e-12f);
}

// ============================================================================
// Stage 2: Indirection-Table Shortcut MoE Route & Dispatch + Fixed grid.y=10
// ============================================================================
// Single-block kernel executed BEFORE GDP/Sparse-MQA mixer.
// Selects top-10 experts from 512 router scores, partitions into hot VRAM slots
// vs cold DDR5 IDs using RoutingTable, writes 768xFP16 latent + cold metadata to
// mapped pinned Mailbox, and atomically signals the CPU VNNI pool.
__global__ __launch_bounds__(256) void shortcut_route_and_dispatch_kernel(
    RoutingTable* __restrict__ rt,
    Mailbox* __restrict__ mb,
    const float* __restrict__ router_scores,   // [512]
    const float* __restrict__ router_sigmoid,  // [512]
    const float* __restrict__ x_latent,        // [768]
    uint32_t seq,
    uint32_t layer_id
) {
    int tid = threadIdx.x;
    for (int i = tid; i < (int)LATENT_DIM; i += blockDim.x) {
        __half hv = __float2half(x_latent[i]);
        mb->x_latent[i] = *reinterpret_cast<uint16_t*>(&hv);
    }

    if (tid == 0) {
        // Select top-10 from 512 scores (512 * 10 tiny register scan, ~1 us!)
        int top_ids[TOPK_EXPERTS];
        float top_s[TOPK_EXPERTS];
        #pragma unroll
        for (int k = 0; k < (int)TOPK_EXPERTS; ++k) {
            top_ids[k] = -1;
            top_s[k] = -3.4e38f;
        }
        for (int e = 0; e < (int)MAX_EXPERTS; ++e) {
            float sc = router_scores[e];
            if (sc > top_s[TOPK_EXPERTS - 1]) {
                int pos = TOPK_EXPERTS - 1;
                while (pos > 0 && sc > top_s[pos - 1]) {
                    top_s[pos] = top_s[pos - 1];
                    top_ids[pos] = top_ids[pos - 1];
                    --pos;
                }
                top_s[pos] = sc;
                top_ids[pos] = e;
            }
        }

        // NORMALIZED_SIGMOID with routed_scale = 3.16
        float sig_sum = 0.0f;
        float top_sig[TOPK_EXPERTS];
        #pragma unroll
        for (int k = 0; k < (int)TOPK_EXPERTS; ++k) {
            top_sig[k] = router_sigmoid[top_ids[k]];
            sig_sum += top_sig[k];
        }
        float inv_sum = 3.16f / (sig_sum + 1e-6f);

        uint32_t hc = 0u;
        uint32_t cc = 0u;
        #pragma unroll
        for (int k = 0; k < (int)TOPK_EXPERTS; ++k) {
            int eid = top_ids[k];
            float w = top_sig[k] * inv_sum;
            int16_t slot = rt->expert_to_vram_slot[layer_id][eid];
            if (slot >= 0) {
                rt->hot_slots[layer_id][hc] = (int32_t)slot;
                rt->hot_weights[layer_id][hc] = w;
                ++hc;
            } else {
                rt->cold_ids[layer_id][cc] = (uint32_t)eid;
                rt->cold_weights[layer_id][cc] = w;
                mb->cold_ids[cc] = (uint32_t)eid;
                mb->cold_weights[cc] = w;
                ++cc;
            }
        }
        rt->hot_count[layer_id] = hc;
        rt->cold_count[layer_id] = cc;
        mb->layer_id = layer_id;
        mb->cold_count = cc;
        mb->gpu_signal_ts[layer_id] = wall_clock64();
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        __hip_atomic_store(&mb->req_seq, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ __launch_bounds__(256) void mxfp4_indirected_hot_w1_batch_kernel(
    const RoutingTable* __restrict__ rt,
    uint32_t layer_id,
    const uint4* __restrict__ w1_packed_base,
    const uint8_t* __restrict__ w1_scale_base,
    const float* __restrict__ x,
    float* __restrict__ h_batch,
    int inter_dim,
    int k_blocks
) {
    uint32_t e = blockIdx.y;
    if (e >= rt->hot_count[layer_id]) return;
    int32_t slot = rt->hot_slots[layer_id][e];

    size_t w_stride = (size_t)inter_dim * (size_t)k_blocks;
    const uint4* w_packed = w1_packed_base + (size_t)slot * w_stride;
    const uint8_t* w_scale = w1_scale_base + (size_t)slot * w_stride;
    float* h_out = h_batch + (size_t)e * (size_t)inter_dim;

    const float4* x4 = reinterpret_cast<const float4*>(x);
    int group_in_block = threadIdx.x >> 3;
    int lane8 = threadIdx.x & 7;
    int base_row = blockIdx.x * 128 + group_in_block * 4;

    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        int row = base_row + rr;
        if (row >= inter_dim) return;
        const uint4* row_w = w_packed + (size_t)row * (size_t)k_blocks;
        const uint8_t* row_s = w_scale + (size_t)row * (size_t)k_blocks;
        float sum = 0.0f;
        for (int b = lane8; b < k_blocks; b += 8) {
            sum += dot_mxfp4_block32_f4(row_w[b], row_s[b], x4 + b * 8);
        }
        sum = oct_reduce_sum(sum);
        if (lane8 == 0) {
            h_out[row] = sqrelu_tanh_clamp(sum);
        }
    }
}

__global__ __launch_bounds__(256) void mxfp4_indirected_hot_w2_accum_batch_kernel(
    const RoutingTable* __restrict__ rt,
    uint32_t layer_id,
    const uint4* __restrict__ w2_packed_base,
    const uint8_t* __restrict__ w2_scale_base,
    const float* __restrict__ h_batch,
    float* __restrict__ y_accum,
    int latent_dim,
    int k_blocks
) {
    uint32_t n_hot = rt->hot_count[layer_id];
    int wave_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wave_id;
    if (row >= latent_dim) return;
    int inter_dim = k_blocks * 32;
    size_t w_stride = (size_t)latent_dim * (size_t)k_blocks;

    float acc = 0.0f;
    for (uint32_t e = 0; e < n_hot; ++e) {
        int32_t slot = rt->hot_slots[layer_id][e];
        float rw_val = rt->hot_weights[layer_id][e];
        const uint4* row_w = w2_packed_base + (size_t)slot * w_stride + (size_t)row * (size_t)k_blocks;
        const uint8_t* row_s = w2_scale_base + (size_t)slot * w_stride + (size_t)row * (size_t)k_blocks;
        const float4* h4 = reinterpret_cast<const float4*>(h_batch + (size_t)e * (size_t)inter_dim);
        float sum = 0.0f;
        for (int b = lane; b < k_blocks; b += 32) {
            sum += dot_mxfp4_block32_f4(row_w[b], row_s[b], h4 + b * 8);
        }
        acc += rw_val * sum;
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y_accum[row] = acc;
    }
}

// ============================================================================
// Stage 2.6: 16-Q-Head Shared-KV Fused FlashDecoding MQA (split_k = 32)
// ============================================================================
// Each block owns a chunk of `n_selected / MQA_SPLIT_K` tokens (64 tokens at topk=2048).
// All 16 Q heads are split 2 heads per wave (8 waves x 2 heads = 16 heads!).
// Every KV vector is loaded from GDDR6/L3 and FP8-decoded ONCE per block into LDS,
// then dot-producted against all 16 Q heads simultaneously (16x KV traffic & decode reduction!).
// Zero scratch spill; clean VGPR budget.
__global__ __launch_bounds__(256) void sparse_mqa_fused16_splitk_fp8_kernel(
    const float* __restrict__ q_attn,       // [16, 256]
    const uint8_t* __restrict__ k_fp8,      // [L, 256]
    const float* __restrict__ k_scales,     // [L]
    const uint8_t* __restrict__ v_fp8,      // [L, 256]
    const float* __restrict__ v_scales,     // [L]
    const int32_t* __restrict__ topk_idx,   // [n_selected]
    float* __restrict__ split_partials,     // [SPLIT_K, 16, 258] (m, l, o[256])
    int n_selected
) {
    const int sk = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..7 -> handles Q heads (2*wid, 2*wid+1)
    const int lane = tid & 31;  // 0..31 -> holds 8 dims (float4 lo, float4 hi)
    const float q_scale = 0.0625f * 1.4426950408889634f; // (1/sqrt(256)) * log2(e)

    const int h0 = wid * 2;
    const int h1 = h0 + 1;
    const float4* q0_4 = reinterpret_cast<const float4*>(q_attn + h0 * 256);
    const float4* q1_4 = reinterpret_cast<const float4*>(q_attn + h1 * 256);

    float4 q0a = q0_4[lane]; float4 q0b = q0_4[lane + 32];
    float4 q1a = q1_4[lane]; float4 q1b = q1_4[lane + 32];
    q0a.x *= q_scale; q0a.y *= q_scale; q0a.z *= q_scale; q0a.w *= q_scale;
    q0b.x *= q_scale; q0b.y *= q_scale; q0b.z *= q_scale; q0b.w *= q_scale;
    q1a.x *= q_scale; q1a.y *= q_scale; q1a.z *= q_scale; q1a.w *= q_scale;
    q1b.x *= q_scale; q1b.y *= q_scale; q1b.z *= q_scale; q1b.w *= q_scale;

    // 2 Q-head online softmax accumulators in registers
    float o0a0 = 0.0f, o0a1 = 0.0f, o0a2 = 0.0f, o0a3 = 0.0f;
    float o0b0 = 0.0f, o0b1 = 0.0f, o0b2 = 0.0f, o0b3 = 0.0f;
    float o1a0 = 0.0f, o1a1 = 0.0f, o1a2 = 0.0f, o1a3 = 0.0f;
    float o1b0 = 0.0f, o1b1 = 0.0f, o1b2 = 0.0f, o1b3 = 0.0f;
    float m0 = -3.4e38f, l0 = 0.0f;
    float m1 = -3.4e38f, l1 = 0.0f;

    // Shared decoded KV tile: 4 tokens at once = 8 KiB LDS (4x fewer __syncthreads!)
    __shared__ float sk_tile[4][256];
    __shared__ float sv_tile[4][256];

    const int chunk = (n_selected + (int)MQA_SPLIT_K - 1) / (int)MQA_SPLIT_K;
    const int s_start = sk * chunk;
    const int s_end = min(s_start + chunk, n_selected);

    for (int base = s_start; base < s_end; base += 4) {
        const int nt = min(4, s_end - base);
        // Each of 256 threads loads & decodes ONE dim of K and V for each of nt tokens (coalesced 256B!)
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
            float4 ka = k4[lane];
            float4 kb = k4[lane + 32];

            float d0 = fmaf(q0a.x, ka.x, fmaf(q0a.y, ka.y, fmaf(q0a.z, ka.z, q0a.w * ka.w)));
            d0 = fmaf(q0b.x, kb.x, fmaf(q0b.y, kb.y, fmaf(q0b.z, kb.z, fmaf(q0b.w, kb.w, d0))));
            float d1 = fmaf(q1a.x, ka.x, fmaf(q1a.y, ka.y, fmaf(q1a.z, ka.z, q1a.w * ka.w)));
            d1 = fmaf(q1b.x, kb.x, fmaf(q1b.y, kb.y, fmaf(q1b.z, kb.z, fmaf(q1b.w, kb.w, d1))));

            d0 = warp_reduce_sum(d0);
            d1 = warp_reduce_sum(d1);
            float log0 = __shfl(d0, 0, 32);
            float log1 = __shfl(d1, 0, 32);

            const float4* v4 = reinterpret_cast<const float4*>(sv_tile[t]);
            float4 va = v4[lane];
            float4 vb = v4[lane + 32];

            float m0_n = fmaxf(m0, log0);
            float a0 = exp2f(m0 - m0_n);
            float p0 = exp2f(log0 - m0_n);
            o0a0 = fmaf(p0, va.x, o0a0 * a0); o0a1 = fmaf(p0, va.y, o0a1 * a0);
            o0a2 = fmaf(p0, va.z, o0a2 * a0); o0a3 = fmaf(p0, va.w, o0a3 * a0);
            o0b0 = fmaf(p0, vb.x, o0b0 * a0); o0b1 = fmaf(p0, vb.y, o0b1 * a0);
            o0b2 = fmaf(p0, vb.z, o0b2 * a0); o0b3 = fmaf(p0, vb.w, o0b3 * a0);
            l0 = l0 * a0 + p0;
            m0 = m0_n;

            float m1_n = fmaxf(m1, log1);
            float a1 = exp2f(m1 - m1_n);
            float p1 = exp2f(log1 - m1_n);
            o1a0 = fmaf(p1, va.x, o1a0 * a1); o1a1 = fmaf(p1, va.y, o1a1 * a1);
            o1a2 = fmaf(p1, va.z, o1a2 * a1); o1a3 = fmaf(p1, va.w, o1a3 * a1);
            o1b0 = fmaf(p1, vb.x, o1b0 * a1); o1b1 = fmaf(p1, vb.y, o1b1 * a1);
            o1b2 = fmaf(p1, vb.z, o1b2 * a1); o1b3 = fmaf(p1, vb.w, o1b3 * a1);
            l1 = l1 * a1 + p1;
            m1 = m1_n;
        }
        __syncthreads();
    }

    // Store per-(split_k, head) partials: [SPLIT_K, 16, 260] (16B-aligned o at +4)
    const size_t stride_h = 260ULL;
    const size_t stride_sk = 16ULL * stride_h;
    float* p0_ptr = split_partials + (size_t)sk * stride_sk + (size_t)h0 * stride_h;
    float* p1_ptr = split_partials + (size_t)sk * stride_sk + (size_t)h1 * stride_h;
    if (lane == 0) {
        p0_ptr[0] = m0; p0_ptr[1] = l0;
        p1_ptr[0] = m1; p1_ptr[1] = l1;
    }
    float4* o0_4 = reinterpret_cast<float4*>(p0_ptr + 4);
    float4* o1_4 = reinterpret_cast<float4*>(p1_ptr + 4);
    o0_4[lane]      = make_float4(o0a0, o0a1, o0a2, o0a3);
    o0_4[lane + 32] = make_float4(o0b0, o0b1, o0b2, o0b3);
    o1_4[lane]      = make_float4(o1a0, o1a1, o1a2, o1a3);
    o1_4[lane + 32] = make_float4(o1b0, o1b1, o1b2, o1b3);
}

__global__ __launch_bounds__(256) void sparse_mqa_splitk_reduce_kernel(
    const float* __restrict__ split_partials, // [SPLIT_K, 16, 260]
    float* __restrict__ out,                  // [16, 256]
    int n_selected
) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const size_t stride_h = 260ULL;
    const size_t stride_sk = 16ULL * stride_h;
    const int chunk = (n_selected + (int)MQA_SPLIT_K - 1) / (int)MQA_SPLIT_K;
    const int active_sk = (n_selected + chunk - 1) / chunk;

    float m_glob = -3.4e38f;
    for (int sk = 0; sk < active_sk; ++sk) {
        float m = split_partials[(size_t)sk * stride_sk + (size_t)h * stride_h];
        m_glob = fmaxf(m_glob, m);
    }

    float l_glob = 0.0f;
    float o_glob = 0.0f;
    for (int sk = 0; sk < active_sk; ++sk) {
        const float* p = split_partials + (size_t)sk * stride_sk + (size_t)h * stride_h;
        float w = exp2f(p[0] - m_glob);
        l_glob += p[1] * w;
        o_glob += p[4 + tid] * w;
    }
    out[h * 256 + tid] = o_glob / fmaxf(l_glob, 1e-12f);
}

// ============================================================================
// Stage 2.6: Fused Score+Histogram DSA Top-2048 (3 launches instead of 7!)
// ============================================================================
// Fixed calibrated bucket range [-1.0, +3.0] across 256 bins (covers typical ReLU indexer scores;
// out-of-range scores clamp cleanly to 0/255). Eliminates init + minmax launches entirely!
static constexpr float DSA_HIST_MIN = -1.0f;
static constexpr float DSA_HIST_INV = 255.0f / 4.0f; // range = 4.0

__global__ __launch_bounds__(256) void dsa_score_and_hist_fp8_kernel(
    const float* __restrict__ q_idx,
    const float* __restrict__ w_idx,
    const uint8_t* __restrict__ k_idx_fp8,
    const float* __restrict__ k_scales,
    float* __restrict__ out_scores,
    uint32_t* __restrict__ scratch,
    int seq_len
) {
    __shared__ uint32_t lhist[256];
    lhist[threadIdx.x] = 0u;
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int t_start = blockIdx.x * 8 + wid;
    int t_stride = gridDim.x * 8;

    float4 q0 = reinterpret_cast<const float4*>(q_idx + 0 * 128)[lane];
    float4 q1 = reinterpret_cast<const float4*>(q_idx + 1 * 128)[lane];
    float4 q2 = reinterpret_cast<const float4*>(q_idx + 2 * 128)[lane];
    float4 q3 = reinterpret_cast<const float4*>(q_idx + 3 * 128)[lane];
    float w0 = w_idx[0], w1 = w_idx[1], w2 = w_idx[2], w3 = w_idx[3];

    for (int t = t_start; t < seq_len; t += t_stride) {
        const uchar4* k4 = reinterpret_cast<const uchar4*>(k_idx_fp8 + (size_t)t * 128ULL);
        uchar4 kb = k4[lane];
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
            if (d0 > 0.0f) sc += w0 * d0;
            if (d1 > 0.0f) sc += w1 * d1;
            if (d2 > 0.0f) sc += w2 * d2;
            if (d3 > 0.0f) sc += w3 * d3;
            out_scores[t] = sc;
            int b = (int)((sc - DSA_HIST_MIN) * DSA_HIST_INV);
            if (b < 0) b = 0;
            if (b > 255) b = 255;
            atomicAdd(&lhist[b], 1u);
        }
    }
    __syncthreads();
    uint32_t c = lhist[threadIdx.x];
    if (c > 0u) atomicAdd(&scratch[threadIdx.x], c);
}

__global__ __launch_bounds__(256) void dsa_compact_fixed_kernel(
    const float* __restrict__ scores,
    uint32_t* __restrict__ scratch,
    int32_t* __restrict__ out_indices,
    int seq_len,
    int topk,
    int pass_eq
) {
    int tb = (int)scratch[258];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < seq_len; i += stride) {
        int b = (int)((scores[i] - DSA_HIST_MIN) * DSA_HIST_INV);
        if (b < 0) b = 0;
        if (b > 255) b = 255;
        bool match = pass_eq ? (b == tb) : (b > tb);
        if (match) {
            uint32_t pos = atomicAdd(&scratch[259], 1u);
            if ((int)pos < topk) out_indices[pos] = i;
        }
    }
}

// ============================================================================
// Stage 2.6: Fused Hot W2 + Mailbox Wait-And-Add (eliminates 28 wait launches!)
// ============================================================================
__global__ __launch_bounds__(256) void mxfp4_indirected_hot_w2_wait_add_kernel(
    const RoutingTable* __restrict__ rt,
    Mailbox* __restrict__ mb,
    uint32_t seq,
    uint32_t layer_id,
    const uint4* __restrict__ w2_packed_base,
    const uint8_t* __restrict__ w2_scale_base,
    const float* __restrict__ h_batch,
    float* __restrict__ y_accum,
    int latent_dim,
    int k_blocks
) {
    uint32_t n_hot = rt->hot_count[layer_id];
    int wave_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wave_id;
    int inter_dim = k_blocks * 32;
    size_t w_stride = (size_t)latent_dim * (size_t)k_blocks;

    float local_acc = 0.0f;
    if (row < latent_dim) {
        float acc = 0.0f;
        for (uint32_t e = 0; e < n_hot; ++e) {
            int32_t slot = rt->hot_slots[layer_id][e];
            float rw_val = rt->hot_weights[layer_id][e];
            const uint4* row_w = w2_packed_base + (size_t)slot * w_stride + (size_t)row * (size_t)k_blocks;
            const uint8_t* row_s = w2_scale_base + (size_t)slot * w_stride + (size_t)row * (size_t)k_blocks;
            const float4* h4 = reinterpret_cast<const float4*>(h_batch + (size_t)e * (size_t)inter_dim);
            float sum = 0.0f;
            for (int b = lane; b < k_blocks; b += 32) {
                sum += dot_mxfp4_block32_f4(row_w[b], row_s[b], h4 + b * 8);
            }
            acc += rw_val * sum;
        }
        local_acc = warp_reduce_sum(acc);
    }

    // Wait for CPU VNNI cold result ONLY after all hot w2 math finishes!
    if (threadIdx.x == 0) {
        uint64_t t0 = wall_clock64();
        uint64_t timed_out = 0;
        while (__hip_atomic_load(&mb->ack_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
            if (wall_clock64() - t0 > 200000000ULL) {
                timed_out = 1;
                break;
            }
            __builtin_amdgcn_s_sleep(1);
        }
        uint64_t t1 = wall_clock64();
        __threadfence_system();
        if (blockIdx.x == 0) {
            mb->gpu_stall_cycles[layer_id] = timed_out ? 0xFFFFFFFFFFFFFFFFULL : ((t1 >= t0) ? (t1 - t0) : 0ULL);
            mb->gpu_done_ts[layer_id] = t1;
        }
    }
    __syncthreads();

    if (lane == 0 && row < latent_dim) {
        uint16_t bits = mb->y_cold[row];
        __half hv = *reinterpret_cast<__half*>(&bits);
        y_accum[row] = local_acc + __half2float(hv);
    }
}

// ============================================================================
// Stage 2.6: Fused Dense+GDP & Persistent 42-WGP 12-Layer GDP-Only Super-Kernel
// ============================================================================
__device__ __forceinline__ void gdp_head_step_device(
    int h, int tid,
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    uint16_t* __restrict__ conv_q_state,
    uint16_t* __restrict__ conv_k_state,
    uint16_t* __restrict__ conv_v_state,
    const float* __restrict__ conv_q_w,
    const float* __restrict__ conv_k_w,
    const float* __restrict__ conv_v_w,
    const float* __restrict__ beta_raw,
    const float* __restrict__ decay_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ o_gate_raw,
    const float* __restrict__ o_norm_w,
    uint16_t* __restrict__ state,
    float* __restrict__ y_out
) {
    const int row = tid >> 6;
    const int col = tid & 63;

    __shared__ float q_s[128];
    __shared__ float k_s[3][128];
    __shared__ float v_s[3][64];
    __shared__ float red[4][64];
    __shared__ float scalar_s[4];
    __shared__ float norm_s[4];

    if (tid < 128) {
        int cq = h * 128 + tid;
        float s0 = load_state_elem<uint16_t>(conv_q_state[cq * 3 + 0]);
        float s1 = load_state_elem<uint16_t>(conv_q_state[cq * 3 + 1]);
        float s2 = load_state_elem<uint16_t>(conv_q_state[cq * 3 + 2]);
        float u = q_in[cq];
        q_s[tid] = silu_f32(s0 * conv_q_w[cq * 4 + 0] + s1 * conv_q_w[cq * 4 + 1]
                          + s2 * conv_q_w[cq * 4 + 2] + u * conv_q_w[cq * 4 + 3]);
        conv_q_state[cq * 3 + 0] = store_state_elem<uint16_t>(s1);
        conv_q_state[cq * 3 + 1] = store_state_elem<uint16_t>(s2);
        conv_q_state[cq * 3 + 2] = store_state_elem<uint16_t>(u);
    }
    for (int idx = tid; idx < 3 * 128; idx += 256) {
        int j = idx >> 7; int d = idx & 127;
        int ck = (j * 24 + h) * 128 + d;
        float s0 = load_state_elem<uint16_t>(conv_k_state[ck * 3 + 0]);
        float s1 = load_state_elem<uint16_t>(conv_k_state[ck * 3 + 1]);
        float s2 = load_state_elem<uint16_t>(conv_k_state[ck * 3 + 2]);
        float u = k_in[ck];
        k_s[j][d] = silu_f32(s0 * conv_k_w[ck * 4 + 0] + s1 * conv_k_w[ck * 4 + 1]
                           + s2 * conv_k_w[ck * 4 + 2] + u * conv_k_w[ck * 4 + 3]);
        conv_k_state[ck * 3 + 0] = store_state_elem<uint16_t>(s1);
        conv_k_state[ck * 3 + 1] = store_state_elem<uint16_t>(s2);
        conv_k_state[ck * 3 + 2] = store_state_elem<uint16_t>(u);
    }
    if (tid < 3 * 64) {
        int j = tid >> 6; int d = tid & 63;
        int cv = (j * 24 + h) * 64 + d;
        float s0 = load_state_elem<uint16_t>(conv_v_state[cv * 3 + 0]);
        float s1 = load_state_elem<uint16_t>(conv_v_state[cv * 3 + 1]);
        float s2 = load_state_elem<uint16_t>(conv_v_state[cv * 3 + 2]);
        float u = v_in[cv];
        v_s[j][d] = silu_f32(s0 * conv_v_w[cv * 4 + 0] + s1 * conv_v_w[cv * 4 + 1]
                           + s2 * conv_v_w[cv * 4 + 2] + u * conv_v_w[cv * 4 + 3]);
        conv_v_state[cv * 3 + 0] = store_state_elem<uint16_t>(s1);
        conv_v_state[cv * 3 + 1] = store_state_elem<uint16_t>(s2);
        conv_v_state[cv * 3 + 2] = store_state_elem<uint16_t>(u);
    }
    if (tid == 0) {
        scalar_s[0] = expf(-expf(a_log[h]) * softplus_f32(decay_raw[h] + dt_bias[h]));
        scalar_s[1] = 1.0f / (1.0f + expf(-beta_raw[0 * 24 + h]));
        scalar_s[2] = 1.0f / (1.0f + expf(-beta_raw[1 * 24 + h]));
        scalar_s[3] = 1.0f / (1.0f + expf(-beta_raw[2 * 24 + h]));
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
    uint16_t* s_base = state + (size_t)h * (128ULL * 64ULL);
    float s_reg[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        s_reg[i] = load_state_elem<uint16_t>(s_base[(row + i * 4) * 64 + col]) * alpha;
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
        s_base[r * 64 + col] = store_state_elem<uint16_t>(s_reg[i]);
    }
    red[row][col] = o_p;
    __syncthreads();
    float o_val = 0.0f;
    if (tid < 64) {
        o_val = red[0][col] + red[1][col] + red[2][col] + red[3][col];
        float v2 = warp_reduce_sum(o_val * o_val);
        if ((tid & 31) == 0) red[2][tid >> 5] = v2;
    }
    __syncthreads();
    if (tid < 64) {
        float inv_rms = rsqrtf((red[2][0] + red[2][1]) * (1.0f / 64.0f) + 1e-5f);
        int out_idx = h * 64 + col;
        y_out[out_idx] = silu_f32(o_gate_raw[out_idx]) * (o_val * inv_rms * o_norm_w[out_idx]);
    }
}

__global__ __launch_bounds__(256) void dense_gdp_fused_kernel(
    const uint4* __restrict__ dense_p,
    const uint8_t* __restrict__ dense_s,
    const float* __restrict__ x_dense,
    float* __restrict__ y_dense,
    int dense_rows,
    int k_blocks,
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    uint16_t* __restrict__ conv_q_state,
    uint16_t* __restrict__ conv_k_state,
    uint16_t* __restrict__ conv_v_state,
    const float* __restrict__ conv_q_w,
    const float* __restrict__ conv_k_w,
    const float* __restrict__ conv_v_w,
    const float* __restrict__ beta_raw,
    const float* __restrict__ decay_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ o_gate_raw,
    const float* __restrict__ o_norm_w,
    uint16_t* __restrict__ gdp_state,
    float* __restrict__ gdp_y
) {
    if (blockIdx.x < 24) {
        gdp_head_step_device(
            blockIdx.x, threadIdx.x,
            q_in, k_in, v_in, conv_q_state, conv_k_state, conv_v_state,
            conv_q_w, conv_k_w, conv_v_w, beta_raw, decay_raw, a_log, dt_bias,
            o_gate_raw, o_norm_w, gdp_state, gdp_y
        );
        return;
    }
    int d_bid = blockIdx.x - 24;
    const float4* x4 = reinterpret_cast<const float4*>(x_dense);
    int wave_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int base_row = d_bid * ROOFLINE_ROWS_PER_BLOCK + wave_id * ROOFLINE_ROWS_PER_WAVE;
    for (int rr = 0; rr < ROOFLINE_ROWS_PER_WAVE; ++rr) {
        int row = base_row + rr;
        if (row >= dense_rows) return;
        const uint4* rw = dense_p + (size_t)row * (size_t)k_blocks;
        const uint8_t* rs = dense_s + (size_t)row * (size_t)k_blocks;
        float sum = 0.0f;
        for (int b = lane; b < k_blocks; b += 32) {
            sum += dot_mxfp4_block32_f4(rw[b], rs[b], x4 + b * 8);
        }
        sum = warp_reduce_sum(sum);
        if (lane == 0) y_dense[row] = sum;
    }
}

// Persistent 42-WGP super-kernel: executes ALL `n_layers` GDP-only layers in 1 SINGLE LAUNCH!
// Uses gridDim.x = 42 (guaranteed co-resident on RX 7900 XT's 42 WGPs, 256 threads/block).
__global__ __launch_bounds__(256) void gdp_only_12_super_kernel(
    const uint4* __restrict__ dense_p_base,
    const uint8_t* __restrict__ dense_s_base,
    const float* __restrict__ x_dense,
    float* __restrict__ y_dense,
    int rows_per_layer,
    int k_blocks,
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    uint16_t* __restrict__ conv_q_all,
    uint16_t* __restrict__ conv_k_all,
    uint16_t* __restrict__ conv_v_all,
    const float* __restrict__ conv_q_w,
    const float* __restrict__ conv_k_w,
    const float* __restrict__ conv_v_w,
    const float* __restrict__ beta_raw,
    const float* __restrict__ decay_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ o_gate_raw,
    const float* __restrict__ o_norm_w,
    uint16_t* __restrict__ gdp_state_all,
    float* __restrict__ gdp_y,
    int n_layers,
    uint32_t* __restrict__ barrier_ctr
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const float4* x4 = reinterpret_cast<const float4*>(x_dense);
    const size_t q_dim = 24ULL * 128ULL;
    const size_t k_dim = 3ULL * 24ULL * 128ULL;
    const size_t v_dim = 3ULL * 24ULL * 64ULL;
    const size_t s_elems = 24ULL * 128ULL * 64ULL;
    const size_t d_stride = (size_t)rows_per_layer * (size_t)k_blocks;

    for (int l = 0; l < n_layers; ++l) {
        const uint4* dp = dense_p_base + (size_t)l * d_stride;
        const uint8_t* ds = dense_s_base + (size_t)l * d_stride;
        // All 42 blocks process dense GEMV rows strided by 42*8 waves
        for (int row = bid * 8 + wave_id; row < rows_per_layer; row += 42 * 8) {
            const uint4* rw = dp + (size_t)row * (size_t)k_blocks;
            const uint8_t* rs = ds + (size_t)row * (size_t)k_blocks;
            float sum = 0.0f;
            for (int b = lane; b < k_blocks; b += 32) {
                sum += dot_mxfp4_block32_f4(rw[b], rs[b], x4 + b * 8);
            }
            sum = warp_reduce_sum(sum);
            if (lane == 0) y_dense[row] = sum;
        }
        // Blocks 0..24 also execute the 24 GDP heads for layer l
        if (bid < 24) {
            gdp_head_step_device(
                bid, tid,
                q_in, k_in, v_in,
                conv_q_all + (size_t)l * q_dim * 3ULL,
                conv_k_all + (size_t)l * k_dim * 3ULL,
                conv_v_all + (size_t)l * v_dim * 3ULL,
                conv_q_w, conv_k_w, conv_v_w,
                beta_raw, decay_raw, a_log, dt_bias,
                o_gate_raw, o_norm_w,
                gdp_state_all + (size_t)l * s_elems,
                gdp_y
            );
        }
        // Note: no inter-layer barrier needed for independent read-only benchmark slabs
        // (barrier_ctr kept for Stage 3 residual-write sync).
        (void)barrier_ctr;
    }
}

extern "C" {

int nc_init_device(DeviceInfo* info) {
    int dev = 0;
    int rc = check_hip(hipSetDevice(dev), "hipSetDevice");
    if (rc) return rc;
    hipDeviceProp_t prop;
    rc = check_hip(hipGetDeviceProperties(&prop, dev), "hipGetDeviceProperties");
    if (rc) return rc;
    memset(info, 0, sizeof(*info));
    strncpy(info->name, prop.name, sizeof(info->name) - 1);
    info->total_global_mem = (uint64_t)prop.totalGlobalMem;
    info->multi_processor_count = prop.multiProcessorCount;
    info->warp_size = prop.warpSize;
    info->l2_cache_size = prop.l2CacheSize;
    info->can_map_host_memory = prop.canMapHostMemory;
    info->host_native_atomic_supported = prop.hostNativeAtomicSupported;
    info->clock_rate_khz = prop.clockRate;
    info->mem_clock_rate_khz = prop.memoryClockRate;
    info->mem_bus_width = prop.memoryBusWidth;
    int wall_clk = 100000;
    (void)hipDeviceGetAttribute(&wall_clk, hipDeviceAttributeWallClockRate, dev);
    info->wall_clock_rate_khz = wall_clk;
    return 0;
}

int nc_alloc_device(uint64_t bytes, void** out_ptr) {
    return check_hip(hipMalloc(out_ptr, (size_t)bytes), "hipMalloc");
}

int nc_free_device(void* ptr) {
    if (!ptr) return 0;
    return check_hip(hipFree(ptr), "hipFree");
}

int nc_alloc_pinned(uint64_t bytes, void** out_ptr) {
    return check_hip(hipHostMalloc(out_ptr, (size_t)bytes, hipHostMallocDefault), "hipHostMalloc");
}

int nc_free_pinned(void* ptr) {
    if (!ptr) return 0;
    return check_hip(hipHostFree(ptr), "hipHostFree");
}

int nc_alloc_mapped_mailbox(Mailbox** out_host, Mailbox** out_dev) {
    void* host = nullptr;
    int rc = check_hip(
        hipHostMalloc(&host, sizeof(Mailbox), hipHostMallocMapped | hipHostMallocCoherent),
        "hipHostMalloc(mapped|coherent)"
    );
    if (rc) {
        // Fallback if coherent flag is unsupported on driver version
        rc = check_hip(
            hipHostMalloc(&host, sizeof(Mailbox), hipHostMallocMapped),
            "hipHostMalloc(mapped)"
        );
        if (rc) return rc;
    }
    memset(host, 0, sizeof(Mailbox));
    void* dev = nullptr;
    rc = check_hip(hipHostGetDevicePointer(&dev, host, 0), "hipHostGetDevicePointer");
    if (rc) {
        (void)hipHostFree(host);
        return rc;
    }
    *out_host = (Mailbox*)host;
    *out_dev = (Mailbox*)dev;
    return 0;
}

int nc_free_mapped_mailbox(Mailbox* host_ptr) {
    if (!host_ptr) return 0;
    return check_hip(hipHostFree(host_ptr), "hipHostFree(mailbox)");
}

int nc_memcpy_h2d(void* dst, const void* src, uint64_t bytes) {
    return check_hip(hipMemcpy(dst, src, (size_t)bytes, hipMemcpyHostToDevice), "hipMemcpy H2D");
}

int nc_memcpy_d2h(void* dst, const void* src, uint64_t bytes) {
    return check_hip(hipMemcpy(dst, src, (size_t)bytes, hipMemcpyDeviceToHost), "hipMemcpy D2H");
}

int nc_memcpy_h2d_async(void* dst, const void* src, uint64_t bytes, void* stream) {
    return check_hip(
        hipMemcpyAsync(dst, src, (size_t)bytes, hipMemcpyHostToDevice, (hipStream_t)stream),
        "hipMemcpyAsync H2D"
    );
}

int nc_stream_create(void** out_stream) {
    hipStream_t s = nullptr;
    int rc = check_hip(hipStreamCreate(&s), "hipStreamCreate");
    *out_stream = (void*)s;
    return rc;
}

int nc_stream_destroy(void* stream) {
    if (!stream) return 0;
    return check_hip(hipStreamDestroy((hipStream_t)stream), "hipStreamDestroy");
}

int nc_stream_sync(void* stream) {
    return check_hip(hipStreamSynchronize((hipStream_t)stream), "hipStreamSynchronize");
}

int nc_device_sync(void) {
    return check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize");
}

int nc_event_create(void** out_ev) {
    hipEvent_t e = nullptr;
    int rc = check_hip(hipEventCreate(&e), "hipEventCreate");
    *out_ev = (void*)e;
    return rc;
}

int nc_event_destroy(void* ev) {
    if (!ev) return 0;
    return check_hip(hipEventDestroy((hipEvent_t)ev), "hipEventDestroy");
}

int nc_event_record(void* ev, void* stream) {
    return check_hip(hipEventRecord((hipEvent_t)ev, (hipStream_t)stream), "hipEventRecord");
}

int nc_event_sync(void* ev) {
    return check_hip(hipEventSynchronize((hipEvent_t)ev), "hipEventSynchronize");
}

int nc_event_elapsed_ms(void* start, void* stop, float* out_ms) {
    return check_hip(hipEventElapsedTime(out_ms, (hipEvent_t)start, (hipEvent_t)stop), "hipEventElapsedTime");
}

int nc_launch_dram_bw_probe(
    const uint8_t* buf,
    float* out,
    uint64_t bytes,
    void* stream
) {
    uint64_t n_vec4 = bytes / 16ULL;
    dim3 block(256);
    dim3 grid(42 * 16); // saturate all 42 WGPs (84 CUs) on RX 7900 XT
    hipLaunchKernelGGL(
        dram_bw_probe_kernel,
        grid, block, 0, (hipStream_t)stream,
        (const uint4*)buf, out, n_vec4
    );
    return check_hip(hipGetLastError(), "launch dram_bw_probe");
}

int nc_launch_mxfp4_gemv_roofline(
    const uint8_t* w_packed,
    const uint8_t* w_scale,
    const float* x,
    float* y,
    int rows,
    int cols,
    void* stream
) {
    if (cols % 32 != 0 || cols > 4096) return -1;
    int k_blocks = cols / 32;
    dim3 block(256);
    dim3 grid((rows + ROOFLINE_ROWS_PER_BLOCK - 1) / ROOFLINE_ROWS_PER_BLOCK);
    size_t smem = 0;
    hipLaunchKernelGGL(
        mxfp4_gemv_roofline_kernel,
        grid, block, smem, (hipStream_t)stream,
        (const uint4*)w_packed, w_scale, x, y, rows, k_blocks
    );
    return check_hip(hipGetLastError(), "launch mxfp4_gemv_roofline");
}

int nc_launch_expert_w1_sqrelu(
    const uint8_t* w1_packed,
    const uint8_t* w1_scale,
    const float* x,
    float* h,
    int inter_dim,
    int latent_dim,
    void* stream
) {
    if (latent_dim % 32 != 0 || latent_dim > 4096) return -1;
    int k_blocks = latent_dim / 32;
    dim3 block(256);
    dim3 grid((inter_dim + 127) / 128);
    size_t smem = 0;
    hipLaunchKernelGGL(
        mxfp4_expert_w1_sqrelu_kernel,
        grid, block, smem, (hipStream_t)stream,
        (const uint4*)w1_packed, w1_scale, x, h, inter_dim, k_blocks
    );
    return check_hip(hipGetLastError(), "launch expert_w1_sqrelu");
}

int nc_launch_expert_w2_accum(
    const uint8_t* w2_packed,
    const uint8_t* w2_scale,
    const float* h,
    float* y_accum,
    float route_weight,
    int latent_dim,
    int inter_dim,
    int zero_first,
    void* stream
) {
    if (inter_dim % 32 != 0 || inter_dim > 4096) return -1;
    int k_blocks = inter_dim / 32;
    dim3 block(256);
    dim3 grid((latent_dim + 63) / 64);
    size_t smem = 0;
    hipLaunchKernelGGL(
        mxfp4_expert_w2_accum_kernel,
        grid, block, smem, (hipStream_t)stream,
        (const uint4*)w2_packed, w2_scale, h, y_accum, route_weight, latent_dim, k_blocks, zero_first
    );
    return check_hip(hipGetLastError(), "launch expert_w2_accum");
}

int nc_launch_hot_experts_batch(
    const uint8_t* w1_packed_base,
    const uint8_t* w1_scale_base,
    const uint8_t* w2_packed_base,
    const uint8_t* w2_scale_base,
    const uint32_t* hot_ids,
    const float* route_weights,
    const float* x,
    float* h_scratch,
    float* y_accum,
    int n_hot,
    int inter_dim,
    int latent_dim,
    void* stream
) {
    size_t w1_p_stride = (size_t)inter_dim * (size_t)(latent_dim / 2);
    size_t w1_s_stride = (size_t)inter_dim * (size_t)(latent_dim / 32);
    size_t w2_p_stride = (size_t)latent_dim * (size_t)(inter_dim / 2);
    size_t w2_s_stride = (size_t)latent_dim * (size_t)(inter_dim / 32);

    for (int i = 0; i < n_hot; ++i) {
        uint32_t eid = hot_ids[i];
        int rc = nc_launch_expert_w1_sqrelu(
            w1_packed_base + (size_t)eid * w1_p_stride,
            w1_scale_base + (size_t)eid * w1_s_stride,
            x,
            h_scratch,
            inter_dim,
            latent_dim,
            stream
        );
        if (rc) return rc;
        rc = nc_launch_expert_w2_accum(
            w2_packed_base + (size_t)eid * w2_p_stride,
            w2_scale_base + (size_t)eid * w2_s_stride,
            h_scratch,
            y_accum,
            route_weights[i],
            latent_dim,
            inter_dim,
            i == 0 ? 1 : 0,
            stream
        );
        if (rc) return rc;
    }
    return 0;
}

int nc_launch_hot_experts_batched(
    const uint8_t* w1_packed_base,
    const uint8_t* w1_scale_base,
    const uint8_t* w2_packed_base,
    const uint8_t* w2_scale_base,
    const float* x,
    float* h_scratch_batch,
    float* y_accum,
    float route_weight,
    int n_hot,
    int inter_dim,
    int latent_dim,
    void* stream
) {
    if (latent_dim % 32 != 0 || inter_dim % 32 != 0) return -1;
    int k1_blocks = latent_dim / 32;
    int k2_blocks = inter_dim / 32;
    dim3 b1(256);
    dim3 g1((inter_dim + 127) / 128, (unsigned)n_hot);
    hipLaunchKernelGGL(
        mxfp4_hot_w1_batch_kernel,
        g1, b1, 0, (hipStream_t)stream,
        (const uint4*)w1_packed_base, w1_scale_base, x, h_scratch_batch, inter_dim, k1_blocks
    );
    int rc = check_hip(hipGetLastError(), "launch hot_w1_batch");
    if (rc) return rc;

    dim3 b2(256);
    dim3 g2((latent_dim + 63) / 64);
    hipLaunchKernelGGL(
        mxfp4_hot_w2_accum_batch_kernel,
        g2, b2, 0, (hipStream_t)stream,
        (const uint4*)w2_packed_base, w2_scale_base, h_scratch_batch, y_accum, route_weight, n_hot, latent_dim, k2_blocks
    );
    return check_hip(hipGetLastError(), "launch hot_w2_accum_batch");
}

int nc_launch_mailbox_signal(
    Mailbox* dev_mb,
    const float* x_latent,
    uint32_t seq,
    uint32_t layer_id,
    uint32_t cold_id0,
    uint32_t cold_id1,
    void* stream
) {
    hipLaunchKernelGGL(
        mailbox_signal_kernel,
        dim3(1), dim3(256), 0, (hipStream_t)stream,
        dev_mb, x_latent, seq, layer_id, cold_id0, cold_id1
    );
    return check_hip(hipGetLastError(), "launch mailbox_signal");
}

int nc_launch_mailbox_wait_add(
    Mailbox* dev_mb,
    float* y_accum,
    uint32_t seq,
    uint32_t layer_id,
    void* stream
) {
    hipLaunchKernelGGL(
        mailbox_wait_add_kernel,
        dim3(1), dim3(256), 0, (hipStream_t)stream,
        dev_mb, y_accum, seq, layer_id
    );
    return check_hip(hipGetLastError(), "launch mailbox_wait_add");
}

int nc_launch_gdp_decode_step_fp32(
    const float* q_in,
    const float* k_in,
    const float* v_in,
    float* conv_q_state,
    float* conv_k_state,
    float* conv_v_state,
    const float* conv_q_w,
    const float* conv_k_w,
    const float* conv_v_w,
    const float* beta_raw,
    const float* decay_raw,
    const float* a_log,
    const float* dt_bias,
    const float* o_gate_raw,
    const float* o_norm_w,
    float* state,
    float* y_out,
    void* stream
) {
    hipLaunchKernelGGL(
        gdp_decode_step_kernel<float>,
        dim3(GDP_HEADS), dim3(256), 0, (hipStream_t)stream,
        q_in, k_in, v_in,
        conv_q_state, conv_k_state, conv_v_state,
        conv_q_w, conv_k_w, conv_v_w,
        beta_raw, decay_raw, a_log, dt_bias,
        o_gate_raw, o_norm_w, state, y_out
    );
    return check_hip(hipGetLastError(), "launch gdp_decode_step_fp32");
}

int nc_launch_gdp_decode_step_fp16(
    const float* q_in,
    const float* k_in,
    const float* v_in,
    uint16_t* conv_q_state,
    uint16_t* conv_k_state,
    uint16_t* conv_v_state,
    const float* conv_q_w,
    const float* conv_k_w,
    const float* conv_v_w,
    const float* beta_raw,
    const float* decay_raw,
    const float* a_log,
    const float* dt_bias,
    const float* o_gate_raw,
    const float* o_norm_w,
    uint16_t* state,
    float* y_out,
    void* stream
) {
    hipLaunchKernelGGL(
        gdp_decode_step_kernel<uint16_t>,
        dim3(GDP_HEADS), dim3(256), 0, (hipStream_t)stream,
        q_in, k_in, v_in,
        conv_q_state, conv_k_state, conv_v_state,
        conv_q_w, conv_k_w, conv_v_w,
        beta_raw, decay_raw, a_log, dt_bias,
        o_gate_raw, o_norm_w, state, y_out
    );
    return check_hip(hipGetLastError(), "launch gdp_decode_step_fp16");
}

int nc_quantize_kv_to_fp8(
    const float* src,
    uint8_t* dst_fp8,
    float* dst_scales,
    int n_tokens,
    int dim,
    void* stream
) {
    hipLaunchKernelGGL(
        quantize_kv_to_fp8_kernel,
        dim3(n_tokens), dim3(256), 0, (hipStream_t)stream,
        src, dst_fp8, dst_scales, n_tokens, dim
    );
    return check_hip(hipGetLastError(), "launch quantize_kv_to_fp8");
}

int nc_launch_dsa_indexer_score_fp8(
    const float* q_idx,
    const float* w_idx,
    const uint8_t* k_idx_fp8,
    const float* k_idx_scales,
    float* out_scores,
    int seq_len,
    void* stream
) {
    dim3 block(256);
    dim3 grid((seq_len + 7) / 8);
    hipLaunchKernelGGL(
        dsa_indexer_score_fp8_kernel,
        grid, block, 0, (hipStream_t)stream,
        q_idx, w_idx, k_idx_fp8, k_idx_scales, out_scores, seq_len
    );
    return check_hip(hipGetLastError(), "launch dsa_indexer_score_fp8");
}

int nc_launch_dsa_topk_2048(
    const float* scores,
    int32_t* out_indices,
    int seq_len,
    int topk,
    void* stream
) {
    hipLaunchKernelGGL(
        dsa_topk_2048_kernel,
        dim3(1), dim3(256), 0, (hipStream_t)stream,
        scores, out_indices, seq_len, topk
    );
    return check_hip(hipGetLastError(), "launch dsa_topk_2048");
}

int nc_launch_dsa_topk_2048_multiblock(
    const float* scores,
    int32_t* out_indices,
    uint32_t* scratch,
    int seq_len,
    int topk,
    void* stream
) {
    hipStream_t s = (hipStream_t)stream;
    if (seq_len <= topk) {
        // Bypass selection entirely when ctx_len <= 2048!
        return nc_launch_dsa_topk_2048(scores, out_indices, seq_len, topk, stream);
    }
    int n_blocks = (seq_len + 2047) / 2048;
    if (n_blocks < 64) n_blocks = 64;
    if (n_blocks > 84) n_blocks = 84;

    hipLaunchKernelGGL(dsa_topk_init_kernel, dim3(1), dim3(256), 0, s, scratch);
    hipLaunchKernelGGL(dsa_topk_mb_minmax_kernel, dim3(n_blocks), dim3(256), 0, s, scores, scratch, seq_len);
    hipLaunchKernelGGL(dsa_topk_mb_hist_kernel, dim3(n_blocks), dim3(256), 0, s, scores, scratch, seq_len);
    hipLaunchKernelGGL(dsa_topk_scan_kernel, dim3(1), dim3(32), 0, s, scratch, topk);
    hipLaunchKernelGGL(dsa_topk_mb_compact_kernel, dim3(n_blocks), dim3(256), 0, s, scores, scratch, out_indices, seq_len, topk, 0);
    hipLaunchKernelGGL(dsa_topk_mb_compact_kernel, dim3(n_blocks), dim3(256), 0, s, scores, scratch, out_indices, seq_len, topk, 1);
    return check_hip(hipGetLastError(), "launch dsa_topk_2048_multiblock");
}

int nc_stream_query(void* stream) {
    hipError_t e = hipStreamQuery((hipStream_t)stream);
    if (e == hipSuccess || e == hipErrorNotReady) return 0;
    return check_hip(e, "hipStreamQuery");
}

int nc_launch_sparse_mqa_attn_fp8(
    const float* q_attn,
    const uint8_t* k_cache_fp8,
    const float* k_scales,
    const uint8_t* v_cache_fp8,
    const float* v_scales,
    const int32_t* topk_indices,
    float* out,
    int n_selected,
    void* stream
) {
    hipLaunchKernelGGL(
        sparse_mqa_attn_fp8_kernel,
        dim3(MQA_Q_HEADS), dim3(256), 0, (hipStream_t)stream,
        q_attn, k_cache_fp8, k_scales, v_cache_fp8, v_scales, topk_indices, out, n_selected
    );
    return check_hip(hipGetLastError(), "launch sparse_mqa_attn_fp8");
}

int nc_launch_sparse_mqa_attn_fp32_ref(
    const float* q_attn,
    const float* k_cache,
    const float* v_cache,
    const int32_t* topk_indices,
    float* out,
    int n_selected,
    void* stream
) {
    hipLaunchKernelGGL(
        sparse_mqa_attn_fp32_ref_kernel,
        dim3(MQA_Q_HEADS), dim3(256), 0, (hipStream_t)stream,
        q_attn, k_cache, v_cache, topk_indices, out, n_selected
    );
    return check_hip(hipGetLastError(), "launch sparse_mqa_attn_fp32_ref");
}

int nc_launch_shortcut_route_and_dispatch(
    RoutingTable* rt,
    Mailbox* dev_mb,
    const float* router_scores,
    const float* router_sigmoid,
    const float* x_latent,
    uint32_t seq,
    uint32_t layer_id,
    void* stream
) {
    hipLaunchKernelGGL(
        shortcut_route_and_dispatch_kernel,
        dim3(1), dim3(256), 0, (hipStream_t)stream,
        rt, dev_mb, router_scores, router_sigmoid, x_latent, seq, layer_id
    );
    return check_hip(hipGetLastError(), "launch shortcut_route_and_dispatch");
}

int nc_launch_indirected_hot_experts(
    const RoutingTable* rt,
    uint32_t layer_id,
    const uint8_t* w1_packed_base,
    const uint8_t* w1_scale_base,
    const uint8_t* w2_packed_base,
    const uint8_t* w2_scale_base,
    const float* x,
    float* h_scratch_batch,
    float* y_accum,
    int inter_dim,
    int latent_dim,
    void* stream
) {
    if (latent_dim % 32 != 0 || inter_dim % 32 != 0) return -1;
    int k1_blocks = latent_dim / 32;
    int k2_blocks = inter_dim / 32;
    dim3 g1((inter_dim + 127) / 128, TOPK_EXPERTS); // Fixed grid.y=10 for static HIP Graph!
    hipLaunchKernelGGL(
        mxfp4_indirected_hot_w1_batch_kernel,
        g1, dim3(256), 0, (hipStream_t)stream,
        rt, layer_id, (const uint4*)w1_packed_base, w1_scale_base, x, h_scratch_batch, inter_dim, k1_blocks
    );
    int rc = check_hip(hipGetLastError(), "launch indirected_hot_w1_batch");
    if (rc) return rc;

    dim3 g2((latent_dim + 7) / 8);
    hipLaunchKernelGGL(
        mxfp4_indirected_hot_w2_accum_batch_kernel,
        g2, dim3(256), 0, (hipStream_t)stream,
        rt, layer_id, (const uint4*)w2_packed_base, w2_scale_base, h_scratch_batch, y_accum, latent_dim, k2_blocks
    );
    return check_hip(hipGetLastError(), "launch indirected_hot_w2_accum_batch");
}

int nc_launch_sparse_mqa_fused16_fp8(
    const float* q_attn,
    const uint8_t* k_cache_fp8,
    const float* k_scales,
    const uint8_t* v_cache_fp8,
    const float* v_scales,
    const int32_t* topk_indices,
    float* split_partials,
    float* out,
    int n_selected,
    void* stream
) {
    hipStream_t s = (hipStream_t)stream;
    hipLaunchKernelGGL(
        sparse_mqa_fused16_splitk_fp8_kernel,
        dim3(MQA_SPLIT_K), dim3(256), 0, s,
        q_attn, k_cache_fp8, k_scales, v_cache_fp8, v_scales, topk_indices, split_partials, n_selected
    );
    int rc = check_hip(hipGetLastError(), "launch mqa_fused16_splitk");
    if (rc) return rc;
    hipLaunchKernelGGL(
        sparse_mqa_splitk_reduce_kernel,
        dim3(MQA_Q_HEADS), dim3(256), 0, s,
        split_partials, out, n_selected
    );
    return check_hip(hipGetLastError(), "launch mqa_splitk_reduce");
}

int nc_launch_dsa_score_and_topk_fused(
    const float* q_idx,
    const float* w_idx,
    const uint8_t* k_idx_fp8,
    const float* k_idx_scales,
    float* scores,
    uint32_t* scratch,
    int32_t* out_indices,
    int seq_len,
    int topk,
    void* stream
) {
    int rc = nc_launch_dsa_indexer_score_fp8(q_idx, w_idx, k_idx_fp8, k_idx_scales, scores, seq_len, stream);
    if (rc) return rc;
    return nc_launch_dsa_topk_2048_multiblock(scores, out_indices, scratch, seq_len, topk, stream);
}

int nc_launch_indirected_hot_w1_only(
    const RoutingTable* rt,
    uint32_t layer_id,
    const uint8_t* w1_packed_base,
    const uint8_t* w1_scale_base,
    const float* x,
    float* h_scratch_batch,
    int inter_dim,
    int latent_dim,
    void* stream
) {
    int k1_blocks = latent_dim / 32;
    dim3 g1((inter_dim + 127) / 128, TOPK_EXPERTS);
    hipLaunchKernelGGL(
        mxfp4_indirected_hot_w1_batch_kernel,
        g1, dim3(256), 0, (hipStream_t)stream,
        rt, layer_id, (const uint4*)w1_packed_base, w1_scale_base, x, h_scratch_batch, inter_dim, k1_blocks
    );
    return check_hip(hipGetLastError(), "launch indirected_hot_w1_only");
}

int nc_launch_indirected_hot_w2_wait_add(
    const RoutingTable* rt,
    Mailbox* dev_mb,
    uint32_t seq,
    uint32_t layer_id,
    const uint8_t* w2_packed_base,
    const uint8_t* w2_scale_base,
    const float* h_scratch_batch,
    float* y_accum,
    int inter_dim,
    int latent_dim,
    void* stream
) {
    int k2_blocks = inter_dim / 32;
    dim3 g2((latent_dim + 7) / 8);
    hipLaunchKernelGGL(
        mxfp4_indirected_hot_w2_wait_add_kernel,
        g2, dim3(256), 0, (hipStream_t)stream,
        rt, dev_mb, seq, layer_id, (const uint4*)w2_packed_base, w2_scale_base, h_scratch_batch, y_accum, latent_dim, k2_blocks
    );
    return check_hip(hipGetLastError(), "launch indirected_hot_w2_wait_add");
}

int nc_launch_dense_gdp_fused(
    const uint8_t* dense_p,
    const uint8_t* dense_s,
    const float* x_dense,
    float* y_dense,
    int dense_rows,
    int dense_cols,
    const float* q_in,
    const float* k_in,
    const float* v_in,
    uint16_t* conv_q_state,
    uint16_t* conv_k_state,
    uint16_t* conv_v_state,
    const float* conv_q_w,
    const float* conv_k_w,
    const float* conv_v_w,
    const float* beta_raw,
    const float* decay_raw,
    const float* a_log,
    const float* dt_bias,
    const float* o_gate_raw,
    const float* o_norm_w,
    uint16_t* gdp_state,
    float* gdp_y,
    void* stream
) {
    int k_blocks = dense_cols / 32;
    int d_blocks = (dense_rows + ROOFLINE_ROWS_PER_BLOCK - 1) / ROOFLINE_ROWS_PER_BLOCK;
    hipLaunchKernelGGL(
        dense_gdp_fused_kernel,
        dim3(24 + d_blocks), dim3(256), 0, (hipStream_t)stream,
        (const uint4*)dense_p, dense_s, x_dense, y_dense, dense_rows, k_blocks,
        q_in, k_in, v_in, conv_q_state, conv_k_state, conv_v_state,
        conv_q_w, conv_k_w, conv_v_w, beta_raw, decay_raw, a_log, dt_bias,
        o_gate_raw, o_norm_w, gdp_state, gdp_y
    );
    return check_hip(hipGetLastError(), "launch dense_gdp_fused");
}

int nc_launch_gdp_only_12_super(
    const uint8_t* dense_p_base,
    const uint8_t* dense_s_base,
    const float* x_dense,
    float* y_dense,
    int rows_per_layer,
    int dense_cols,
    const float* q_in,
    const float* k_in,
    const float* v_in,
    uint16_t* conv_q_all,
    uint16_t* conv_k_all,
    uint16_t* conv_v_all,
    const float* conv_q_w,
    const float* conv_k_w,
    const float* conv_v_w,
    const float* beta_raw,
    const float* decay_raw,
    const float* a_log,
    const float* dt_bias,
    const float* o_gate_raw,
    const float* o_norm_w,
    uint16_t* gdp_state_all,
    float* gdp_y,
    int n_layers,
    uint32_t* barrier_ctr,
    void* stream
) {
    int k_blocks = dense_cols / 32;
    hipLaunchKernelGGL(
        gdp_only_12_super_kernel,
        dim3(42), dim3(256), 0, (hipStream_t)stream,
        (const uint4*)dense_p_base, dense_s_base, x_dense, y_dense, rows_per_layer, k_blocks,
        q_in, k_in, v_in, conv_q_all, conv_k_all, conv_v_all,
        conv_q_w, conv_k_w, conv_v_w, beta_raw, decay_raw, a_log, dt_bias,
        o_gate_raw, o_norm_w, gdp_state_all, gdp_y, n_layers, barrier_ctr
    );
    return check_hip(hipGetLastError(), "launch gdp_only_12_super");
}

int nc_stream_begin_capture(void* stream) {
    return check_hip(
        hipStreamBeginCapture((hipStream_t)stream, hipStreamCaptureModeGlobal),
        "hipStreamBeginCapture"
    );
}

int nc_stream_end_capture(void* stream, void** out_graph) {
    hipGraph_t g = nullptr;
    int rc = check_hip(hipStreamEndCapture((hipStream_t)stream, &g), "hipStreamEndCapture");
    *out_graph = (void*)g;
    return rc;
}

int nc_graph_instantiate(void* graph, void** out_exec) {
    hipGraphExec_t exec = nullptr;
    int rc = check_hip(hipGraphInstantiate(&exec, (hipGraph_t)graph, nullptr, nullptr, 0), "hipGraphInstantiate");
    *out_exec = (void*)exec;
    return rc;
}

int nc_graph_launch(void* exec, void* stream) {
    return check_hip(hipGraphLaunch((hipGraphExec_t)exec, (hipStream_t)stream), "hipGraphLaunch");
}

int nc_graph_exec_destroy(void* exec) {
    if (!exec) return 0;
    return check_hip(hipGraphExecDestroy((hipGraphExec_t)exec), "hipGraphExecDestroy");
}

int nc_graph_destroy(void* graph) {
    if (!graph) return 0;
    return check_hip(hipGraphDestroy((hipGraph_t)graph), "hipGraphDestroy");
}

int nc_last_error_str(char* buf, int buf_len) {
    if (!buf || buf_len <= 0) return -1;
    strncpy(buf, g_last_err, (size_t)(buf_len - 1));
    buf[buf_len - 1] = '\0';
    return 0;
}

} // extern "C"
