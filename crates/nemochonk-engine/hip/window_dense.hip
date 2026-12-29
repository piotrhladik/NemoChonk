// True N=2048 window-level dense MXFP4 / Q8_0 WMMA 16x16x16 kernels + causal GDP.
// Reuses Window (112 MiB), Work (128 MiB), and hidden (128 MiB) with zero extra VRAM.
namespace nc_wdense {
using nc_stream::Row;
using nc_stream::Window;

constexpr int DIM = 3072;
constexpr int R = 10;
constexpr int LDIM = 768;

__global__ __launch_bounds__(256) void embed_win_kernel(
    const uint4* __restrict__ w_packed, const uint8_t* __restrict__ w_scale,
    const uint32_t* __restrict__ token_ids, Window* w, int n_tokens) {
    int t = blockIdx.y;
    int col = blockIdx.x * 256 + threadIdx.x;
    if (t >= n_tokens || col >= DIM) return;
    uint32_t tok = token_ids[t];
    int b = col >> 5;
    int j = col & 31;
    int k_blocks = DIM >> 5;
    uint4 pk = w_packed[(size_t)tok * (size_t)k_blocks + b];
    float sc = e8m0_to_f32_dev(w_scale[(size_t)tok * (size_t)k_blocks + b]);
    uint32_t word = (j < 8) ? pk.x : ((j < 16) ? pk.y : ((j < 24) ? pk.z : pk.w));
    float val = fp4_e2m1_to_f32((word >> (4 * (j & 7))) & 15u) * sc;
    Row& r = w->row[t];
    r.residual[0][col] = val;
    r.residual[1][col] = val;
    r.residual[2][col] = val;
}

__global__ __launch_bounds__(256) void wide_read_rmsnorm_fp16_kernel(
    const Window* __restrict__ w, const float* __restrict__ read_logit,
    const float* __restrict__ norm_w, float eps, __half* __restrict__ out_x, int n_tokens) {
    int t = blockIdx.x;
    if (t >= n_tokens) return;
    int tid = threadIdx.x;
    float w0 = 1.0f / (1.0f + expf(-read_logit[0]));
    float w1 = 1.0f / (1.0f + expf(-read_logit[1]));
    float w2 = 1.0f / (1.0f + expf(-read_logit[2]));
    const Row& r = w->row[t];
    __shared__ float s_sum[8];
    float ss = 0.0f;
    for (int i = tid; i < DIM; i += 256) {
        float v = r.residual[0][i] * w0 + r.residual[1][i] * w1 + r.residual[2][i] * w2;
        ss = fmaf(v, v, ss);
    }
    int lane = tid & 31, wid = tid >> 5;
    ss = warp_reduce_sum(ss);
    if (!lane) s_sum[wid] = ss;
    __syncthreads();
    float tot = 0.0f;
    if (wid == 0) {
        tot = (lane < 8) ? s_sum[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (!lane) s_sum[0] = rsqrtf(tot / (float)DIM + eps);
    }
    __syncthreads();
    float inv = s_sum[0];
    __half* dst = out_x + (size_t)t * (size_t)DIM;
    for (int i = tid; i < DIM; i += 256) {
        float v = r.residual[0][i] * w0 + r.residual[1][i] * w1 + r.residual[2][i] * w2;
        dst[i] = __float2half(v * inv * norm_w[i]);
    }
}

__global__ __launch_bounds__(256) void wide_write_fp16_kernel(
    Window* __restrict__ w, const __half* __restrict__ u_fp16,
    const float* __restrict__ write_logit, const float* __restrict__ ret_logit,
    float max_forget, int n_tokens, int add_shared) {
    int t = blockIdx.y;
    int col = blockIdx.x * 256 + threadIdx.x;
    if (t >= n_tokens || col >= DIM) return;
    float g0 = 2.0f / (1.0f + expf(-write_logit[0]));
    float g1 = 2.0f / (1.0f + expf(-write_logit[1]));
    float g2 = 2.0f / (1.0f + expf(-write_logit[2]));
    float r0 = 1.0f - max_forget / (1.0f + expf(ret_logit[0]));
    float r1 = 1.0f - max_forget / (1.0f + expf(ret_logit[1]));
    float r2 = 1.0f - max_forget / (1.0f + expf(ret_logit[2]));
    Row& r = w->row[t];
    float u = __half2float(u_fp16[(size_t)t * (size_t)DIM + col]);
    if (add_shared) u += r.residual[3][col];
    r.residual[0][col] = r.residual[0][col] * r0 + u * g0;
    r.residual[1][col] = r.residual[1][col] * r1 + u * g1;
    r.residual[2][col] = r.residual[2][col] * r2 + u * g2;
}

__global__ __launch_bounds__(256) void rmsnorm_hot_to_fp16_kernel(
    const Window* __restrict__ w, const float* __restrict__ norm_w,
    float eps, __half* __restrict__ out_x, int n_tokens) {
    int t = blockIdx.x;
    if (t >= n_tokens) return;
    int tid = threadIdx.x;
    const Row& r = w->row[t];
    __shared__ float s_sum[8];
    float ss = 0.0f;
    for (int i = tid; i < LDIM; i += 256) {
        float v = r.hot[i];
        ss = fmaf(v, v, ss);
    }
    int lane = tid & 31, wid = tid >> 5;
    ss = warp_reduce_sum(ss);
    if (!lane) s_sum[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? s_sum[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (!lane) s_sum[0] = rsqrtf(tot / (float)LDIM + eps);
    }
    __syncthreads();
    float inv = s_sum[0];
    __half* dst = out_x + (size_t)t * (size_t)LDIM;
    for (int i = tid; i < LDIM; i += 256) {
        dst[i] = __float2half(r.hot[i] * inv * norm_w[i]);
    }
}

__global__ __launch_bounds__(256) void transfer_r012_kernel(
    Window* __restrict__ w, float* __restrict__ r0, float* __restrict__ r1,
    float* __restrict__ r2, int offset, int save) {
    int t = blockIdx.y;
    int col = blockIdx.x * 256 + threadIdx.x;
    Row& r = w->row[offset + t];
    if (save) {
        r.residual[0][col] = r0[t * DIM + col];
        r.residual[1][col] = r1[t * DIM + col];
        r.residual[2][col] = r2[t * DIM + col];
    } else {
        r0[t * DIM + col] = r.residual[0][col];
        r1[t * DIM + col] = r.residual[1][col];
        r2[t * DIM + col] = r.residual[2][col];
    }
}

// Unpack MXFP4 [rows, k_blocks*32] into 16x16 K-major FP16 tiles.
__global__ __launch_bounds__(384) void expand_dense_mx_kernel(
    const uint8_t* __restrict__ wp, const uint8_t* __restrict__ ws,
    __half* __restrict__ out, int rows, int k_blocks) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int cols = k_blocks * 32;
    size_t row_bytes = (size_t)k_blocks * 16ULL;
    const uint8_t* rp = wp + (size_t)r * row_bytes;
    const uint8_t* rs = ws + (size_t)r * (size_t)k_blocks;
    __half* base = out + (size_t)(r / 16) * 16ULL * (size_t)cols + (size_t)(r % 16) * 16ULL;
    int tid = threadIdx.x;
    int d = tid & 15;
    for (int g = tid >> 4; g < k_blocks; g += 24) {
        uint8_t byte = rp[(size_t)g * 16ULL + (size_t)d];
        float sc = e8m0_to_f32_dev(rs[g]);
        float v0 = fp4_e2m1_to_f32(byte & 15u) * sc;
        float v1 = fp4_e2m1_to_f32(byte >> 4) * sc;
        int k0 = g * 32 + 2 * d;
        int k1 = k0 + 1;
        base[(size_t)(k0 / 16) * 256ULL + (k0 % 16)] = __float2half(v0);
        base[(size_t)(k1 / 16) * 256ULL + (k1 % 16)] = __float2half(v1);
    }
}

// Unpack Q8_0 [rows, k_blocks*32] into 16x16 K-major FP16 tiles.
__global__ __launch_bounds__(384) void expand_dense_q8_kernel(
    const uint8_t* __restrict__ wq8, __half* __restrict__ out, int rows, int k_blocks) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int cols = k_blocks * 32;
    const uint8_t* rp = wq8 + (size_t)r * (size_t)k_blocks * 34ULL;
    __half* base = out + (size_t)(r / 16) * 16ULL * (size_t)cols + (size_t)(r % 16) * 16ULL;
    int tid = threadIdx.x;
    int d = tid & 15;
    for (int g = tid >> 4; g < k_blocks; g += 24) {
        const uint8_t* bp = rp + (size_t)g * 34ULL;
        float sc = __half2float(*reinterpret_cast<const __half*>(bp));
        const int8_t* q = reinterpret_cast<const int8_t*>(bp + 2);
        int k0 = g * 32 + 2 * d;
        int k1 = k0 + 1;
        base[(size_t)(k0 / 16) * 256ULL + (k0 % 16)] = __float2half((float)q[2 * d] * sc);
        base[(size_t)(k1 / 16) * 256ULL + (k1 % 16)] = __float2half((float)q[2 * d + 1] * sc);
    }
}

// Mode 0: write __half Y[n_tokens][rows]
// Mode 1: write float Y[n_tokens][rows]
// Mode 2: write float Window->row[t].residual[3][row] (shared expert output)
template<int Mode>
__global__ __launch_bounds__(128) void dense_wmma_2048_kernel(
    const __half* __restrict__ X, const __half* __restrict__ W, void* __restrict__ Y,
    int n_tokens, int rows, int cols, int activate) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
    using Vec = _Float16 __attribute__((ext_vector_type(16)));
    using Acc = float __attribute__((ext_vector_type(8)));
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int sub = lane & 15;
    const int tok_base = blockIdx.y * 16;
    const int out_row = blockIdx.x * 64 + wid * 16 + sub;
    const bool valid_t = (tok_base + sub) < n_tokens;
    const bool valid_r = out_row < rows;
    const Vec zeros = {};
    const __half* xp = X + (size_t)(tok_base + sub) * (size_t)cols;
    const __half* wp = W + (size_t)(out_row / 16) * 16ULL * (size_t)cols + (size_t)sub * 16ULL;
    Acc acc = {};
    #pragma unroll 4
    for (int k = 0; k < cols; k += 16) {
        Vec a = valid_t ? *reinterpret_cast<const Vec*>(xp + k) : zeros;
        Vec b = valid_r ? *reinterpret_cast<const Vec*>(wp + (size_t)k * 16ULL) : zeros;
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
    }
    if (!valid_r) return;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int t = tok_base + 2 * i + (lane >> 4);
        if (t >= n_tokens) continue;
        float v = acc[i];
        if (activate) v = sqrelu_tanh_clamp(v);
        if constexpr (Mode == 0) {
            static_cast<__half*>(Y)[(size_t)t * (size_t)rows + (size_t)out_row] = __float2half(v);
        } else if constexpr (Mode == 1) {
            static_cast<float*>(Y)[(size_t)t * (size_t)rows + (size_t)out_row] = v;
        } else {
            static_cast<Window*>(Y)->row[t].residual[3][out_row] = v;
        }
    }
#else
    (void)X; (void)W; (void)Y; (void)n_tokens; (void)rows; (void)cols; (void)activate;
#endif
}

// Causal GDP recurrence over the full 2048-token window (24 blocks, 1 launch/layer).
// State registers stay live across all tokens; matches dense_gdp_fused_kernel exactly.
__global__ __launch_bounds__(256) void window_gdp_causal_kernel(
    const __half* __restrict__ q_in, const __half* __restrict__ k_in, const __half* __restrict__ v_in,
    float* __restrict__ conv_q_state, float* __restrict__ conv_k_state, float* __restrict__ conv_v_state,
    const float* __restrict__ conv_q_w, const float* __restrict__ conv_k_w, const float* __restrict__ conv_v_w,
    const float* __restrict__ beta_raw, const float* __restrict__ decay_raw,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    const __half* __restrict__ o_gate_raw, const float* __restrict__ o_norm_w,
    float* __restrict__ state, __half* __restrict__ y_out, int n_tokens) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int row = tid >> 6;
    const int col = tid & 63;
    float* s_base = state + (size_t)h * (128ULL * 64ULL);
    float s_reg[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) s_reg[i] = s_base[(row + i * 4) * 64 + col];

    #pragma unroll 1
    for (int t = 0; t < n_tokens; ++t) {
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
            float u = __half2float(q_in[(size_t)t * 3072ULL + cq]);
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
            float u = __half2float(k_in[(size_t)t * 9216ULL + ck]);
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
            float u = __half2float(v_in[(size_t)t * 4608ULL + cv]);
            v_s[j][d] = silu_f32(s0 * conv_v_w[cv * 4 + 0] + s1 * conv_v_w[cv * 4 + 1]
                               + s2 * conv_v_w[cv * 4 + 2] + u * conv_v_w[cv * 4 + 3]);
            conv_v_state[cv * 3 + 0] = s1;
            conv_v_state[cv * 3 + 1] = s2;
            conv_v_state[cv * 3 + 2] = u;
        }
        if (tid == 0) {
            scalar_s[0] = expf(-expf(a_log[h]) * softplus_f32(decay_raw[t * 24 + h] + dt_bias[h]));
            scalar_s[1] = 1.0f / (1.0f + expf(-beta_raw[t * 72 + h * 3 + 0]));
            scalar_s[2] = 1.0f / (1.0f + expf(-beta_raw[t * 72 + h * 3 + 1]));
            scalar_s[3] = 1.0f / (1.0f + expf(-beta_raw[t * 72 + h * 3 + 2]));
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
        for (int i = 0; i < 32; ++i) s_reg[i] *= alpha;

        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            float dot_k = 0.0f;
            #pragma unroll
            for (int i = 0; i < 32; ++i) dot_k = fmaf(s_reg[i], k_s[j][row + i * 4], dot_k);
            red[row][col] = dot_k;
            __syncthreads();
            float pred = red[0][col] + red[1][col] + red[2][col] + red[3][col];
            float delta = scalar_s[1 + j] * (v_s[j][col] - pred);
            #pragma unroll
            for (int i = 0; i < 32; ++i) s_reg[i] = fmaf(k_s[j][row + i * 4], delta, s_reg[i]);
            __syncthreads();
        }
        float out_dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) out_dot = fmaf(s_reg[i], q_s[row + i * 4], out_dot);
        red[row][col] = out_dot;
        __syncthreads();
        if (row == 0) {
            float y = red[0][col] + red[1][col] + red[2][col] + red[3][col];
            float og = __half2float(o_gate_raw[(size_t)t * 1536ULL + h * 64 + col]);
            red[0][col] = y * silu_f32(og);
        }
        __syncthreads();
        if (row == 0) {
            float v = red[0][col];
            float ss = v * v;
            ss = warp_reduce_sum(ss);
            if ((col & 31) == 0) red[1][col >> 5] = ss;
        }
        __syncthreads();
        if (row == 0) {
            float inv = rsqrtf((red[1][0] + red[1][1]) * (1.0f / 64.0f) + 1e-5f);
            float v = red[0][col] * inv * o_norm_w[h * 64 + col];
            y_out[(size_t)t * 1536ULL + h * 64 + col] = __float2half(v);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 32; ++i) s_base[(row + i * 4) * 64 + col] = s_reg[i];
}

// Window router top-10 + FWHT64 cold input preparation (replaces prepare() for window MoE).
__global__ __launch_bounds__(256) void router_topk10_win_kernel(
    const float* __restrict__ gate_logits, const float* __restrict__ router_biases,
    const int16_t* __restrict__ expert_to_slot, const float* __restrict__ z_latent,
    Window* __restrict__ w, int layer, int n_tokens) {
    int t = blockIdx.x;
    if (t >= n_tokens) return;
    int tid = threadIdx.x;
    const float* lg = gate_logits + (size_t)t * 512ULL;
    const float* zl = z_latent + (size_t)t * 768ULL;
    Row& rw = w->row[t];

    __shared__ float s_score[512];
    __shared__ float s_prob[512];
    for (int i = tid; i < 512; i += 256) {
        float p = 1.0f / (1.0f + expf(-lg[i]));
        s_prob[i] = p;
        s_score[i] = p + router_biases[i];
    }
    __syncthreads();

    if (tid == 0) {
        int picked[R];
        float wraw[R];
        float wsum = 0.0f;
        for (int k = 0; k < R; ++k) {
            int best_i = 0;
            float best_s = -1e30f;
            for (int i = 0; i < 512; ++i) {
                float sc = s_score[i];
                if (sc > best_s) { best_s = sc; best_i = i; }
            }
            picked[k] = best_i;
            wraw[k] = s_prob[best_i];
            wsum += wraw[k];
            s_score[best_i] = -2e30f;
        }
        float norm = (wsum > 1e-12f) ? (3.16f / wsum) : 0.0f;
        int hc = 0, cc = 0;
        for (int k = 0; k < R; ++k) {
            int eid = picked[k];
            float wt = wraw[k] * norm;
            int16_t slot = expert_to_slot[eid];
            if (slot >= 0) {
                rw.hot_slot[hc] = (int)slot;
                rw.hot_weight[hc] = wt;
                hc++;
            } else {
                rw.slot[cc] = w->map[layer][eid];
                rw.weight[cc] = wt;
                cc++;
            }
        }
        rw.hot_count = hc;
        rw.count = cc;
    }
    // Prepare hot_in[768] (FP16) and rotated/quantized cold input[768] (FP16).
    for (int g = tid >> 5; g < 12; g += 8) {
        int lane = tid & 31;
        float a = zl[64 * g + lane];
        float b = zl[64 * g + lane + 32];
        rw.hot_in[64 * g + lane] = __float2half(a);
        rw.hot_in[64 * g + lane + 32] = __float2half(b);
        nc_stream::rotate(a, b, lane);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            float v = i ? b : a;
            float peak = fabsf(v);
            #pragma unroll
            for (int d = 16; d; d >>= 1) peak = fmaxf(peak, nce_shfl_xor(peak, d, 32));
            float s = (peak > 1e-12f) ? (peak / 127.0f) : 0.0f;
            int q = (int)roundf(v * (s > 0.0f ? 1.0f / s : 0.0f));
            rw.input[g * 64 + i * 32 + lane] = __float2half((float)q * s);
        }
    }
}

} // namespace nc_wdense

extern "C" {

NCE_API int nce_wdense_embed(const uint8_t* wp, const uint8_t* ws, const uint32_t* tok_ids,
    void* win_ptr, int n_tokens, void* stream) {
    hipLaunchKernelGGL(nc_wdense::embed_win_kernel, dim3(12, n_tokens), dim3(256), 0, (hipStream_t)stream,
        (const uint4*)wp, ws, tok_ids, (nc_stream::Window*)win_ptr, n_tokens);
    return check_hip(hipGetLastError(), "wdense_embed");
}

NCE_API int nce_wdense_read_norm(void* win_ptr, const float* read_logit, const float* norm_w,
    float eps, void* out_fp16, int n_tokens, void* stream) {
    hipLaunchKernelGGL(nc_wdense::wide_read_rmsnorm_fp16_kernel, dim3(n_tokens), dim3(256), 0, (hipStream_t)stream,
        (const nc_stream::Window*)win_ptr, read_logit, norm_w, eps, (__half*)out_fp16, n_tokens);
    return check_hip(hipGetLastError(), "wdense_read_norm");
}

NCE_API int nce_wdense_write(void* win_ptr, const void* u_fp16, const float* write_logit,
    const float* ret_logit, float max_forget, int n_tokens, int add_shared, void* stream) {
    hipLaunchKernelGGL(nc_wdense::wide_write_fp16_kernel, dim3(12, n_tokens), dim3(256), 0, (hipStream_t)stream,
        (nc_stream::Window*)win_ptr, (const __half*)u_fp16, write_logit, ret_logit, max_forget, n_tokens, add_shared);
    return check_hip(hipGetLastError(), "wdense_write");
}

NCE_API int nce_wdense_norm_hot(void* win_ptr, const float* norm_w, float eps,
    void* out_fp16, int n_tokens, void* stream) {
    hipLaunchKernelGGL(nc_wdense::rmsnorm_hot_to_fp16_kernel, dim3(n_tokens), dim3(256), 0, (hipStream_t)stream,
        (const nc_stream::Window*)win_ptr, norm_w, eps, (__half*)out_fp16, n_tokens);
    return check_hip(hipGetLastError(), "wdense_norm_hot");
}

NCE_API int nce_wdense_transfer_r012(void* win_ptr, float* r0, float* r1, float* r2,
    int offset, int save, void* stream) {
    hipLaunchKernelGGL(nc_wdense::transfer_r012_kernel, dim3(12, 32), dim3(256), 0, (hipStream_t)stream,
        (nc_stream::Window*)win_ptr, r0, r1, r2, offset, save);
    return check_hip(hipGetLastError(), "wdense_transfer_r012");
}

NCE_API int nce_wdense_gemm_mx(const uint8_t* wp, const uint8_t* ws, const void* x_fp16,
    void* y_out, void* w_fp16_scratch, int n_tokens, int rows, int cols,
    int activate, int out_mode, void* stream) {
    hipStream_t s = (hipStream_t)stream;
    int k_blocks = cols / 32;
    hipLaunchKernelGGL(nc_wdense::expand_dense_mx_kernel, dim3(rows), dim3(384), 0, s,
        wp, ws, (__half*)w_fp16_scratch, rows, k_blocks);
    dim3 grid((rows + 63) / 64, (n_tokens + 15) / 16);
    if (out_mode == 0) {
        hipLaunchKernelGGL(nc_wdense::dense_wmma_2048_kernel<0>, grid, dim3(128), 0, s,
            (const __half*)x_fp16, (const __half*)w_fp16_scratch, y_out, n_tokens, rows, cols, activate);
    } else if (out_mode == 1) {
        hipLaunchKernelGGL(nc_wdense::dense_wmma_2048_kernel<1>, grid, dim3(128), 0, s,
            (const __half*)x_fp16, (const __half*)w_fp16_scratch, y_out, n_tokens, rows, cols, activate);
    } else {
        hipLaunchKernelGGL(nc_wdense::dense_wmma_2048_kernel<2>, grid, dim3(128), 0, s,
            (const __half*)x_fp16, (const __half*)w_fp16_scratch, y_out, n_tokens, rows, cols, activate);
    }
    return check_hip(hipGetLastError(), "wdense_gemm_mx");
}

NCE_API int nce_wdense_gemm_q8(const uint8_t* wq8, const void* x_fp16,
    void* y_out, void* w_fp16_scratch, int n_tokens, int rows, int cols, int out_mode, void* stream) {
    hipStream_t s = (hipStream_t)stream;
    int k_blocks = cols / 32;
    hipLaunchKernelGGL(nc_wdense::expand_dense_q8_kernel, dim3(rows), dim3(384), 0, s,
        wq8, (__half*)w_fp16_scratch, rows, k_blocks);
    dim3 grid((rows + 63) / 64, (n_tokens + 15) / 16);
    if (out_mode == 0) {
        hipLaunchKernelGGL(nc_wdense::dense_wmma_2048_kernel<0>, grid, dim3(128), 0, s,
            (const __half*)x_fp16, (const __half*)w_fp16_scratch, y_out, n_tokens, rows, cols, 0);
    } else {
        hipLaunchKernelGGL(nc_wdense::dense_wmma_2048_kernel<1>, grid, dim3(128), 0, s,
            (const __half*)x_fp16, (const __half*)w_fp16_scratch, y_out, n_tokens, rows, cols, 0);
    }
    return check_hip(hipGetLastError(), "wdense_gemm_q8");
}

NCE_API int nce_wdense_gdp(
    const void* q_in, const void* k_in, const void* v_in,
    float* cq, float* ck, float* cv,
    const float* cqw, const float* ckw, const float* cvw,
    const float* beta, const float* decay, const float* a_log, const float* dt_bias,
    const void* og_in, const float* onw, float* state, void* y_out, int n_tokens, void* stream) {
    hipLaunchKernelGGL(nc_wdense::window_gdp_causal_kernel, dim3(24), dim3(256), 0, (hipStream_t)stream,
        (const __half*)q_in, (const __half*)k_in, (const __half*)v_in,
        cq, ck, cv, cqw, ckw, cvw, beta, decay, a_log, dt_bias,
        (const __half*)og_in, onw, state, (__half*)y_out, n_tokens);
    return check_hip(hipGetLastError(), "wdense_gdp");
}

NCE_API int nce_wdense_router(const float* gate_logits, const float* router_biases,
    const int16_t* expert_to_slot, const float* z_latent, void* win_ptr, int layer, int n_tokens, void* stream) {
    hipLaunchKernelGGL(nc_wdense::router_topk10_win_kernel, dim3(n_tokens), dim3(256), 0, (hipStream_t)stream,
        gate_logits, router_biases, expert_to_slot, z_latent, (nc_stream::Window*)win_ptr, layer, n_tokens);
    return check_hip(hipGetLastError(), "wdense_router");
}

} // extern "C"
