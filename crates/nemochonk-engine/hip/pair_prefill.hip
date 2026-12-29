// R8: Compact two-window (A, B) shared-expansion expert kernels.
// Exact fixed VRAM ledger: A=88 MiB, B=88 MiB, C=120 MiB, D=72 MiB (368 MiB total, +0 B vs legacy).
namespace nc_pair {
constexpr int N = 2048, D = 768, H = 4096, R = 10;
constexpr int MAT = H * (D / 4 + D / 32);
constexpr int MAX_PAIR_ROUTES = 2 * N * R;

struct alignas(32) PairRow {
    __half input[D], hot_in[D];
    float residual[3][3072], hot[D];
    float weight[R], hot_weight[R];
    int slot[R], hot_slot[R];
    int count, hot_count;
};
static_assert(sizeof(PairRow) == 43200, "PairRow must match PLANS.md 43200 B ledger");

struct PairState {
    PairRow row[N];
    EngineMailbox box[32];
    int map[28][512];
    int context[N / 32][34];
};
static_assert(sizeof(PairState) <= (88ull << 20), "PairState must fit in 88 MiB");

struct PairOutput {
    float output[MAX_PAIR_ROUTES][D]; // 2 * 2048 * 10 * 768 * 4 = 120 MiB exact
};
static_assert(sizeof(PairOutput) == (120ull << 20), "PairOutput C must be exactly 120 MiB");

struct PairJob {
    int slot_in_group; // 0..b-1 (indexes expanded matrix in D)
    int base_row;      // starting row index inside routes[slot_in_group]
    int row_count;     // 1..16 valid rows in this tile
    int pad;
};

struct PairMeta {
    // 8 active experts per group, up to 4096 routes each = 128 KiB
    uint32_t routes[8][2 * N];
    // Per-expert metadata for current group (max 8 experts)
    unsigned count[8];
    unsigned job_start[8];
    unsigned job_count[8];
    // Up to 512 jobs per group (budget guarantees 48*b + J <= 512 -> J <= 464)
    PairJob jobs[512];
    unsigned total_jobs;
    // Remap arrays for the two windows (orig_slot -> 0..b-1 in current group, or -1 skip)
    int remap_a[355];
    int remap_b[355];
    // Hot remap (0..hot_total-1 -> 0..b-1 in current group, or -1 skip)
    int hot_remap[512];
};
static_assert(sizeof(PairMeta) <= (8ull << 20), "PairMeta must fit in 8 MiB");

// Global route encoding: bit 20 = window (0 or 1), bits 0..19 = local_tok * R + rank_pos.
// For cold rank j in [0, count): rank_pos = R - 1 - j (right-grown, disjoint from hot).
// For hot rank j in [0, hot_count): rank_pos = j (left-grown).
__device__ __forceinline__ int enc_route(int win, int tok, int rank_pos) {
    return (win * N + tok) * R + rank_pos;
}
__device__ __forceinline__ void dec_route(uint32_t g, int& win, int& tok, int& rank_pos) {
    int v = (int)g;
    int t_all = v / R;
    rank_pos = v - t_all * R;
    win = (t_all >= N) ? 1 : 0;
    tok = win ? (t_all - N) : t_all;
}

__global__ void clear_group_counts(PairMeta* m, int b) {
    int i = threadIdx.x;
    if (i < b) {
        m->count[i] = 0u;
        m->job_start[i] = 0u;
        m->job_count[i] = 0u;
    }
    if (i == 0) m->total_jobs = 0u;
}

template<bool Hot>
__global__ void select_pair_routes(
    const PairState* wa, const PairState* wb, PairMeta* m, int n_each
) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int total = 2 * n_each * R;
    if (idx >= total) return;
    int win = (idx >= n_each * R) ? 1 : 0;
    int local = win ? (idx - n_each * R) : idx;
    int tok = local / R;
    int j = local - tok * R;
    const PairRow& r = win ? wb->row[tok] : wa->row[tok];
    int cnt = Hot ? r.hot_count : r.count;
    if (j >= cnt) return;
    int orig = Hot ? r.hot_slot[j] : r.slot[j];
    int gslot = Hot ? m->hot_remap[orig] : (win ? m->remap_b[orig] : m->remap_a[orig]);
    if (gslot < 0) return;
    unsigned pos = atomicAdd(&m->count[gslot], 1u);
    int rpos = Hot ? j : (R - 1 - j);
    m->routes[gslot][pos] = (uint32_t)enc_route(win, tok, rpos);
}

// Single-block prefix scan building exact compact PairJob list in physical group order.
__global__ void build_pair_jobs(PairMeta* m, int b) {
    if (threadIdx.x != 0) return;
    unsigned off = 0u;
    for (int e = 0; e < b; ++e) {
        unsigned c = m->count[e];
        unsigned jn = (c + 15u) >> 4;
        m->job_start[e] = off;
        m->job_count[e] = jn;
        for (unsigned k = 0; k < jn; ++k) {
            unsigned base = k << 4;
            unsigned rc = (c - base < 16u) ? (c - base) : 16u;
            m->jobs[off + k] = PairJob{e, (int)base, (int)rc, 0};
        }
        off += jn;
    }
    m->total_jobs = off;
}

__device__ __forceinline__ float lm_level(unsigned k) {
    float mag = ((k & 3u) == 0u || (k & 3u) == 3u) ? 1.5104176f : 0.45278004f;
    return (k & 2u) ? mag : -mag;
}

__global__ void expand_pair_cold_w1(
    const unsigned char* bank, const PairMeta* m, __half* matrix_base, int bank_offset
) {
    int e = blockIdx.y, r = blockIdx.x, g = threadIdx.x / 16, d = threadIdx.x % 16;
    if (!m->count[e]) return;
    auto p = bank + (size_t)(bank_offset + e) * 2ULL * MAT;
    unsigned b = p[(size_t)r * 192ULL + g * 16 + d];
    float scale = __half2float(reinterpret_cast<const __half*>(p + (size_t)H * 192ULL)[r * 12 + g]) * (1.5104176f / 10.f);
    auto dest = matrix_base + (size_t)e * D * H + (size_t)(r / 16) * 16 * D + (size_t)g * 1024 + (size_t)(r % 16) * 16 + d;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        int code = (b >> (2 * u)) & 3;
        dest[u * 256] = __float2half(scale * (float)(6 * code + (code + 1) / 2 - 10));
    }
}

__global__ void expand_pair_cold_w2(
    const unsigned char* bank, const PairMeta* m, __half* matrix_base, int bank_offset
) {
    __shared__ __half tile[64][68];
    int e = blockIdx.z, g = blockIdx.y, k0 = blockIdx.x * 64;
    if (!m->count[e]) return;
    auto p = bank + ((size_t)(bank_offset + e) * 2ULL + 1ULL) * MAT;
    auto sc = reinterpret_cast<const __half*>(p + (size_t)H * 192ULL);
    int d = threadIdx.x % 16;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        int k = threadIdx.x / 16 + 16 * q;
        unsigned b = p[(size_t)(k0 + k) * 192ULL + g * 16 + d];
        float scale = __half2float(sc[(k0 + k) * 12 + g]);
        #pragma unroll
        for (int u = 0; u < 4; ++u) tile[k][4 * d + u] = __float2half(lm_level(b >> (2 * u)) * scale);
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int r = g * 64 + (j / 4) * 16, k = k0 + (j % 4) * 16;
        matrix_base[(size_t)e * D * H + (size_t)r * H + (size_t)k * 16 + threadIdx.x] =
            tile[(j % 4) * 16 + d][(j / 4) * 16 + threadIdx.x / 16];
    }
}

__global__ void expand_pair_hot_w1(
    const uint8_t* w1p, const uint8_t* w1s, const PairMeta* m, __half* matrix_base, int first_hot
) {
    int e = blockIdx.y, r = blockIdx.x, tid = threadIdx.x;
    if (!m->count[e]) return;
    int slot = first_hot + e;
    int g = tid / 16, d = tid % 16;
    uint8_t byte = w1p[((size_t)slot * H + (size_t)r) * 384 + (size_t)g * 16 + d];
    float sc = e8m0_to_f32_dev(w1s[((size_t)slot * H + (size_t)r) * 24 + g]);
    float v0 = fp4_e2m1_to_f32(byte & 15u) * sc;
    float v1 = fp4_e2m1_to_f32(byte >> 4) * sc;
    int k0 = g * 32 + 2 * d, k1 = k0 + 1;
    auto base = matrix_base + (size_t)e * D * H + (size_t)(r / 16) * 16 * D + (size_t)(r % 16) * 16;
    base[(k0 / 16) * 256 + (k0 % 16)] = __float2half(v0);
    base[(k1 / 16) * 256 + (k1 % 16)] = __float2half(v1);
}

__global__ void expand_pair_hot_w2(
    const uint16_t* w2p, const uint32_t* w2s, const PairMeta* m, __half* matrix_base, int first_hot
) {
    int e = blockIdx.z, b = blockIdx.x, t = blockIdx.y * 4 + (threadIdx.x & 3), kk = threadIdx.x >> 2;
    if (!m->count[e]) return;
    int slot = first_hot + e;
    int k = b * 32 + kk;
    uint32_t sc = w2s[((size_t)slot * 128 + (size_t)b) * 192 + t];
    uint16_t pk = w2p[(((size_t)slot * 128 + (size_t)b) * 32 + (size_t)kk) * 192 + t];
    auto base = matrix_base + (size_t)e * D * H + (size_t)(k / 16) * 256 + (k % 16);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int r = t * 4 + j;
        float v = fp4_e2m1_to_f32((pk >> (4 * j)) & 15u) * e8m0_to_f32_dev(sc >> (8 * j));
        base[(r / 16) * 16 * H + (r % 16) * 16] = __float2half(v);
    }
}

template<bool Input, bool Hot>
__global__ __launch_bounds__(128) void pair_product(
    const PairState* wa, const PairState* wb, const PairMeta* m,
    const __half* matrix_base, __half* hidden_base, PairOutput* out_c
) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
    using Vec = _Float16 __attribute__((ext_vector_type(16)));
    using Acc = float __attribute__((ext_vector_type(8)));
    constexpr int K = Input ? D : H;
    const int lane = threadIdx.x & 31, sub = lane & 15;
    const int output = blockIdx.x * 64 + (threadIdx.x >> 5) * 16 + sub;
    const Vec zeros = {};
    const unsigned nj = m->total_jobs;
    for (unsigned j_ord = blockIdx.y; j_ord < nj; j_ord += gridDim.y) {
        PairJob job = m->jobs[j_ord];
        int e = job.slot_in_group;
        int base = job.base_row;
        int rc = job.row_count;
        bool valid = sub < rc;
        uint32_t groute = valid ? m->routes[e][base + sub] : m->routes[e][base];
        int win = 0, tok = 0, rpos = 0;
        dec_route(groute, win, tok, rpos);
        const PairRow& row = win ? wb->row[tok] : wa->row[tok];
        const __half* x = Input ? (Hot ? row.hot_in : row.input)
                                : hidden_base + ((size_t)j_ord * 16ULL + (size_t)sub) * (size_t)H;
        const __half* y = matrix_base + (size_t)e * D * H + (size_t)(output / 16) * 16 * K + (size_t)sub * 16;
        Acc acc = {};
        #pragma unroll 4
        for (int k = 0; k < K; k += 16) {
            Vec a = valid ? *reinterpret_cast<const Vec*>(x + k) : zeros;
            Vec b = *reinterpret_cast<const Vec*>(y + (size_t)k * 16ULL);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int u = 2 * i + (lane >> 4);
            if (u < rc) {
                if constexpr (Input) {
                    hidden_base[((size_t)j_ord * 16ULL + (size_t)u) * (size_t)H + (size_t)output] =
                        __float2half(sqrelu_tanh_clamp(acc[i]));
                } else {
                    uint32_t out_r = m->routes[e][base + u];
                    out_c->output[out_r][output] = acc[i];
                }
            }
        }
    }
#else
    (void)wa; (void)wb; (void)m; (void)matrix_base; (void)hidden_base; (void)out_c;
#endif
}

__global__ void pair_combine_hot(PairState* w, const PairOutput* c, int win_ord) {
    int t = blockIdx.x, k = threadIdx.x;
    PairRow& r = w->row[t];
    float acc = 0.f;
    for (int j = 0; j < r.hot_count; ++j) {
        acc = fmaf(r.hot_weight[j], c->output[enc_route(win_ord, t, j)][k], acc);
    }
    r.hot[k] = acc;
}

__global__ void pair_combine_cold(PairState* w, const PairOutput* c, int win_ord) {
    int t = blockIdx.x, lane = threadIdx.x & 31, k = (threadIdx.x >> 5) * 64 + lane;
    PairRow& r = w->row[t];
    float a = 0.f, b = 0.f;
    for (int j = 0; j < r.count; ++j) {
        int g = enc_route(win_ord, t, R - 1 - j);
        a = fmaf(r.weight[j], c->output[g][k], a);
        b = fmaf(r.weight[j], c->output[g][k + 32], b);
    }
    nc_stream::rotate(a, b, lane);
    r.hot[k] += __half2float(__float2half(a));
    r.hot[k + 32] += __half2float(__float2half(b));
}

} // namespace nc_pair

extern "C" NCE_API int nce_pair_sizes(size_t* out_state, size_t* out_row, size_t* out_c, size_t* out_meta) {
    if (out_state) *out_state = sizeof(nc_pair::PairState);
    if (out_row) *out_row = sizeof(nc_pair::PairRow);
    if (out_c) *out_c = sizeof(nc_pair::PairOutput);
    if (out_meta) *out_meta = sizeof(nc_pair::PairMeta);
    return 0;
}

namespace nc_pair {
struct ColdGroupDesc {
    int16_t slot[8];
    uint8_t mask_a;
    uint8_t mask_b;
};

__global__ void select_pair_cold_byval(
    const PairState* wa, const PairState* wb, PairMeta* m, ColdGroupDesc d, int b, int n_each
) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int total = 2 * n_each * R;
    if (idx >= total) return;
    int win = (idx >= n_each * R) ? 1 : 0;
    int local = win ? (idx - n_each * R) : idx;
    int tok = local / R;
    int j = local - tok * R;
    const PairRow& r = win ? wb->row[tok] : wa->row[tok];
    if (j >= r.count) return;
    int orig = r.slot[j];
    uint8_t mask = win ? d.mask_b : d.mask_a;
    int gslot = -1;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < b && ((mask >> k) & 1u) && (int)d.slot[k] == orig) {
            gslot = k;
        }
    }
    if (gslot < 0) return;
    unsigned pos = atomicAdd(&m->count[gslot], 1u);
    m->routes[gslot][pos] = (uint32_t)enc_route(win, tok, R - 1 - j);
}

__global__ void select_pair_hot_range(
    const PairState* wa, const PairState* wb, PairMeta* m, int first_hot, int b, int n_each
) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int total = 2 * n_each * R;
    if (idx >= total) return;
    int win = (idx >= n_each * R) ? 1 : 0;
    int local = win ? (idx - n_each * R) : idx;
    int tok = local / R;
    int j = local - tok * R;
    const PairRow& r = win ? wb->row[tok] : wa->row[tok];
    if (j >= r.hot_count) return;
    int gslot = r.hot_slot[j] - first_hot;
    if (gslot < 0 || gslot >= b) return;
    unsigned pos = atomicAdd(&m->count[gslot], 1u);
    m->routes[gslot][pos] = (uint32_t)enc_route(win, tok, j);
}
} // namespace nc_pair

extern "C" NCE_API int nce_pair_cold_group_fast(
    const void* wa, const void* wb, void* out_c, void* buf_d,
    const unsigned char* bank, const int* slots, int mask_a, int mask_b,
    int b, int bank_offset, int n_each, void* stream
) {
    using namespace nc_pair;
    if (b <= 0 || b > 8) return -1;
    hipStream_t s = (hipStream_t)stream;
    auto* m = static_cast<PairMeta*>(buf_d);
    auto* mat = reinterpret_cast<__half*>(static_cast<uint8_t*>(buf_d) + (8ull << 20));
    auto* hid = reinterpret_cast<__half*>(static_cast<uint8_t*>(buf_d) + (8ull << 20) + (size_t)b * (6ull << 20));
    ColdGroupDesc d{};
    for (int k = 0; k < b; ++k) d.slot[k] = (int16_t)slots[k];
    d.mask_a = (uint8_t)mask_a;
    d.mask_b = (uint8_t)mask_b;
    hipLaunchKernelGGL(clear_group_counts, dim3(1), dim3(32), 0, s, m, b);
    hipLaunchKernelGGL(select_pair_cold_byval, dim3((2 * n_each * R + 255) / 256), dim3(256), 0, s,
        (const PairState*)wa, (const PairState*)wb, m, d, b, n_each);
    hipLaunchKernelGGL(build_pair_jobs, dim3(1), dim3(32), 0, s, m, b);
    hipLaunchKernelGGL(expand_pair_cold_w1, dim3(4096, b), dim3(192), 0, s, bank, m, mat, bank_offset);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(pair_product<true, false>), dim3(64, 32), dim3(128), 0, s,
        (const PairState*)wa, (const PairState*)wb, m, mat, hid, (PairOutput*)out_c);
    hipLaunchKernelGGL(expand_pair_cold_w2, dim3(64, 12, b), dim3(256), 0, s, bank, m, mat, bank_offset);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(pair_product<false, false>), dim3(12, 64), dim3(128), 0, s,
        (const PairState*)wa, (const PairState*)wb, m, mat, hid, (PairOutput*)out_c);
    return check_hip(hipGetLastError(), "pair_cold_group_fast");
}

extern "C" NCE_API int nce_pair_hot_group_fast(
    const void* wa, const void* wb, void* out_c, void* buf_d,
    const uint8_t* w1p, const uint8_t* w1s, const uint16_t* w2p, const uint32_t* w2s,
    int b, int first_hot, int n_each, void* stream
) {
    using namespace nc_pair;
    if (b <= 0 || b > 8) return -1;
    hipStream_t s = (hipStream_t)stream;
    auto* m = static_cast<PairMeta*>(buf_d);
    auto* mat = reinterpret_cast<__half*>(static_cast<uint8_t*>(buf_d) + (8ull << 20));
    auto* hid = reinterpret_cast<__half*>(static_cast<uint8_t*>(buf_d) + (8ull << 20) + (size_t)b * (6ull << 20));
    hipLaunchKernelGGL(clear_group_counts, dim3(1), dim3(32), 0, s, m, b);
    hipLaunchKernelGGL(select_pair_hot_range, dim3((2 * n_each * R + 255) / 256), dim3(256), 0, s,
        (const PairState*)wa, (const PairState*)wb, m, first_hot, b, n_each);
    hipLaunchKernelGGL(build_pair_jobs, dim3(1), dim3(32), 0, s, m, b);
    hipLaunchKernelGGL(expand_pair_hot_w1, dim3(4096, b), dim3(384), 0, s, w1p, w1s, m, mat, first_hot);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(pair_product<true, true>), dim3(64, 32), dim3(128), 0, s,
        (const PairState*)wa, (const PairState*)wb, m, mat, hid, (PairOutput*)out_c);
    hipLaunchKernelGGL(expand_pair_hot_w2, dim3(128, 48, b), dim3(128), 0, s, w2p, w2s, m, mat, first_hot);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(pair_product<false, true>), dim3(12, 64), dim3(128), 0, s,
        (const PairState*)wa, (const PairState*)wb, m, mat, hid, (PairOutput*)out_c);
    return check_hip(hipGetLastError(), "pair_hot_group_fast");
}

extern "C" NCE_API int nce_pair_cold_group(
    const void* wa, const void* wb, void* out_c, void* buf_d,
    const unsigned char* bank, const int* remap_a, const int* remap_b,
    int b, int bank_offset, int n_each, void* stream
) {
    using namespace nc_pair;
    if (b <= 0 || b > 8) return -1;
    hipStream_t s = (hipStream_t)stream;
    auto* m = static_cast<PairMeta*>(buf_d);
    auto* mat = reinterpret_cast<__half*>(static_cast<uint8_t*>(buf_d) + (8ull << 20));
    auto* hid = reinterpret_cast<__half*>(static_cast<uint8_t*>(buf_d) + (8ull << 20) + (size_t)b * (6ull << 20));
    auto rc = hipMemcpyAsync(m->remap_a, remap_a, 355 * sizeof(int), hipMemcpyHostToDevice, s);
    if (rc == hipSuccess) rc = hipMemcpyAsync(m->remap_b, remap_b, 355 * sizeof(int), hipMemcpyHostToDevice, s);
    if (rc != hipSuccess) return check_hip(rc, "pair remap h2d");
    hipLaunchKernelGGL(clear_group_counts, dim3(1), dim3(32), 0, s, m, b);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(select_pair_routes<false>), dim3((2 * n_each * R + 255) / 256), dim3(256), 0, s,
        (const PairState*)wa, (const PairState*)wb, m, n_each);
    hipLaunchKernelGGL(build_pair_jobs, dim3(1), dim3(32), 0, s, m, b);
    hipLaunchKernelGGL(expand_pair_cold_w1, dim3(4096, b), dim3(192), 0, s, bank, m, mat, bank_offset);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(pair_product<true, false>), dim3(64, 32), dim3(128), 0, s,
        (const PairState*)wa, (const PairState*)wb, m, mat, hid, (PairOutput*)out_c);
    hipLaunchKernelGGL(expand_pair_cold_w2, dim3(64, 12, b), dim3(256), 0, s, bank, m, mat, bank_offset);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(pair_product<false, false>), dim3(12, 64), dim3(128), 0, s,
        (const PairState*)wa, (const PairState*)wb, m, mat, hid, (PairOutput*)out_c);
    return check_hip(hipGetLastError(), "pair_cold_group");
}

extern "C" NCE_API int nce_pair_hot_group(
    const void* wa, const void* wb, void* out_c, void* buf_d,
    const uint8_t* w1p, const uint8_t* w1s, const uint16_t* w2p, const uint32_t* w2s,
    const int* hot_remap, int hot_total, int b, int first_hot, int n_each, void* stream
) {
    using namespace nc_pair;
    if (b <= 0 || b > 8) return -1;
    hipStream_t s = (hipStream_t)stream;
    auto* m = static_cast<PairMeta*>(buf_d);
    auto* mat = reinterpret_cast<__half*>(static_cast<uint8_t*>(buf_d) + (8ull << 20));
    auto* hid = reinterpret_cast<__half*>(static_cast<uint8_t*>(buf_d) + (8ull << 20) + (size_t)b * (6ull << 20));
    auto rc = hipMemcpyAsync(m->hot_remap, hot_remap, (size_t)hot_total * sizeof(int), hipMemcpyHostToDevice, s);
    if (rc != hipSuccess) return check_hip(rc, "pair hot remap h2d");
    hipLaunchKernelGGL(clear_group_counts, dim3(1), dim3(32), 0, s, m, b);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(select_pair_routes<true>), dim3((2 * n_each * R + 255) / 256), dim3(256), 0, s,
        (const PairState*)wa, (const PairState*)wb, m, n_each);
    hipLaunchKernelGGL(build_pair_jobs, dim3(1), dim3(32), 0, s, m, b);
    hipLaunchKernelGGL(expand_pair_hot_w1, dim3(4096, b), dim3(384), 0, s, w1p, w1s, m, mat, first_hot);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(pair_product<true, true>), dim3(64, 32), dim3(128), 0, s,
        (const PairState*)wa, (const PairState*)wb, m, mat, hid, (PairOutput*)out_c);
    hipLaunchKernelGGL(expand_pair_hot_w2, dim3(128, 48, b), dim3(128), 0, s, w2p, w2s, m, mat, first_hot);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(pair_product<false, true>), dim3(12, 64), dim3(128), 0, s,
        (const PairState*)wa, (const PairState*)wb, m, mat, hid, (PairOutput*)out_c);
    return check_hip(hipGetLastError(), "pair_hot_group");
}

extern "C" NCE_API int nce_pair_combine_hot(void* w, const void* out_c, int win_ord, int n, void* stream) {
    hipLaunchKernelGGL(nc_pair::pair_combine_hot, dim3(n), dim3(nc_pair::D), 0, (hipStream_t)stream,
        (nc_pair::PairState*)w, (const nc_pair::PairOutput*)out_c, win_ord);
    return check_hip(hipGetLastError(), "pair_combine_hot");
}

extern "C" NCE_API int nce_pair_combine_cold(void* w, const void* out_c, int win_ord, int n, void* stream) {
    hipLaunchKernelGGL(nc_pair::pair_combine_cold, dim3(n), dim3(384), 0, (hipStream_t)stream,
        (nc_pair::PairState*)w, (const nc_pair::PairOutput*)out_c, win_ord);
    return check_hip(hipGetLastError(), "pair_combine_cold");
}

namespace nc_pair {
__global__ __launch_bounds__(256) void pair_embed_kernel(
    const uint4* __restrict__ w_packed, const uint8_t* __restrict__ w_scale,
    const uint32_t* __restrict__ token_ids, PairState* w, int n_tokens) {
    int t = blockIdx.y;
    int col = blockIdx.x * 256 + threadIdx.x;
    if (t >= n_tokens || col >= 3072) return;
    uint32_t tok = token_ids[t];
    int b = col >> 5, j = col & 31, k_blocks = 3072 >> 5;
    uint4 pk = w_packed[(size_t)tok * (size_t)k_blocks + b];
    float sc = e8m0_to_f32_dev(w_scale[(size_t)tok * (size_t)k_blocks + b]);
    uint32_t word = (j < 8) ? pk.x : ((j < 16) ? pk.y : ((j < 24) ? pk.z : pk.w));
    float val = fp4_e2m1_to_f32((word >> (4 * (j & 7))) & 15u) * sc;
    PairRow& r = w->row[t];
    r.residual[0][col] = val;
    r.residual[1][col] = val;
    r.residual[2][col] = val;
}

__global__ __launch_bounds__(256) void pair_read_norm_kernel(
    const PairState* __restrict__ w, const float* __restrict__ read_logit,
    const float* __restrict__ norm_w, float eps, __half* __restrict__ out_x, int n_tokens) {
    int t = blockIdx.x;
    if (t >= n_tokens) return;
    int tid = threadIdx.x;
    float w0 = 1.0f / (1.0f + expf(-read_logit[0]));
    float w1 = 1.0f / (1.0f + expf(-read_logit[1]));
    float w2 = 1.0f / (1.0f + expf(-read_logit[2]));
    const PairRow& r = w->row[t];
    __shared__ float s_sum[8];
    float ss = 0.0f;
    for (int i = tid; i < 3072; i += 256) {
        float v = r.residual[0][i] * w0 + r.residual[1][i] * w1 + r.residual[2][i] * w2;
        ss = fmaf(v, v, ss);
    }
    int lane = tid & 31, wid = tid >> 5;
    ss = warp_reduce_sum(ss);
    if (!lane) s_sum[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? s_sum[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (!lane) s_sum[0] = rsqrtf(tot / 3072.0f + eps);
    }
    __syncthreads();
    float inv = s_sum[0];
    __half* dst = out_x + (size_t)t * 3072ULL;
    for (int i = tid; i < 3072; i += 256) {
        float v = r.residual[0][i] * w0 + r.residual[1][i] * w1 + r.residual[2][i] * w2;
        dst[i] = __float2half(v * inv * norm_w[i]);
    }
}

__global__ __launch_bounds__(256) void pair_write_kernel(
    PairState* __restrict__ w, const __half* __restrict__ u_fp16,
    const float* __restrict__ shared_f32, const float* __restrict__ write_logit,
    const float* __restrict__ ret_logit, float max_forget, int n_tokens, int add_shared) {
    int t = blockIdx.y;
    int col = blockIdx.x * 256 + threadIdx.x;
    if (t >= n_tokens || col >= 3072) return;
    float g0 = 2.0f / (1.0f + expf(-write_logit[0]));
    float g1 = 2.0f / (1.0f + expf(-write_logit[1]));
    float g2 = 2.0f / (1.0f + expf(-write_logit[2]));
    float r0 = 1.0f - max_forget / (1.0f + expf(ret_logit[0]));
    float r1 = 1.0f - max_forget / (1.0f + expf(ret_logit[1]));
    float r2 = 1.0f - max_forget / (1.0f + expf(ret_logit[2]));
    PairRow& r = w->row[t];
    float u = __half2float(u_fp16[(size_t)t * 3072ULL + col]);
    if (add_shared) u += shared_f32[(size_t)t * 3072ULL + col];
    r.residual[0][col] = r.residual[0][col] * r0 + u * g0;
    r.residual[1][col] = r.residual[1][col] * r1 + u * g1;
    r.residual[2][col] = r.residual[2][col] * r2 + u * g2;
}

__global__ __launch_bounds__(256) void pair_norm_hot_kernel(
    const PairState* __restrict__ w, const float* __restrict__ norm_w,
    float eps, __half* __restrict__ out_x, int n_tokens) {
    int t = blockIdx.x;
    if (t >= n_tokens) return;
    int tid = threadIdx.x;
    const PairRow& r = w->row[t];
    __shared__ float s_sum[8];
    float ss = 0.0f;
    for (int i = tid; i < D; i += 256) {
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
        if (!lane) s_sum[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    float inv = s_sum[0];
    __half* dst = out_x + (size_t)t * (size_t)D;
    for (int i = tid; i < D; i += 256) {
        dst[i] = __float2half(r.hot[i] * inv * norm_w[i]);
    }
}

__global__ __launch_bounds__(256) void pair_transfer_r012_kernel(
    PairState* __restrict__ w, float* __restrict__ r0, float* __restrict__ r1,
    float* __restrict__ r2, int offset, int save) {
    int t = blockIdx.y;
    int col = blockIdx.x * 256 + threadIdx.x;
    PairRow& r = w->row[offset + t];
    if (save) {
        r.residual[0][col] = r0[t * 3072 + col];
        r.residual[1][col] = r1[t * 3072 + col];
        r.residual[2][col] = r2[t * 3072 + col];
    } else {
        r0[t * 3072 + col] = r.residual[0][col];
        r1[t * 3072 + col] = r.residual[1][col];
        r2[t * 3072 + col] = r.residual[2][col];
    }
}

__global__ __launch_bounds__(256) void pair_router_kernel(
    const float* __restrict__ gate_logits, const float* __restrict__ router_biases,
    const int16_t* __restrict__ expert_to_slot, const float* __restrict__ z_latent,
    PairState* __restrict__ w, int layer, int n_tokens) {
    int t = blockIdx.x;
    if (t >= n_tokens) return;
    int tid = threadIdx.x;
    const float* lg = gate_logits + (size_t)t * 512ULL;
    const float* zl = z_latent + (size_t)t * 768ULL;
    PairRow& rw = w->row[t];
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

__global__ void pair_count_cold_kernel(const PairState* w, int* counts, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n * R) return;
    const PairRow& r = w->row[i / R];
    int j = i % R;
    if (j < r.count) {
        int s = r.slot[j];
        if (s >= 0 && s < 355) atomicAdd(&counts[s], 1);
    }
}

__global__ void pair_gather_rare_kernel(
    const PairState* w, const int* remap, int n,
    int* out_route_ids, int* out_slots, __half* out_inputs, int* out_count, int max_out
) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n * R) return;
    const PairRow& r = w->row[i / R];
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

__global__ void pair_scatter_cpu_kernel(
    PairOutput* c, const int* route_ids, const float* vals, int win_ord, int n_routes
) {
    int idx = blockIdx.x;
    if (idx >= n_routes) return;
    int rid = route_ids[idx] + win_ord * (N * R);
    const float* src = vals + (size_t)idx * (size_t)D;
    float* dst = c->output[rid];
    for (int k = threadIdx.x; k < D; k += 256) {
        dst[k] = src[k];
    }
}
} // namespace nc_pair

extern "C" {

NCE_API void* nce_pair_box(void* ptr) {
    return static_cast<nc_pair::PairState*>(ptr)->box;
}

NCE_API int nce_pair_init(void* ptr, const int* map, const int* ctx, int chunks) {
    auto* w = static_cast<nc_pair::PairState*>(ptr);
    auto rc = hipMemcpy(w->map, map, sizeof(w->map), hipMemcpyHostToDevice);
    if (rc == hipSuccess) rc = hipMemcpy(w->context, ctx, (size_t)chunks * 34 * sizeof(int), hipMemcpyHostToDevice);
    return check_hip(rc, "pair_init");
}

NCE_API int nce_pair_copy_ctx(void* ptr, void* context_dev, int tile, void* stream) {
    auto* w = static_cast<nc_pair::PairState*>(ptr);
    auto rc = hipMemcpyAsync(context_dev, w->context[tile], 136, hipMemcpyDeviceToDevice, (hipStream_t)stream);
    return check_hip(rc, "pair_copy_ctx");
}

NCE_API int nce_pair_embed(const uint8_t* wp, const uint8_t* ws, const uint32_t* tok_ids,
    void* state_ptr, int n_tokens, void* stream) {
    hipLaunchKernelGGL(nc_pair::pair_embed_kernel, dim3(12, n_tokens), dim3(256), 0, (hipStream_t)stream,
        (const uint4*)wp, ws, tok_ids, (nc_pair::PairState*)state_ptr, n_tokens);
    return check_hip(hipGetLastError(), "pair_embed");
}

NCE_API int nce_pair_read_norm(void* state_ptr, const float* read_logit, const float* norm_w,
    float eps, void* out_fp16, int n_tokens, void* stream) {
    hipLaunchKernelGGL(nc_pair::pair_read_norm_kernel, dim3(n_tokens), dim3(256), 0, (hipStream_t)stream,
        (const nc_pair::PairState*)state_ptr, read_logit, norm_w, eps, (__half*)out_fp16, n_tokens);
    return check_hip(hipGetLastError(), "pair_read_norm");
}

NCE_API int nce_pair_write(void* state_ptr, const void* u_fp16, const float* shared_f32,
    const float* write_logit, const float* ret_logit, float max_forget, int n_tokens, int add_shared, void* stream) {
    hipLaunchKernelGGL(nc_pair::pair_write_kernel, dim3(12, n_tokens), dim3(256), 0, (hipStream_t)stream,
        (nc_pair::PairState*)state_ptr, (const __half*)u_fp16, shared_f32, write_logit, ret_logit, max_forget, n_tokens, add_shared);
    return check_hip(hipGetLastError(), "pair_write");
}

NCE_API int nce_pair_norm_hot(void* state_ptr, const float* norm_w, float eps,
    void* out_fp16, int n_tokens, void* stream) {
    hipLaunchKernelGGL(nc_pair::pair_norm_hot_kernel, dim3(n_tokens), dim3(256), 0, (hipStream_t)stream,
        (const nc_pair::PairState*)state_ptr, norm_w, eps, (__half*)out_fp16, n_tokens);
    return check_hip(hipGetLastError(), "pair_norm_hot");
}

NCE_API int nce_pair_transfer_r012(void* state_ptr, float* r0, float* r1, float* r2,
    int offset, int save, void* stream) {
    hipLaunchKernelGGL(nc_pair::pair_transfer_r012_kernel, dim3(12, 32), dim3(256), 0, (hipStream_t)stream,
        (nc_pair::PairState*)state_ptr, r0, r1, r2, offset, save);
    return check_hip(hipGetLastError(), "pair_transfer_r012");
}

NCE_API int nce_pair_router(const float* gate_logits, const float* router_biases,
    const int16_t* expert_to_slot, const float* z_latent, void* state_ptr, int layer, int n_tokens, void* stream) {
    hipLaunchKernelGGL(nc_pair::pair_router_kernel, dim3(n_tokens), dim3(256), 0, (hipStream_t)stream,
        gate_logits, router_biases, expert_to_slot, z_latent, (nc_pair::PairState*)state_ptr, layer, n_tokens);
    return check_hip(hipGetLastError(), "pair_router");
}

NCE_API int nce_pair_count_cold(void* state_ptr, int* counts_dev, int n, void* stream) {
    auto s = (hipStream_t)stream;
    auto rc = hipMemsetAsync(counts_dev, 0, 355 * sizeof(int), s);
    if (rc != hipSuccess) return check_hip(rc, "pair_count_cold memset");
    hipLaunchKernelGGL(nc_pair::pair_count_cold_kernel, dim3((n * 10 + 255) / 256), dim3(256), 0, s,
        (const nc_pair::PairState*)state_ptr, counts_dev, n);
    return check_hip(hipGetLastError(), "pair_count_cold");
}

NCE_API int nce_pair_gather_rare(void* state_ptr, const int* remap_dev, int n,
    int* route_ids_dev, int* slots_dev, void* inputs_dev, int* count_dev, int max_out, void* stream) {
    auto s = (hipStream_t)stream;
    auto rc = hipMemsetAsync(count_dev, 0, sizeof(int), s);
    if (rc != hipSuccess) return check_hip(rc, "pair_gather_rare memset");
    hipLaunchKernelGGL(nc_pair::pair_gather_rare_kernel, dim3((n * 10 + 255) / 256), dim3(256), 0, s,
        (const nc_pair::PairState*)state_ptr, remap_dev, n, route_ids_dev, slots_dev, (__half*)inputs_dev, count_dev, max_out);
    return check_hip(hipGetLastError(), "pair_gather_rare");
}

NCE_API int nce_pair_scatter_cpu(void* out_c, const int* route_ids_dev, const float* vals_dev,
    int win_ord, int n_routes, void* stream) {
    if (n_routes <= 0) return 0;
    hipLaunchKernelGGL(nc_pair::pair_scatter_cpu_kernel, dim3(n_routes), dim3(256), 0, (hipStream_t)stream,
        (nc_pair::PairOutput*)out_c, route_ids_dev, vals_dev, win_ord, n_routes);
    return check_hip(hipGetLastError(), "pair_scatter_cpu");
}

namespace nc_pair {
__global__ void pair_count_hot_kernel(const PairState* w, int* counts, int hot_total, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n * R) return;
    const PairRow& r = w->row[i / R];
    int j = i % R;
    if (j < r.hot_count) {
        int s = r.hot_slot[j];
        if (s >= 0 && s < hot_total) atomicAdd(&counts[s], 1);
    }
}
} // namespace nc_pair

NCE_API int nce_pair_count_hot(void* state_ptr, int* counts_dev, int hot_total, int n, void* stream) {
    auto s = (hipStream_t)stream;
    auto rc = hipMemsetAsync(counts_dev, 0, (size_t)hot_total * sizeof(int), s);
    if (rc != hipSuccess) return check_hip(rc, "pair_count_hot memset");
    hipLaunchKernelGGL(nc_pair::pair_count_hot_kernel, dim3((n * 10 + 255) / 256), dim3(256), 0, s,
        (const nc_pair::PairState*)state_ptr, counts_dev, hot_total, n);
    return check_hip(hipGetLastError(), "pair_count_hot");
}

} // extern "C"
