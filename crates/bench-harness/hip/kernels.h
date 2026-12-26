#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

static const uint32_t MAX_LAYERS = 28;
static const uint32_t MAX_EXPERTS = 512;
static const uint32_t TOPK_EXPERTS = 10;
static const uint32_t LATENT_DIM = 768;
static const uint32_t INTER_DIM = 4096;
static const uint32_t COLD_PER_LAYER = 2;

static const uint32_t GDP_HEADS = 24;
static const uint32_t GDP_DK = 128;
static const uint32_t GDP_DV = 64;
static const uint32_t GDP_NH = 3;
static const uint32_t GDP_CONV_K = 4;

static const uint32_t MQA_Q_HEADS = 16;
static const uint32_t MQA_HEAD_DIM = 256;
static const uint32_t DSA_IDX_HEADS = 4;
static const uint32_t DSA_IDX_DIM = 128;
static const uint32_t DSA_TOPK = 2048;

typedef struct alignas(64) RoutingTable {
    int16_t expert_to_vram_slot[MAX_LAYERS][MAX_EXPERTS];
    int32_t hot_slots[MAX_LAYERS][TOPK_EXPERTS];
    float   hot_weights[MAX_LAYERS][TOPK_EXPERTS];
    uint32_t hot_count[MAX_LAYERS];
    uint32_t cold_ids[MAX_LAYERS][TOPK_EXPERTS];
    float   cold_weights[MAX_LAYERS][TOPK_EXPERTS];
    uint32_t cold_count[MAX_LAYERS];
} RoutingTable;

typedef struct alignas(64) Mailbox {
    uint32_t req_seq;
    uint32_t req_pad[15];

    uint32_t ack_seq;
    uint32_t ack_pad[15];

    uint32_t layer_id;
    uint32_t cold_count;
    uint32_t cold_ids[TOPK_EXPERTS];
    float    cold_weights[TOPK_EXPERTS];

    uint16_t x_latent[LATENT_DIM];
    uint16_t y_cold[LATENT_DIM];

    uint64_t gpu_stall_cycles[MAX_LAYERS];
    uint64_t gpu_signal_ts[MAX_LAYERS];
    uint64_t gpu_done_ts[MAX_LAYERS];
} Mailbox;

typedef struct DeviceInfo {
    char name[256];
    uint64_t total_global_mem;
    int multi_processor_count;
    int warp_size;
    int l2_cache_size;
    int can_map_host_memory;
    int host_native_atomic_supported;
    int clock_rate_khz;
    int mem_clock_rate_khz;
    int mem_bus_width;
    int wall_clock_rate_khz;
} DeviceInfo;

#ifdef _WIN32
#  ifdef NC_HIP_BUILD_DLL
#    define NC_API __declspec(dllexport)
#  else
#    define NC_API __declspec(dllimport)
#  endif
#else
#  define NC_API
#endif

NC_API int nc_init_device(DeviceInfo* info);
NC_API int nc_alloc_device(uint64_t bytes, void** out_ptr);
NC_API int nc_free_device(void* ptr);
NC_API int nc_alloc_pinned(uint64_t bytes, void** out_ptr);
NC_API int nc_free_pinned(void* ptr);
NC_API int nc_alloc_mapped_mailbox(Mailbox** out_host, Mailbox** out_dev);
NC_API int nc_free_mapped_mailbox(Mailbox* host_ptr);
NC_API int nc_memcpy_h2d(void* dst, const void* src, uint64_t bytes);
NC_API int nc_memcpy_d2h(void* dst, const void* src, uint64_t bytes);
NC_API int nc_memcpy_h2d_async(void* dst, const void* src, uint64_t bytes, void* stream);
NC_API int nc_stream_create(void** out_stream);
NC_API int nc_stream_destroy(void* stream);
NC_API int nc_stream_sync(void* stream);
NC_API int nc_device_sync(void);
NC_API int nc_event_create(void** out_ev);
NC_API int nc_event_destroy(void* ev);
NC_API int nc_event_record(void* ev, void* stream);
NC_API int nc_event_sync(void* ev);
NC_API int nc_event_elapsed_ms(void* start, void* stop, float* out_ms);

// Bench 1: Pure uint4 DRAM read bandwidth ceiling probe
NC_API int nc_launch_dram_bw_probe(
    const uint8_t* buf,
    float* out,
    uint64_t bytes,
    void* stream
);

// Bench 1: Large MXFP4 GEMV roofline kernel (cols must be multiple of 128, <= 4096)
NC_API int nc_launch_mxfp4_gemv_roofline(
    const uint8_t* w_packed,
    const uint8_t* w_scale,
    const float* x,
    float* y,
    int rows,
    int cols,
    void* stream
);

// Bench 2: Single expert w1 (sqrelu clamped) + w2 accumulation
NC_API int nc_launch_expert_w1_sqrelu(
    const uint8_t* w1_packed,
    const uint8_t* w1_scale,
    const float* x,
    float* h,
    int inter_dim,
    int latent_dim,
    void* stream
);

NC_API int nc_launch_expert_w2_accum(
    const uint8_t* w2_packed,
    const uint8_t* w2_scale,
    const float* h,
    float* y_accum,
    float route_weight,
    int latent_dim,
    int inter_dim,
    int zero_first,
    void* stream
);

// Combined hot experts pass on GPU (count hot experts in contiguous arrays)
NC_API int nc_launch_hot_experts_batch(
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
);

// Batched hot experts pass (2 launches per layer instead of 16 -> eliminates WDDM launch overhead!)
NC_API int nc_launch_hot_experts_batched(
    const uint8_t* w1_packed_base,
    const uint8_t* w1_scale_base,
    const uint8_t* w2_packed_base,
    const uint8_t* w2_scale_base,
    const float* x,
    float* h_scratch_batch, // [n_hot, inter_dim]
    float* y_accum,         // [latent_dim]
    float route_weight,
    int n_hot,
    int inter_dim,
    int latent_dim,
    void* stream
);

// Mailbox GPU signal + wait kernels (single-layer launch for pipelined 28-layer stream)
NC_API int nc_launch_mailbox_signal(
    Mailbox* dev_mb,
    const float* x_latent,
    uint32_t seq,
    uint32_t layer_id,
    uint32_t cold_id0,
    uint32_t cold_id1,
    void* stream
);

NC_API int nc_launch_mailbox_wait_add(
    Mailbox* dev_mb,
    float* y_accum,
    uint32_t seq,
    uint32_t layer_id,
    void* stream
);

// Convert float[768] <-> half[768] via GPU helper if needed
NC_API int nc_last_error_str(char* buf, int buf_len);

// Stage 2: Fused GDP decode step (24 heads, dk=128, dv=64, k_conv=4, num_householder=3)
NC_API int nc_launch_gdp_decode_step_fp32(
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
);

NC_API int nc_launch_gdp_decode_step_fp16(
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
);

// Stage 2: Sparse MQA + DSA Indexer (FP8 E4M3 KV + FP8 E4M3 Indexer K)
NC_API int nc_quantize_kv_to_fp8(
    const float* src,
    uint8_t* dst_fp8,
    float* dst_scales,
    int n_tokens,
    int dim,
    void* stream
);

NC_API int nc_launch_dsa_indexer_score_fp8(
    const float* q_idx,
    const float* w_idx,
    const uint8_t* k_idx_fp8,
    const float* k_idx_scales,
    float* out_scores,
    int seq_len,
    void* stream
);

NC_API int nc_launch_dsa_topk_2048(
    const float* scores,
    int32_t* out_indices,
    int seq_len,
    int topk,
    void* stream
);

// Stage 2.5: Multi-block 84-CU DSA histogram top-2048 (scratch = 264 * u32 bytes)
NC_API int nc_launch_dsa_topk_2048_multiblock(
    const float* scores,
    int32_t* out_indices,
    uint32_t* scratch,
    int seq_len,
    int topk,
    void* stream
);

NC_API int nc_stream_query(void* stream);

NC_API int nc_launch_sparse_mqa_attn_fp8(
    const float* q_attn,
    const uint8_t* k_cache_fp8,
    const float* k_scales,
    const uint8_t* v_cache_fp8,
    const float* v_scales,
    const int32_t* topk_indices,
    float* out,
    int n_selected,
    void* stream
);

NC_API int nc_launch_sparse_mqa_attn_fp32_ref(
    const float* q_attn,
    const float* k_cache,
    const float* v_cache,
    const int32_t* topk_indices,
    float* out,
    int n_selected,
    void* stream
);

// Stage 2: Indirection-table Shortcut MoE routing + dispatch + fixed grid.y=10 hot batch
NC_API int nc_launch_shortcut_route_and_dispatch(
    RoutingTable* rt,
    Mailbox* dev_mb,
    const float* router_scores,
    const float* router_sigmoid,
    const float* x_latent,
    uint32_t seq,
    uint32_t layer_id,
    void* stream
);

NC_API int nc_launch_indirected_hot_experts(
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
);

// Stage 2.6: 16-Q-head shared-KV fused FlashDecoding MQA (split_k = 32)
// partials buffer: split_k * 16 * (2 + 256) floats = 528,384 bytes
static const uint32_t MQA_SPLIT_K = 32;
NC_API int nc_launch_sparse_mqa_fused16_fp8(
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
);

// Stage 2.6: Fused 2-pass DSA histogram top-2048 (score+hist -> scan+compact)
// scratch layout: 264 * uint32_t
NC_API int nc_launch_dsa_score_and_topk_fused(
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
);

// Stage 2.6: Fused indirected hot w2 + mailbox wait-and-add (eliminates 28 wait launches!)
NC_API int nc_launch_indirected_hot_w1_only(
    const RoutingTable* rt,
    uint32_t layer_id,
    const uint8_t* w1_packed_base,
    const uint8_t* w1_scale_base,
    const float* x,
    float* h_scratch_batch,
    int inter_dim,
    int latent_dim,
    void* stream
);

NC_API int nc_launch_indirected_hot_w2_wait_add(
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
);

// Stage 2.6: Persistent 42-WGP grid-barrier super-kernel for 44-layer dense+GDP+MoE collapse
NC_API int nc_launch_dense_gdp_fused(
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
);

NC_API int nc_launch_gdp_only_12_super(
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
);

// Stage 2: HIP Graph Capture & Launch helpers
NC_API int nc_stream_begin_capture(void* stream);
NC_API int nc_stream_end_capture(void* stream, void** out_graph);
NC_API int nc_graph_instantiate(void* graph, void** out_exec);
NC_API int nc_graph_launch(void* exec, void* stream);
NC_API int nc_graph_exec_destroy(void* exec);
NC_API int nc_graph_destroy(void* graph);

#ifdef __cplusplus
}
#endif
