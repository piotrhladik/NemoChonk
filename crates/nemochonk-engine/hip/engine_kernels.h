#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef _WIN32
#  ifdef NC_ENG_BUILD_DLL
#    define NCE_API __declspec(dllexport)
#  else
#    define NCE_API __declspec(dllimport)
#  endif
#else
#  define NCE_API
#endif

NCE_API int nce_init_device(char* name_buf, int name_len, uint64_t* total_mem, int* wall_clk_khz);
NCE_API int nce_mem_get_info(uint64_t* free_mem, uint64_t* total_mem);
NCE_API int nce_gpu_arch(char* buf, int buf_len);
NCE_API int nce_alloc_device(uint64_t bytes, void** out_ptr);
NCE_API int nce_free_device(void* ptr);
NCE_API int nce_memset_zero(void* ptr, uint64_t bytes, void* stream);
NCE_API int nce_memcpy_h2d(void* dst, const void* src, uint64_t bytes);
NCE_API int nce_memcpy_h2d_async(void* dst, const void* src, uint64_t bytes, void* stream);
NCE_API int nce_memcpy_d2h(void* dst, const void* src, uint64_t bytes);
NCE_API int nce_stream_create(void** out_stream);
NCE_API int nce_stream_destroy(void* stream);
NCE_API int nce_stream_sync(void* stream);
NCE_API int nce_last_error(char* buf, int buf_len);

NCE_API int nce_alloc_mapped_buf(uint64_t bytes, void** out_host, void** out_dev);
NCE_API int nce_free_mapped_buf(void* host_ptr);

// Exact glue kernels for NemoChonk-Nano-95B-A7B forward pass
NCE_API int nce_embed_lookup_mxfp4(
    const uint8_t* w_packed,
    const uint8_t* w_scale,
    uint32_t token_id,
    int dim,
    float* r0,
    float* r1,
    float* r2,
    void* stream
);

NCE_API int nce_wide_read_rmsnorm(
    const float* r0,
    const float* r1,
    const float* r2,
    const float* read_logit,
    const float* norm_w,
    float eps,
    int dim,
    float* out_x,
    void* stream
);

NCE_API int nce_wide_read_layernorm(
    const float* x_in,
    const float* ln_w,
    const float* ln_b,
    float eps,
    int dim,
    float* out_x,
    void* stream
);

NCE_API int nce_wide_read_only(
    const float* r0,
    const float* r1,
    const float* r2,
    const float* read_logit,
    int dim,
    float* out_x,
    void* stream
);

NCE_API int nce_rmsnorm_inplace(
    float* x,
    const float* norm_w,
    float eps,
    int dim,
    void* stream
);

NCE_API int nce_wide_write(
    float* r0,
    float* r1,
    float* r2,
    const float* u,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    int dim,
    void* stream
);

NCE_API int nce_add_inplace(
    float* dst,
    const float* src,
    int n,
    void* stream
);

NCE_API int nce_scale_inplace(
    float* dst,
    float scale,
    int n,
    void* stream
);

NCE_API int nce_mxfp4_gemv_indexed(
    const uint8_t* w_packed,
    const uint8_t* w_scale,
    const float* x,
    const int32_t* vocab_idx,
    float* y_short,
    int n_idx,
    int cols,
    void* stream
);

NCE_API int nce_mxfp4_gemv(
    const uint8_t* w_packed,
    const uint8_t* w_scale,
    const float* x,
    float* y,
    int rows,
    int cols,
    int apply_sqrelu,
    int accum,
    void* stream
);

NCE_API int nce_q8_0_gemv(
    const uint8_t* w_q8,
    const float* x,
    float* y,
    int rows,
    int cols,
    int accum,
    void* stream
);

NCE_API int nce_gdp_decode_step_fp32(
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
    float* y_out, const void* const* hot,
    void* stream
);

NCE_API int nce_kv_append_fp8(
    const float* src,
    uint8_t* cache_fp8,
    float* cache_scales,
    int pos,
    int dim,
    void* stream
);

NCE_API int nce_write_seq_indices(
    int32_t* idx_out,
    int n,
    void* stream
);

NCE_API int nce_dsa_indexer_score_fp8(
    const float* q_idx,
    const float* w_idx,
    const uint8_t* k_idx_fp8,
    const float* k_idx_scales,
    float* out_scores, uint32_t* scratch,
    int seq_len,
    void* stream
);

NCE_API int nce_dsa_topk_2048_multiblock(
    const float* scores,
    int32_t* out_indices,
    uint32_t* scratch,
    int seq_len,
    int topk,
    void* stream
);

NCE_API int nce_sparse_mqa_fused16_fp8(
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

NCE_API int nce_router_topk10_cpu_dispatch(
    const float* gate_logits,
    const float* router_biases,
    const int16_t* expert_to_slot,
    const float* z_latent,
    void* mb_dev,
    uint32_t layer_id,
    uint32_t seq,
    int32_t* out_hot_slots,
    float* out_hot_weights,
    uint32_t* out_hot_count,
    void* stream
);

NCE_API int nce_gdp_inputs(const uint8_t* const*,const uint8_t* const*,float* const*,const float*,int,void*);
NCE_API int nce_layout_inplace(uint8_t*,uint8_t*,uint8_t*,uint8_t*,int,int,int,void*);
NCE_API int nce_layout(const uint8_t*, const uint8_t*, uint8_t*, uint8_t*, int, int, void*);
NCE_API int nce_hot_experts_mxfp4_run(
    const uint8_t* w1_p_base,
    const uint8_t* w1_s_base,
    const uint8_t* w2_p_base,
    const uint8_t* w2_s_base,
    const int32_t* hot_slots,
    const float* hot_weights,
    const uint32_t* hot_count,
    const float* z_latent,
    float* h_batch,
    float* y_accum, void* workspace, void* mailbox, uint32_t seq, int phase,
    void* stream
);

NCE_API int nce_argmax_f32(
    const float* logits,
    int n,
    int32_t* out_idx,
    float* out_val,
    void* stream
);

// Async zero-bubble mailbox wait + add & graph-capturable dynamic-pos wrappers
NCE_API int nce_wait_mailbox_and_add_cold(
    void* mb_dev,
    uint32_t expected_seq,
    float* y_hot,
    void* stream
);
NCE_API int nce_embed_lookup_mxfp4_dev(
    const uint8_t* w_packed,
    const uint8_t* w_scale,
    const uint32_t* d_token_id,
    int dim,
    float* r0,
    float* r1,
    float* r2,
    void* stream
);
NCE_API int nce_kv_append_fp8_dev(
    const float* src,
    uint8_t* cache_fp8,
    float* cache_scales,
    const int32_t* d_pos,
    int dim,
    void* stream
);
NCE_API void nce_capture_width(int width);
NCE_API int nce_dsa_dynamic(const float* q, const float* w, const uint8_t* k, const float* scales,
    float* scores, uint32_t* scratch, int32_t* out, const int32_t* length, int capacity, void* stream);
NCE_API int nce_write_seq_indices_dev(
    int32_t* idx_out,
    const int32_t* d_pos,
    void* stream
);
NCE_API int nce_sparse_mqa_fused16_fp8_dev(
    const float* q_attn,
    const uint8_t* k_cache_fp8,
    const float* k_scales,
    const uint8_t* v_cache_fp8,
    const float* v_scales,
    const int32_t* topk_indices,
    float* split_partials,
    float* out,
    const int32_t* d_pos,
    void* stream
);
NCE_API int nce_stream_query(void* stream);
NCE_API int nce_stream_begin_capture(void* stream);
NCE_API int nce_stream_end_capture(void* stream, void** out_graph);
NCE_API int nce_graph_instantiate(void* graph, void** out_exec);
NCE_API int nce_graph_launch(void* graph_exec, void* stream);
NCE_API int nce_graph_destroy(void* graph, void* graph_exec);

#ifdef __cplusplus
}
#endif
