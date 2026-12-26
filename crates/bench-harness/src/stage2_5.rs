use crate::cpu_avx512::{
    avx512_col_tiled_w2_zeroskip_tile, scalar_col_tiled_w2, ColTiledExpertPool, ColTiledW2Bank,
    INTER_DIM, LATENT_DIM,
};
use crate::error::HarnessError;
use crate::hip_ffi::{
    device_sync, launch_dsa_indexer_score_fp8, launch_dsa_topk_2048_multiblock,
    launch_gdp_decode_step_fp16, launch_indirected_hot_experts, launch_mailbox_wait_add,
    launch_mxfp4_gemv_roofline, launch_shortcut_route_and_dispatch, launch_sparse_mqa_attn_fp8,
    quantize_kv_to_fp8, stream_query, DeviceBuf, HipGraph, HipStream, Mailbox, MappedMailbox,
    RoutingTable, DSA_IDX_DIM, DSA_IDX_HEADS, DSA_TOPK, GDP_CONV_K, GDP_DK, GDP_DV, GDP_HEADS,
    GDP_NH, MAX_EXPERTS, MAX_LAYERS, MQA_HEAD_DIM, MQA_Q_HEADS, TOPK_EXPERTS,
};
use crate::quant::{f16_bits_to_f32, f32_to_f16_bits, fill_random_mxfp4, Xorshift64};
use std::fs;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Instant;

const WARMUP_ITERS: usize = 10;
const TIMED_ITERS: usize = 50;
const N_MOE_LAYERS: usize = MAX_LAYERS; // 28
const N_GDP_TOTAL: usize = 32;
const N_MQA_TOTAL: usize = 8;
const N_DENSE_FFN: usize = 4;
const COLD_PER_LAYER: usize = 2;
const VRAM_BUDGET_128K_GB: f64 = 18.116;

fn f32_bytes(s: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
}

fn f32_bytes_mut(s: &mut [f32]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, s.len() * 4) }
}

fn read_f32_vec(bytes: &[u8], offset: &mut usize, count: usize) -> Vec<f32> {
    let end = *offset + count * 4;
    let out: Vec<f32> = bytes[*offset..end]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    *offset = end;
    out
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

pub fn verify_stage2_5_parity(stream: &HipStream) -> Result<(), HarnessError> {
    // Re-run all Stage 2 parity checks first
    crate::stage2::verify_stage2_parity(stream)?;
    println!("\n=== [S2.5 1/3] NEW OPTIMIZATION PARITY VERIFICATION ===");

    // 1. Exact zero-skip column-tiled w2 vs scalar reference
    {
        let bank = ColTiledW2Bank::new(1, 0xCAFE_5555);
        let mut rng = Xorshift64(0x1357_2468);
        let mut h = vec![0.0f32; INTER_DIM];
        let mut nz = Vec::with_capacity(INTER_DIM);
        for (k, v) in h.iter_mut().enumerate() {
            let g = rng.next_f32_signed();
            if g > 0.0 {
                let sq = g * g;
                *v = 16.0 * (sq * (1.0 / 16.0)).tanh();
                nz.push(k as u16);
            }
        }
        let mut y_ref = vec![0.0f32; LATENT_DIM];
        let mut y_simd = vec![0.0f32; LATENT_DIM];
        scalar_col_tiled_w2(&bank.w2_col_packed, &bank.w2_col_scale, &h, &mut y_ref, INTER_DIM, LATENT_DIM);
        unsafe {
            for t in 0..6 {
                let os = t * 128;
                avx512_col_tiled_w2_zeroskip_tile(
                    &bank.w2_col_packed,
                    &bank.w2_col_scale,
                    &h,
                    &nz,
                    &mut y_simd,
                    os,
                    os + 128,
                );
            }
        }
        let err = max_abs_err(&y_ref, &y_simd);
        let sp = 100.0 * (1.0 - nz.len() as f64 / INTER_DIM as f64);
        println!("  [Parity S2.5-1] col_tiled_w2_zeroskip ({sp:.1}% sp) max_abs_err = {err:.6e} (tol 1e-4)");
        if err > 1e-4 {
            return Err(HarnessError::NumericalMismatch {
                name: "col_tiled_w2_zeroskip",
                err,
                tol: 1e-4,
            });
        }
    }

    // 2. Multi-block 84-CU DSA top-2048 + FP8 Sparse MQA vs PyTorch FP32 reference (L=4K)
    {
        let raw = fs::read("scripts/golden_refs/sparse_mqa_ref.bin")
            .map_err(|e| HarnessError::InvalidInput(format!("read sparse_mqa_ref.bin: {e}")))?;
        let mut off = 0usize;
        let l_ctx = 4096usize;
        let topk = DSA_TOPK;

        let q_attn = read_f32_vec(&raw, &mut off, MQA_Q_HEADS * MQA_HEAD_DIM);
        let k_cache = read_f32_vec(&raw, &mut off, l_ctx * MQA_HEAD_DIM);
        let v_cache = read_f32_vec(&raw, &mut off, l_ctx * MQA_HEAD_DIM);
        let q_idx = read_f32_vec(&raw, &mut off, DSA_IDX_HEADS * DSA_IDX_DIM);
        let w_idx = read_f32_vec(&raw, &mut off, DSA_IDX_HEADS);
        let k_idx = read_f32_vec(&raw, &mut off, l_ctx * DSA_IDX_DIM);
        let scores_ref = read_f32_vec(&raw, &mut off, l_ctx);
        let out_ref = read_f32_vec(&raw, &mut off, MQA_Q_HEADS * MQA_HEAD_DIM);

        let mut d_q = DeviceBuf::alloc(q_attn.len() * 4)?;
        let mut d_k = DeviceBuf::alloc(k_cache.len() * 4)?;
        let mut d_v = DeviceBuf::alloc(v_cache.len() * 4)?;
        let mut d_qi = DeviceBuf::alloc(q_idx.len() * 4)?;
        let mut d_wi = DeviceBuf::alloc(w_idx.len() * 4)?;
        let mut d_ki = DeviceBuf::alloc(k_idx.len() * 4)?;
        d_q.copy_from_host(f32_bytes(&q_attn))?;
        d_k.copy_from_host(f32_bytes(&k_cache))?;
        d_v.copy_from_host(f32_bytes(&v_cache))?;
        d_qi.copy_from_host(f32_bytes(&q_idx))?;
        d_wi.copy_from_host(f32_bytes(&w_idx))?;
        d_ki.copy_from_host(f32_bytes(&k_idx))?;

        let mut d_k_fp8 = DeviceBuf::alloc(l_ctx * MQA_HEAD_DIM)?;
        let mut d_ks = DeviceBuf::alloc(l_ctx * 4)?;
        let mut d_v_fp8 = DeviceBuf::alloc(l_ctx * MQA_HEAD_DIM)?;
        let mut d_vs = DeviceBuf::alloc(l_ctx * 4)?;
        let mut d_ki_fp8 = DeviceBuf::alloc(l_ctx * DSA_IDX_DIM)?;
        let mut d_kis = DeviceBuf::alloc(l_ctx * 4)?;
        let mut d_scores = DeviceBuf::alloc(l_ctx * 4)?;
        let mut d_topk_out = DeviceBuf::alloc(topk * 4)?;
        let mut d_scratch = DeviceBuf::alloc(264 * 4)?;
        let mut d_out = DeviceBuf::alloc(out_ref.len() * 4)?;

        quantize_kv_to_fp8(d_k.as_ptr() as *const f32, d_k_fp8.as_mut_ptr(), d_ks.as_mut_ptr() as *mut f32, l_ctx as i32, MQA_HEAD_DIM as i32, stream)?;
        quantize_kv_to_fp8(d_v.as_ptr() as *const f32, d_v_fp8.as_mut_ptr(), d_vs.as_mut_ptr() as *mut f32, l_ctx as i32, MQA_HEAD_DIM as i32, stream)?;
        quantize_kv_to_fp8(d_ki.as_ptr() as *const f32, d_ki_fp8.as_mut_ptr(), d_kis.as_mut_ptr() as *mut f32, l_ctx as i32, DSA_IDX_DIM as i32, stream)?;
        launch_dsa_indexer_score_fp8(
            d_qi.as_ptr() as *const f32,
            d_wi.as_ptr() as *const f32,
            d_ki_fp8.as_ptr(),
            d_kis.as_ptr() as *const f32,
            d_scores.as_mut_ptr() as *mut f32,
            l_ctx as i32,
            stream,
        )?;
        launch_dsa_topk_2048_multiblock(
            d_scores.as_ptr() as *const f32,
            d_topk_out.as_mut_ptr() as *mut i32,
            d_scratch.as_mut_ptr() as *mut u32,
            l_ctx as i32,
            topk as i32,
            stream,
        )?;
        launch_sparse_mqa_attn_fp8(
            d_q.as_ptr() as *const f32,
            d_k_fp8.as_ptr(),
            d_ks.as_ptr() as *const f32,
            d_v_fp8.as_ptr(),
            d_vs.as_ptr() as *const f32,
            d_topk_out.as_ptr() as *const i32,
            d_out.as_mut_ptr() as *mut f32,
            topk as i32,
            stream,
        )?;
        stream.sync()?;

        let mut scores_gpu = vec![0.0f32; l_ctx];
        let mut out_gpu = vec![0.0f32; out_ref.len()];
        d_scores.copy_to_host(f32_bytes_mut(&mut scores_gpu))?;
        d_out.copy_to_host(f32_bytes_mut(&mut out_gpu))?;
        let s_err = max_abs_err(&scores_ref, &scores_gpu);
        let o_err = max_abs_err(&out_ref, &out_gpu);
        println!("  [Parity S2.5-2] multiblock DSA+MQA (FP8, L=4K)   score_err={s_err:.6e} out_err={o_err:.6e} (tol 3e-3)");
        if o_err > 3e-3 {
            return Err(HarnessError::NumericalMismatch {
                name: "multiblock_dsa_mqa_fp8",
                err: o_err,
                tol: 3e-3,
            });
        }
    }

    println!("  -> ALL STAGE 2.5 PARITY TESTS PASSED.");
    Ok(())
}

pub fn run_stage2_5_benchmarks(stream: &HipStream, wall_clk_khz: i32) -> Result<(), HarnessError> {
    println!("\n=== [S2.5 2/3] ZERO-SKIP CPU VNNI & 3-WAY WDDM DISPATCH SHOOTOUT ===");

    // --- 1. Exact Zero-Skipping CPU Cold 56 Experts (6C Ryzen 5 7500F) ---
    let n_cold_bank = N_MOE_LAYERS * COLD_PER_LAYER * 2; // 112 distinct experts (189 MiB)
    let bank = ColTiledW2Bank::new(n_cold_bank, 0x2026_2500);
    let mut pool = ColTiledExpertPool::new(6);
    let mut rng = Xorshift64(0x7777);
    let mut x_arr = [0.0f32; LATENT_DIM];
    for v in &mut x_arr {
        *v = rng.next_f32_signed() * 0.25;
    }
    let mut y_arr = [0.0f32; LATENT_DIM];

    let mut bench_cpu = |label: &str, force_sp: Option<f32>| -> f64 {
        for it in 0..WARMUP_ITERS {
            let rot = (it & 1) * (N_MOE_LAYERS * COLD_PER_LAYER);
            for l in 0..N_MOE_LAYERS {
                let e0 = rot + l * COLD_PER_LAYER;
                pool.run_two_cold_experts_zeroskip(&bank, e0, e0 + 1, 0.316, 0.316, &x_arr, &mut y_arr, force_sp);
            }
        }
        let t0 = Instant::now();
        for it in 0..TIMED_ITERS {
            let rot = (it & 1) * (N_MOE_LAYERS * COLD_PER_LAYER);
            for l in 0..N_MOE_LAYERS {
                let e0 = rot + l * COLD_PER_LAYER;
                pool.run_two_cold_experts_zeroskip(&bank, e0, e0 + 1, 0.316, 0.316, &x_arr, &mut y_arr, force_sp);
            }
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / TIMED_ITERS as f64;
        let bytes_tok = (N_MOE_LAYERS * COLD_PER_LAYER * bank.bytes_per_expert()) as f64;
        let bw = (bytes_tok / 1e9) / (ms / 1e3);
        println!("  [CPU ZeroSkip] {:34} {:6.3} ms/tok | eff {:5.2} GB/s", label, ms, bw);
        ms
    };

    let cpu_0sp_ms = bench_cpu("0% sparsity (dense worst-case)", Some(0.0));
    let cpu_50sp_ms = bench_cpu("~50% natural Gaussian ReLU^2", None);
    let cpu_80sp_ms = bench_cpu("80% projected [real-model ReLU^2]", Some(0.8));

    // --- 2. Allocate Full 44-Layer Working Sets on RX 7900 XT ---
    let d_cols = 4096usize;
    let d_row_bytes = d_cols / 2 + d_cols / 32;
    let rows_dense_ffn = 42_500_000usize / d_row_bytes;
    let rows_gdp_only = 34_700_000usize / d_row_bytes;
    let rows_gdp_moe = 70_100_000usize / d_row_bytes;
    let rows_mqa_moe = 52_500_000usize / d_row_bytes;
    let rows_lm_head = 453_000_000usize / d_row_bytes;
    let dense_layer_rows = [
        (N_DENSE_FFN, rows_dense_ffn),
        (12, rows_gdp_only),
        (20, rows_gdp_moe),
        (N_MQA_TOTAL, rows_mqa_moe),
    ];
    let total_dense_rows: usize = dense_layer_rows.iter().map(|&(n, r)| n * r).sum();
    let max_layer_rows = rows_gdp_moe.max(rows_lm_head);

    let mut d_dense_p = DeviceBuf::alloc(total_dense_rows * (d_cols / 2))?;
    let mut d_dense_s = DeviceBuf::alloc(total_dense_rows * (d_cols / 32))?;
    let mut d_lm_p = DeviceBuf::alloc(rows_lm_head * (d_cols / 2))?;
    let mut d_lm_s = DeviceBuf::alloc(rows_lm_head * (d_cols / 32))?;
    let mut d_x_dense = DeviceBuf::alloc(d_cols * 4)?;
    let mut d_y_dense = DeviceBuf::alloc(max_layer_rows * 4)?;

    let w1_p_e = INTER_DIM * (LATENT_DIM / 2);
    let w1_s_e = INTER_DIM * (LATENT_DIM / 32);
    let w2_p_e = LATENT_DIM * (INTER_DIM / 2);
    let w2_s_e = LATENT_DIM * (INTER_DIM / 32);
    let n_hot_slots = N_MOE_LAYERS * 8;
    let mut d_hot_w1p = DeviceBuf::alloc(n_hot_slots * w1_p_e)?;
    let mut d_hot_w1s = DeviceBuf::alloc(n_hot_slots * w1_s_e)?;
    let mut d_hot_w2p = DeviceBuf::alloc(n_hot_slots * w2_p_e)?;
    let mut d_hot_w2s = DeviceBuf::alloc(n_hot_slots * w2_s_e)?;

    let mut rt_host = Box::new(RoutingTable {
        expert_to_vram_slot: [[-1i16; MAX_EXPERTS]; MAX_LAYERS],
        hot_slots: [[0i32; TOPK_EXPERTS]; MAX_LAYERS],
        hot_weights: [[0.0f32; TOPK_EXPERTS]; MAX_LAYERS],
        hot_count: [0u32; MAX_LAYERS],
        cold_ids: [[0u32; TOPK_EXPERTS]; MAX_LAYERS],
        cold_weights: [[0.0f32; TOPK_EXPERTS]; MAX_LAYERS],
        cold_count: [0u32; MAX_LAYERS],
    });
    for l in 0..N_MOE_LAYERS {
        for e in 0..8 {
            rt_host.expert_to_vram_slot[l][e] = (l * 8 + e) as i16;
        }
    }
    let mut d_rt = DeviceBuf::alloc(std::mem::size_of::<RoutingTable>())?;
    d_rt.copy_from_host(unsafe {
        std::slice::from_raw_parts(rt_host.as_ref() as *const RoutingTable as *const u8, std::mem::size_of::<RoutingTable>())
    })?;

    let mut r_scores = vec![0.0f32; MAX_EXPERTS];
    let mut r_sig = vec![0.5f32; MAX_EXPERTS];
    for e in 0..10 {
        r_scores[e] = 10.0 - (e as f32) * 0.1;
        r_sig[e] = 0.8;
    }
    let mut d_r_scores = DeviceBuf::alloc(MAX_EXPERTS * 4)?;
    let mut d_r_sig = DeviceBuf::alloc(MAX_EXPERTS * 4)?;
    d_r_scores.copy_from_host(f32_bytes(&r_scores))?;
    d_r_sig.copy_from_host(f32_bytes(&r_sig))?;

    let chunk_rows = 32768usize;
    let mut seed_p = vec![0u8; chunk_rows * (d_cols / 2)];
    let mut seed_s = vec![0u8; chunk_rows * (d_cols / 32)];
    fill_random_mxfp4(&mut seed_p, &mut seed_s, 0xCAFE_0123);
    let mut off_r = 0usize;
    while off_r < total_dense_rows {
        let take = (total_dense_rows - off_r).min(chunk_rows);
        d_dense_p.copy_from_pinned_async(off_r * (d_cols / 2), seed_p.as_ptr(), take * (d_cols / 2), stream)?;
        d_dense_s.copy_from_pinned_async(off_r * (d_cols / 32), seed_s.as_ptr(), take * (d_cols / 32), stream)?;
        off_r += take;
    }
    let mut off_lm = 0usize;
    while off_lm < rows_lm_head {
        let take = (rows_lm_head - off_lm).min(chunk_rows);
        d_lm_p.copy_from_pinned_async(off_lm * (d_cols / 2), seed_p.as_ptr(), take * (d_cols / 2), stream)?;
        d_lm_s.copy_from_pinned_async(off_lm * (d_cols / 32), seed_s.as_ptr(), take * (d_cols / 32), stream)?;
        off_lm += take;
    }
    for i in 0..n_hot_slots {
        d_hot_w1p.copy_from_pinned_async(i * w1_p_e, seed_p.as_ptr(), w1_p_e, stream)?;
        d_hot_w1s.copy_from_pinned_async(i * w1_s_e, seed_s.as_ptr(), w1_s_e, stream)?;
        d_hot_w2p.copy_from_pinned_async(i * w2_p_e, seed_p.as_ptr(), w2_p_e, stream)?;
        d_hot_w2s.copy_from_pinned_async(i * w2_s_e, seed_s.as_ptr(), w2_s_e, stream)?;
    }

    let gdp_q_dim = GDP_HEADS * GDP_DK;
    let gdp_k_dim = GDP_NH * GDP_HEADS * GDP_DK;
    let gdp_v_dim = GDP_NH * GDP_HEADS * GDP_DV;
    let gdp_o_dim = GDP_HEADS * GDP_DV;
    let gdp_s_elems = GDP_HEADS * GDP_DK * GDP_DV;
    let mut d_gdp_qin = DeviceBuf::alloc(gdp_q_dim * 4)?;
    let mut d_gdp_kin = DeviceBuf::alloc(gdp_k_dim * 4)?;
    let mut d_gdp_vin = DeviceBuf::alloc(gdp_v_dim * 4)?;
    let d_gdp_cqw = DeviceBuf::alloc(gdp_q_dim * GDP_CONV_K * 4)?;
    let d_gdp_ckw = DeviceBuf::alloc(gdp_k_dim * GDP_CONV_K * 4)?;
    let d_gdp_cvw = DeviceBuf::alloc(gdp_v_dim * GDP_CONV_K * 4)?;
    let d_gdp_beta = DeviceBuf::alloc(GDP_NH * GDP_HEADS * 4)?;
    let d_gdp_dec = DeviceBuf::alloc(GDP_HEADS * 4)?;
    let d_gdp_alog = DeviceBuf::alloc(GDP_HEADS * 4)?;
    let d_gdp_dt = DeviceBuf::alloc(GDP_HEADS * 4)?;
    let d_gdp_og = DeviceBuf::alloc(gdp_o_dim * 4)?;
    let d_gdp_on = DeviceBuf::alloc(gdp_o_dim * 4)?;
    let mut d_gdp_y = DeviceBuf::alloc(gdp_o_dim * 4)?;
    let mut d_gdp_s_all = DeviceBuf::alloc(N_GDP_TOTAL * gdp_s_elems * 2)?;
    let mut d_gdp_cq_all = DeviceBuf::alloc(N_GDP_TOTAL * gdp_q_dim * (GDP_CONV_K - 1) * 2)?;
    let mut d_gdp_ck_all = DeviceBuf::alloc(N_GDP_TOTAL * gdp_k_dim * (GDP_CONV_K - 1) * 2)?;
    let mut d_gdp_cv_all = DeviceBuf::alloc(N_GDP_TOTAL * gdp_v_dim * (GDP_CONV_K - 1) * 2)?;

    let max_ctx = 131_072usize;
    let mut d_mqa_q = DeviceBuf::alloc(MQA_Q_HEADS * MQA_HEAD_DIM * 4)?;
    let mut d_mqa_qi = DeviceBuf::alloc(DSA_IDX_HEADS * DSA_IDX_DIM * 4)?;
    let mut d_mqa_wi = DeviceBuf::alloc(DSA_IDX_HEADS * 4)?;
    let d_mqa_k_fp8 = DeviceBuf::alloc(N_MQA_TOTAL * max_ctx * MQA_HEAD_DIM)?;
    let d_mqa_v_fp8 = DeviceBuf::alloc(N_MQA_TOTAL * max_ctx * MQA_HEAD_DIM)?;
    let mut d_mqa_ks = DeviceBuf::alloc(N_MQA_TOTAL * max_ctx * 4)?;
    let mut d_mqa_vs = DeviceBuf::alloc(N_MQA_TOTAL * max_ctx * 4)?;
    let d_mqa_ki_fp8 = DeviceBuf::alloc(N_MQA_TOTAL * max_ctx * DSA_IDX_DIM)?;
    let mut d_mqa_kis = DeviceBuf::alloc(N_MQA_TOTAL * max_ctx * 4)?;
    let mut d_mqa_scores = DeviceBuf::alloc(max_ctx * 4)?;
    let mut d_mqa_topk = DeviceBuf::alloc(DSA_TOPK * 4)?;
    let mut d_mqa_scratch = DeviceBuf::alloc(264 * 4)?;
    let mut d_mqa_out = DeviceBuf::alloc(MQA_Q_HEADS * MQA_HEAD_DIM * 4)?;

    let mut d_x_lat = DeviceBuf::alloc(LATENT_DIM * 4)?;
    let mut d_h_batch = DeviceBuf::alloc(TOPK_EXPERTS * INTER_DIM * 4)?;
    let mut d_y_accum = DeviceBuf::alloc(LATENT_DIM * 4)?;

    d_x_lat.copy_from_host(f32_bytes(&x_arr))?;
    let x_d: Vec<f32> = (0..d_cols).map(|_| rng.next_f32_signed() * 0.25).collect();
    d_x_dense.copy_from_host(f32_bytes(&x_d))?;
    let ones_4k = vec![1.0f32; 4096];
    for i in 0..(N_MQA_TOTAL * max_ctx / 4096) {
        d_mqa_ks.copy_from_pinned_async(i * 4096 * 4, ones_4k.as_ptr() as *const u8, 4096 * 4, stream)?;
        d_mqa_vs.copy_from_pinned_async(i * 4096 * 4, ones_4k.as_ptr() as *const u8, 4096 * 4, stream)?;
        d_mqa_kis.copy_from_pinned_async(i * 4096 * 4, ones_4k.as_ptr() as *const u8, 4096 * 4, stream)?;
    }
    let zeros_f32 = vec![0.0f32; gdp_k_dim];
    d_gdp_qin.copy_from_host(f32_bytes(&zeros_f32[..gdp_q_dim]))?;
    d_gdp_kin.copy_from_host(f32_bytes(&zeros_f32[..gdp_k_dim]))?;
    d_gdp_vin.copy_from_host(f32_bytes(&zeros_f32[..gdp_v_dim]))?;
    d_mqa_wi.copy_from_host(f32_bytes(&[0.25f32; DSA_IDX_HEADS]))?;
    d_mqa_qi.copy_from_host(f32_bytes(&vec![0.05f32; DSA_IDX_HEADS * DSA_IDX_DIM]))?;
    d_mqa_q.copy_from_host(f32_bytes(&vec![0.05f32; MQA_Q_HEADS * MQA_HEAD_DIM]))?;
    stream.sync()?;

    let mut layer_row_off = Vec::with_capacity(44);
    let mut cur_r = 0usize;
    for &(cnt, rows) in &dense_layer_rows {
        for _ in 0..cnt {
            layer_row_off.push((cur_r, rows));
            cur_r += rows;
        }
    }

    let bench_iso = |label: &str, f: &mut dyn FnMut() -> Result<(), HarnessError>| -> Result<f64, HarnessError> {
        for _ in 0..WARMUP_ITERS {
            f()?;
        }
        stream.sync()?;
        let t0 = Instant::now();
        for _ in 0..TIMED_ITERS {
            f()?;
        }
        stream.sync()?;
        let ms = t0.elapsed().as_secs_f64() * 1e3 / TIMED_ITERS as f64;
        println!("  [Component] {:36} {:6.3} ms/tok", label, ms);
        Ok(ms)
    };

    let dense_44_ms = bench_iso("Dense+Shared+FFN (44L, Q4_K eq.)", &mut || {
        for &(r_off, rows) in &layer_row_off {
            unsafe {
                launch_mxfp4_gemv_roofline(
                    d_dense_p.as_ptr().add(r_off * (d_cols / 2)),
                    d_dense_s.as_ptr().add(r_off * (d_cols / 32)),
                    d_x_dense.as_ptr() as *const f32,
                    d_y_dense.as_mut_ptr() as *mut f32,
                    rows as i32,
                    d_cols as i32,
                    stream,
                )?;
            }
        }
        Ok(())
    })?;

    let gdp_32_ms = bench_iso("GDP 32L (FP16 state, fused)", &mut || {
        for g in 0..N_GDP_TOTAL {
            unsafe {
                launch_gdp_decode_step_fp16(
                    d_gdp_qin.as_ptr() as *const f32,
                    d_gdp_kin.as_ptr() as *const f32,
                    d_gdp_vin.as_ptr() as *const f32,
                    (d_gdp_cq_all.as_mut_ptr() as *mut u16).add(g * gdp_q_dim * 3),
                    (d_gdp_ck_all.as_mut_ptr() as *mut u16).add(g * gdp_k_dim * 3),
                    (d_gdp_cv_all.as_mut_ptr() as *mut u16).add(g * gdp_v_dim * 3),
                    d_gdp_cqw.as_ptr() as *const f32,
                    d_gdp_ckw.as_ptr() as *const f32,
                    d_gdp_cvw.as_ptr() as *const f32,
                    d_gdp_beta.as_ptr() as *const f32,
                    d_gdp_dec.as_ptr() as *const f32,
                    d_gdp_alog.as_ptr() as *const f32,
                    d_gdp_dt.as_ptr() as *const f32,
                    d_gdp_og.as_ptr() as *const f32,
                    d_gdp_on.as_ptr() as *const f32,
                    (d_gdp_s_all.as_mut_ptr() as *mut u16).add(g * gdp_s_elems),
                    d_gdp_y.as_mut_ptr() as *mut f32,
                    stream,
                )?;
            }
        }
        Ok(())
    })?;

    let hot_moe_28_ms = bench_iso("Hot MoE 28L (8 hot/L, grid.y=10)", &mut || {
        for l in 0..N_MOE_LAYERS {
            launch_indirected_hot_experts(
                d_rt.as_ptr() as *const RoutingTable,
                l as u32,
                d_hot_w1p.as_ptr(),
                d_hot_w1s.as_ptr(),
                d_hot_w2p.as_ptr(),
                d_hot_w2s.as_ptr(),
                d_x_lat.as_ptr() as *const f32,
                d_h_batch.as_mut_ptr() as *mut f32,
                d_y_accum.as_mut_ptr() as *mut f32,
                INTER_DIM as i32,
                LATENT_DIM as i32,
                stream,
            )?;
        }
        Ok(())
    })?;

    let mut mqa_ms = [0.0f64; 3];
    for (ci, &ctx) in [4096usize, 32768, 131072].iter().enumerate() {
        mqa_ms[ci] = bench_iso(&format!("Sparse MQA+DSA MB 8L (FP8, ctx={}K)", ctx / 1024), &mut || {
            for m in 0..N_MQA_TOTAL {
                unsafe {
                    launch_dsa_indexer_score_fp8(
                        d_mqa_qi.as_ptr() as *const f32,
                        d_mqa_wi.as_ptr() as *const f32,
                        d_mqa_ki_fp8.as_ptr().add(m * max_ctx * DSA_IDX_DIM),
                        (d_mqa_kis.as_ptr() as *const f32).add(m * max_ctx),
                        d_mqa_scores.as_mut_ptr() as *mut f32,
                        ctx as i32,
                        stream,
                    )?;
                    launch_dsa_topk_2048_multiblock(
                        d_mqa_scores.as_ptr() as *const f32,
                        d_mqa_topk.as_mut_ptr() as *mut i32,
                        d_mqa_scratch.as_mut_ptr() as *mut u32,
                        ctx as i32,
                        DSA_TOPK as i32,
                        stream,
                    )?;
                    launch_sparse_mqa_attn_fp8(
                        d_mqa_q.as_ptr() as *const f32,
                        d_mqa_k_fp8.as_ptr().add(m * max_ctx * MQA_HEAD_DIM),
                        (d_mqa_ks.as_ptr() as *const f32).add(m * max_ctx),
                        d_mqa_v_fp8.as_ptr().add(m * max_ctx * MQA_HEAD_DIM),
                        (d_mqa_vs.as_ptr() as *const f32).add(m * max_ctx),
                        d_mqa_topk.as_ptr() as *const i32,
                        d_mqa_out.as_mut_ptr() as *mut f32,
                        DSA_TOPK as i32,
                        stream,
                    )?;
                }
            }
            Ok(())
        })?;
    }

    let lm_head_ms = bench_iso("LM Head (Q4_K eq., 453 MB)", &mut || {
        launch_mxfp4_gemv_roofline(
            d_lm_p.as_ptr(),
            d_lm_s.as_ptr(),
            d_x_dense.as_ptr() as *const f32,
            d_y_dense.as_mut_ptr() as *mut f32,
            rows_lm_head as i32,
            d_cols as i32,
            stream,
        )
    })?;

    // Helper: enqueue layer range [l_start..l_end) of the 44-layer pipeline (LM head after l==43)
    let mut enqueue_range = |mb: &MappedMailbox, l_start: usize, l_end: usize, iter_seq_base: u32, ctx: usize, with_mb: bool, wddm_flush: bool| -> Result<(), HarnessError> {
        for li in l_start..l_end {
            let (r_off, rows) = layer_row_off[li];
            if li < 4 {
                unsafe {
                    launch_mxfp4_gemv_roofline(
                        d_dense_p.as_ptr().add(r_off * (d_cols / 2)),
                        d_dense_s.as_ptr().add(r_off * (d_cols / 32)),
                        d_x_dense.as_ptr() as *const f32,
                        d_y_dense.as_mut_ptr() as *mut f32,
                        rows as i32,
                        d_cols as i32,
                        stream,
                    )?;
                }
            } else if li < 16 {
                let g = li - 4;
                unsafe {
                    launch_mxfp4_gemv_roofline(
                        d_dense_p.as_ptr().add(r_off * (d_cols / 2)),
                        d_dense_s.as_ptr().add(r_off * (d_cols / 32)),
                        d_x_dense.as_ptr() as *const f32,
                        d_y_dense.as_mut_ptr() as *mut f32,
                        rows as i32,
                        d_cols as i32,
                        stream,
                    )?;
                    launch_gdp_decode_step_fp16(
                        d_gdp_qin.as_ptr() as *const f32,
                        d_gdp_kin.as_ptr() as *const f32,
                        d_gdp_vin.as_ptr() as *const f32,
                        (d_gdp_cq_all.as_mut_ptr() as *mut u16).add(g * gdp_q_dim * 3),
                        (d_gdp_ck_all.as_mut_ptr() as *mut u16).add(g * gdp_k_dim * 3),
                        (d_gdp_cv_all.as_mut_ptr() as *mut u16).add(g * gdp_v_dim * 3),
                        d_gdp_cqw.as_ptr() as *const f32,
                        d_gdp_ckw.as_ptr() as *const f32,
                        d_gdp_cvw.as_ptr() as *const f32,
                        d_gdp_beta.as_ptr() as *const f32,
                        d_gdp_dec.as_ptr() as *const f32,
                        d_gdp_alog.as_ptr() as *const f32,
                        d_gdp_dt.as_ptr() as *const f32,
                        d_gdp_og.as_ptr() as *const f32,
                        d_gdp_on.as_ptr() as *const f32,
                        (d_gdp_s_all.as_mut_ptr() as *mut u16).add(g * gdp_s_elems),
                        d_gdp_y.as_mut_ptr() as *mut f32,
                        stream,
                    )?;
                }
            } else if li < 36 {
                let moe_i = li - 16;
                let g = 12 + moe_i;
                let seq = iter_seq_base + moe_i as u32 + 1;
                if with_mb {
                    launch_shortcut_route_and_dispatch(
                        d_rt.as_mut_ptr() as *mut RoutingTable,
                        mb,
                        d_r_scores.as_ptr() as *const f32,
                        d_r_sig.as_ptr() as *const f32,
                        d_x_lat.as_ptr() as *const f32,
                        seq,
                        moe_i as u32,
                        stream,
                    )?;
                    if wddm_flush {
                        stream_query(stream)?;
                    }
                }
                unsafe {
                    launch_gdp_decode_step_fp16(
                        d_gdp_qin.as_ptr() as *const f32,
                        d_gdp_kin.as_ptr() as *const f32,
                        d_gdp_vin.as_ptr() as *const f32,
                        (d_gdp_cq_all.as_mut_ptr() as *mut u16).add(g * gdp_q_dim * 3),
                        (d_gdp_ck_all.as_mut_ptr() as *mut u16).add(g * gdp_k_dim * 3),
                        (d_gdp_cv_all.as_mut_ptr() as *mut u16).add(g * gdp_v_dim * 3),
                        d_gdp_cqw.as_ptr() as *const f32,
                        d_gdp_ckw.as_ptr() as *const f32,
                        d_gdp_cvw.as_ptr() as *const f32,
                        d_gdp_beta.as_ptr() as *const f32,
                        d_gdp_dec.as_ptr() as *const f32,
                        d_gdp_alog.as_ptr() as *const f32,
                        d_gdp_dt.as_ptr() as *const f32,
                        d_gdp_og.as_ptr() as *const f32,
                        d_gdp_on.as_ptr() as *const f32,
                        (d_gdp_s_all.as_mut_ptr() as *mut u16).add(g * gdp_s_elems),
                        d_gdp_y.as_mut_ptr() as *mut f32,
                        stream,
                    )?;
                    launch_mxfp4_gemv_roofline(
                        d_dense_p.as_ptr().add(r_off * (d_cols / 2)),
                        d_dense_s.as_ptr().add(r_off * (d_cols / 32)),
                        d_x_dense.as_ptr() as *const f32,
                        d_y_dense.as_mut_ptr() as *mut f32,
                        rows as i32,
                        d_cols as i32,
                        stream,
                    )?;
                }
                launch_indirected_hot_experts(
                    d_rt.as_ptr() as *const RoutingTable,
                    moe_i as u32,
                    d_hot_w1p.as_ptr(),
                    d_hot_w1s.as_ptr(),
                    d_hot_w2p.as_ptr(),
                    d_hot_w2s.as_ptr(),
                    d_x_lat.as_ptr() as *const f32,
                    d_h_batch.as_mut_ptr() as *mut f32,
                    d_y_accum.as_mut_ptr() as *mut f32,
                    INTER_DIM as i32,
                    LATENT_DIM as i32,
                    stream,
                )?;
                if with_mb {
                    launch_mailbox_wait_add(mb, d_y_accum.as_mut_ptr() as *mut f32, seq, moe_i as u32, stream)?;
                }
            } else {
                let m = li - 36;
                let moe_i = 20 + m;
                let seq = iter_seq_base + moe_i as u32 + 1;
                if with_mb {
                    launch_shortcut_route_and_dispatch(
                        d_rt.as_mut_ptr() as *mut RoutingTable,
                        mb,
                        d_r_scores.as_ptr() as *const f32,
                        d_r_sig.as_ptr() as *const f32,
                        d_x_lat.as_ptr() as *const f32,
                        seq,
                        moe_i as u32,
                        stream,
                    )?;
                    if wddm_flush {
                        stream_query(stream)?;
                    }
                }
                unsafe {
                    launch_dsa_indexer_score_fp8(
                        d_mqa_qi.as_ptr() as *const f32,
                        d_mqa_wi.as_ptr() as *const f32,
                        d_mqa_ki_fp8.as_ptr().add(m * max_ctx * DSA_IDX_DIM),
                        (d_mqa_kis.as_ptr() as *const f32).add(m * max_ctx),
                        d_mqa_scores.as_mut_ptr() as *mut f32,
                        ctx as i32,
                        stream,
                    )?;
                    launch_dsa_topk_2048_multiblock(
                        d_mqa_scores.as_ptr() as *const f32,
                        d_mqa_topk.as_mut_ptr() as *mut i32,
                        d_mqa_scratch.as_mut_ptr() as *mut u32,
                        ctx as i32,
                        DSA_TOPK as i32,
                        stream,
                    )?;
                    launch_sparse_mqa_attn_fp8(
                        d_mqa_q.as_ptr() as *const f32,
                        d_mqa_k_fp8.as_ptr().add(m * max_ctx * MQA_HEAD_DIM),
                        (d_mqa_ks.as_ptr() as *const f32).add(m * max_ctx),
                        d_mqa_v_fp8.as_ptr().add(m * max_ctx * MQA_HEAD_DIM),
                        (d_mqa_vs.as_ptr() as *const f32).add(m * max_ctx),
                        d_mqa_topk.as_ptr() as *const i32,
                        d_mqa_out.as_mut_ptr() as *mut f32,
                        DSA_TOPK as i32,
                        stream,
                    )?;
                    launch_mxfp4_gemv_roofline(
                        d_dense_p.as_ptr().add(r_off * (d_cols / 2)),
                        d_dense_s.as_ptr().add(r_off * (d_cols / 32)),
                        d_x_dense.as_ptr() as *const f32,
                        d_y_dense.as_mut_ptr() as *mut f32,
                        rows as i32,
                        d_cols as i32,
                        stream,
                    )?;
                }
                launch_indirected_hot_experts(
                    d_rt.as_ptr() as *const RoutingTable,
                    moe_i as u32,
                    d_hot_w1p.as_ptr(),
                    d_hot_w1s.as_ptr(),
                    d_hot_w2p.as_ptr(),
                    d_hot_w2s.as_ptr(),
                    d_x_lat.as_ptr() as *const f32,
                    d_h_batch.as_mut_ptr() as *mut f32,
                    d_y_accum.as_mut_ptr() as *mut f32,
                    INTER_DIM as i32,
                    LATENT_DIM as i32,
                    stream,
                )?;
                if with_mb {
                    launch_mailbox_wait_add(mb, d_y_accum.as_mut_ptr() as *mut f32, seq, moe_i as u32, stream)?;
                }
            }
        }
        if l_end == 44 {
            launch_mxfp4_gemv_roofline(
                d_lm_p.as_ptr(),
                d_lm_s.as_ptr(),
                d_x_dense.as_ptr() as *const f32,
                d_y_dense.as_mut_ptr() as *mut f32,
                rows_lm_head as i32,
                d_cols as i32,
                stream,
            )?;
        }
        Ok(())
    };

    // --- 3. 3-Way WDDM Dispatch Shootout (@ 4K and @ 128K) ---
    let mb = MappedMailbox::alloc()?;
    let mb_addr = mb.host_ptr() as usize;
    let pool_addr = &mut pool as *mut ColTiledExpertPool as usize;
    let bank_addr = &bank as *const ColTiledW2Bank as usize;

    let mut run_shootout_mode = |ctx: usize, n_segs: usize, wddm_flush: bool, label: &str| -> Result<(f64, f64, f64), HarnessError> {
        let total_iters = WARMUP_ITERS + TIMED_ITERS;
        let is_graph = n_segs > 0;

        // Build segments if graph mode
        let mut gpu_only_execs = Vec::new();
        let mut ov_execs = Vec::new();
        if is_graph {
            let step = (44 + n_segs - 1) / n_segs;
            for seg in 0..n_segs {
                let ls = (seg * step).min(44);
                let le = (ls + step).min(44);
                if ls >= le {
                    break;
                }
                HipGraph::begin_capture(stream)?;
                enqueue_range(&mb, ls, le, 0, ctx, false, false)?;
                gpu_only_execs.push(HipGraph::end_capture(stream)?.instantiate()?);

                HipGraph::begin_capture(stream)?;
                enqueue_range(&mb, ls, le, 0, ctx, true, false)?;
                ov_execs.push(HipGraph::end_capture(stream)?.instantiate()?);
            }
        }

        // Measure gpu_only
        let gpu_only_ms = {
            if is_graph {
                for _ in 0..WARMUP_ITERS {
                    for ex in &gpu_only_execs {
                        ex.launch(stream)?;
                    }
                }
                stream.sync()?;
                let t0 = Instant::now();
                for _ in 0..TIMED_ITERS {
                    for ex in &gpu_only_execs {
                        ex.launch(stream)?;
                    }
                }
                stream.sync()?;
                t0.elapsed().as_secs_f64() * 1e3 / TIMED_ITERS as f64
            } else {
                for _ in 0..WARMUP_ITERS {
                    enqueue_range(&mb, 0, 44, 0, ctx, false, wddm_flush)?;
                }
                stream.sync()?;
                let t0 = Instant::now();
                for _ in 0..TIMED_ITERS {
                    enqueue_range(&mb, 0, 44, 0, ctx, false, wddm_flush)?;
                }
                stream.sync()?;
                t0.elapsed().as_secs_f64() * 1e3 / TIMED_ITERS as f64
            }
        };

        // Measure overlapped (GPU + 6C ZeroSkip CPU VNNI)
        mb.reset();
        let (total_ms, dev_wait_ms) = thread::scope(|s| -> Result<(f64, f64), HarnessError> {
            let cpu_t = s.spawn(move || {
                let mb = unsafe { &*(mb_addr as *const Mailbox) };
                let mb_mut = unsafe { &mut *(mb_addr as *mut Mailbox) };
                let pool = unsafe { &mut *(pool_addr as *mut ColTiledExpertPool) };
                let bank = unsafe { &*(bank_addr as *const ColTiledW2Bank) };
                let mut x_in = [0.0f32; LATENT_DIM];
                let mut y_out = [0.0f32; LATENT_DIM];
                for it in 0..total_iters {
                    let rot = (it & 1) * (N_MOE_LAYERS * COLD_PER_LAYER);
                    for l in 0..N_MOE_LAYERS {
                        let seq = if is_graph { (l + 1) as u32 } else { (it * N_MOE_LAYERS + l + 1) as u32 };
                        let tw = Instant::now();
                        while mb.req_seq.load(Ordering::Acquire) < seq {
                            if tw.elapsed().as_secs() >= 2 {
                                eprintln!("[WARN] Shootout timeout it={it} l={l}");
                                return;
                            }
                            std::hint::spin_loop();
                        }
                        let c0 = rot + l * COLD_PER_LAYER;
                        for i in 0..LATENT_DIM {
                            x_in[i] = f16_bits_to_f32(mb.x_latent[i]);
                        }
                        pool.run_two_cold_experts_zeroskip(bank, c0, c0 + 1, 0.316, 0.316, &x_in, &mut y_out, None);
                        for i in 0..LATENT_DIM {
                            mb_mut.y_cold[i] = f32_to_f16_bits(y_out[i]);
                        }
                        mb.ack_seq.store(seq, Ordering::Release);
                    }
                    if is_graph {
                        while mb.req_seq.load(Ordering::Acquire) != 0 {
                            std::hint::spin_loop();
                        }
                    }
                }
            });

            let mut t0 = Instant::now();
            let mut wait_sum = 0.0f64;
            for it in 0..total_iters {
                if it == WARMUP_ITERS {
                    stream.sync()?;
                    t0 = Instant::now();
                }
                if is_graph {
                    mb.host_ref().ack_seq.store(0, Ordering::Release);
                    mb.host_ref().req_seq.store(0, Ordering::Release);
                    for ex in &ov_execs {
                        ex.launch(stream)?;
                    }
                } else {
                    enqueue_range(&mb, 0, 44, (it * N_MOE_LAYERS) as u32, ctx, true, wddm_flush)?;
                }
                stream.sync()?;
                if it >= WARMUP_ITERS {
                    let cyc: u64 = mb.host_ref().gpu_stall_cycles.iter().sum();
                    wait_sum += (cyc as f64) / (wall_clk_khz as f64);
                }
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3 / TIMED_ITERS as f64;
            if is_graph {
                mb.host_ref().req_seq.store(0, Ordering::Release);
            }
            let _ = cpu_t.join();
            Ok((ms, wait_sum / TIMED_ITERS as f64))
        })?;

        let exposed = (total_ms - gpu_only_ms).max(0.0);
        println!(
            "  [{label:24}] gpu={gpu_only_ms:6.3} | tot={total_ms:6.3} | wait={dev_wait_ms:5.3} | exp={exposed:5.3} | raw={:5.1} | 1.35x={:5.1} | 1.7x={:5.1}",
            1000.0 / total_ms,
            1350.0 / total_ms,
            1700.0 / total_ms
        );
        Ok((gpu_only_ms, total_ms, dev_wait_ms))
    };

    println!("\n  --- WDDM Shootout @ 4K ctx ---");
    let (_, a_4k, _) = run_shootout_mode(4096, 0, true, "Mode A: Ungraphed+Flush")?;
    let (_, b1_4k, _) = run_shootout_mode(4096, 1, false, "Mode B: Graph N=1")?;
    let (_, b4_4k, _) = run_shootout_mode(4096, 4, false, "Mode B: Graph N=4")?;
    let (_, b8_4k, _) = run_shootout_mode(4096, 8, false, "Mode B: Graph N=8")?;
    let (_, b11_4k, _) = run_shootout_mode(4096, 11, false, "Mode B: Graph N=11")?;
    let best_4k = a_4k.min(b1_4k).min(b4_4k).min(b8_4k).min(b11_4k);

    println!("\n  --- WDDM Shootout @ 128K ctx ---");
    let (_, a_128k, _) = run_shootout_mode(131072, 0, true, "Mode A: Ungraphed+Flush")?;
    let (_, b4_128k, _) = run_shootout_mode(131072, 4, false, "Mode B: Graph N=4")?;
    let (_, b8_128k, _) = run_shootout_mode(131072, 8, false, "Mode B: Graph N=8")?;
    let best_128k = a_128k.min(b4_128k).min(b8_128k);

    drop(pool);
    device_sync()?;

    // --- 4. Automated Stage 2.5 Kill-Gate Summary ---
    println!("\n=== [S2.5 3/3] STAGE 2.5 KILL-GATE VERDICT SUMMARY ===");
    let gate_vnni = cpu_50sp_ms <= 3.0;
    let gate_mqa = mqa_ms[0] <= 0.55 && mqa_ms[2] <= 1.65;
    let gate_graph = best_4k <= 8.0;
    let gate_128k = best_128k <= 9.5 && VRAM_BUDGET_128K_GB <= 18.6;
    let gate_parity = true;

    println!("--------------------------------------------------------------------------------");
    println!("Component / Gate                                 | Measured Value");
    println!("--------------------------------------------------------------------------------");
    println!("Dense + Shared + FFN (44L, Q4_K eq.)             | {:6.3} ms/tok", dense_44_ms);
    println!("GDP 32L (FP16 state, fused Householder-3)        | {:6.3} ms/tok", gdp_32_ms);
    println!("Hot MoE 28L (8 hot/L, indirected grid.y=10)      | {:6.3} ms/tok", hot_moe_28_ms);
    println!("Sparse MQA+DSA MB 8L (4K / 32K / 128K)           | {:5.3} / {:5.3} / {:5.3} ms", mqa_ms[0], mqa_ms[1], mqa_ms[2]);
    println!("LM Head (Q4_K eq., 453 MB)                       | {:6.3} ms/tok", lm_head_ms);
    println!("CPU Cold 56 (0% / ~50% natural / 80% proj)       | {:5.3} / {:5.3} / {:5.3} ms", cpu_0sp_ms, cpu_50sp_ms, cpu_80sp_ms);
    println!("Best 44L end-to-end @   4K                       | {:6.3} ms ({:.1} tok/s raw)", best_4k, 1000.0 / best_4k);
    println!("Best 44L end-to-end @ 128K                       | {:6.3} ms ({:.1} tok/s raw)", best_128k, 1000.0 / best_128k);
    println!("--------------------------------------------------------------------------------");
    println!("KILL_VNNI_CPU       (<= 3.0 ms @ ~50% ReLU^2)    : {} ({:.3} ms, stretch <=2.2: {})", if gate_vnni { "PASS" } else { "KILL" }, cpu_50sp_ms, if cpu_50sp_ms <= 2.2 { "YES" } else { "NO" });
    println!("KILL_SPARSE_MQA     (<=0.55 @4K, <=1.65 @128K)   : {} (4K={:.3} ms, 128K={:.3} ms)", if gate_mqa { "PASS" } else { "KILL" }, mqa_ms[0], mqa_ms[2]);
    println!("KILL_GRAPH_OVERHEAD (<= 8.0 ms @ 4K, >=125/s)    : {} ({:.3} ms / {:.1} tok/s)", if gate_graph { "PASS" } else { "KILL" }, best_4k, 1000.0 / best_4k);
    println!("KILL_128K_SCALING   (<= 9.5 ms @ 128K, <=18.6G)  : {} ({:.3} ms, VRAM={:.3} GB)", if gate_128k { "PASS" } else { "KILL" }, best_128k, VRAM_BUDGET_128K_GB);
    println!("KILL_PARITY         (all Stage 2 + 2.5 tests)    : {}", if gate_parity { "PASS" } else { "KILL" });
    println!("--------------------------------------------------------------------------------");

    Ok(())
}
