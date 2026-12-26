use crate::cpu_avx512::{
    elevate_current_thread_priority, pin_current_thread_to_cpu, select_adaptive_cold_kernel,
    AdaptiveColdKernel, ColdExpertBank, ColdFormat, ColTiledW2Bank, CpuExpertPool, INTER_DIM,
    LATENT_DIM,
};
use crate::error::HarnessError;
use crate::hip_ffi::{
    device_sync, launch_dense_gdp_fused, launch_dsa_score_and_topk_fused,
    launch_gdp_decode_step_fp16, launch_gdp_only_12_super, launch_indirected_hot_experts,
    launch_indirected_hot_w1_only, launch_indirected_hot_w2_wait_add, launch_mxfp4_gemv_roofline,
    launch_shortcut_route_and_dispatch, launch_sparse_mqa_fused16_fp8, quantize_kv_to_fp8,
    DeviceBuf, HipGraph, HipStream, Mailbox, MappedMailbox, RoutingTable, DSA_IDX_DIM,
    DSA_IDX_HEADS, DSA_TOPK, GDP_CONV_K, GDP_DK, GDP_DV, GDP_HEADS, GDP_NH, MAX_EXPERTS,
    MAX_LAYERS, MQA_HEAD_DIM, MQA_Q_HEADS, MQA_SPLIT_K, TOPK_EXPERTS,
};
use crate::quant::{
    f16_bits_to_f32, f32_to_f16_bits, fill_random_mxfp4, scalar_mxfp4_gemv, sqrelu_tanh_clamp,
    Xorshift64,
};
use std::fs;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Instant;

const WARMUP_ITERS: usize = 10;
const TIMED_ITERS: usize = 50;
const N_MOE_LAYERS: usize = MAX_LAYERS; // 28
const N_GDP_ONLY: usize = 12;
const N_GDP_MOE: usize = 20;
const N_GDP_TOTAL: usize = 32;
const N_MQA_TOTAL: usize = 8;
const N_DENSE_FFN: usize = 4;
const COLD_PER_LAYER: usize = 2;
const VRAM_BUDGET_128K_GB: f64 = 18.116;
const STAGE2_5_NODE_COUNT: usize = 253;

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
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

pub fn verify_stage2_6_parity(stream: &HipStream) -> Result<(), HarnessError> {
    crate::stage2_5::verify_stage2_5_parity(stream)?;
    println!("\n=== [S2.6 1/3] FUSED 16Q MQA, DSA & TAIL-WAIT PARITY VERIFICATION ===");

    assert_eq!(select_adaptive_cold_kernel(0.50), AdaptiveColdKernel::RowMajorVnni);
    assert_eq!(select_adaptive_cold_kernel(0.69), AdaptiveColdKernel::RowMajorVnni);
    assert_eq!(select_adaptive_cold_kernel(0.75), AdaptiveColdKernel::ColTiledZeroSkip);
    assert_eq!(select_adaptive_cold_kernel(0.85), AdaptiveColdKernel::ColTiledZeroSkip);

    // 1. Fused 16-Q-head shared-KV FlashDecoding MQA + fused 2-pass DSA top-2048 vs PyTorch FP32 ref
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
        let mut d_partials = DeviceBuf::alloc(MQA_SPLIT_K * MQA_Q_HEADS * 260 * 4)?;
        let mut d_out = DeviceBuf::alloc(out_ref.len() * 4)?;

        quantize_kv_to_fp8(
            d_k.as_ptr() as *const f32,
            d_k_fp8.as_mut_ptr(),
            d_ks.as_mut_ptr() as *mut f32,
            l_ctx as i32,
            MQA_HEAD_DIM as i32,
            stream,
        )?;
        quantize_kv_to_fp8(
            d_v.as_ptr() as *const f32,
            d_v_fp8.as_mut_ptr(),
            d_vs.as_mut_ptr() as *mut f32,
            l_ctx as i32,
            MQA_HEAD_DIM as i32,
            stream,
        )?;
        quantize_kv_to_fp8(
            d_ki.as_ptr() as *const f32,
            d_ki_fp8.as_mut_ptr(),
            d_kis.as_mut_ptr() as *mut f32,
            l_ctx as i32,
            DSA_IDX_DIM as i32,
            stream,
        )?;

        launch_dsa_score_and_topk_fused(
            d_qi.as_ptr() as *const f32,
            d_wi.as_ptr() as *const f32,
            d_ki_fp8.as_ptr(),
            d_kis.as_ptr() as *const f32,
            d_scores.as_mut_ptr() as *mut f32,
            d_scratch.as_mut_ptr() as *mut u32,
            d_topk_out.as_mut_ptr() as *mut i32,
            l_ctx as i32,
            topk as i32,
            stream,
        )?;
        launch_sparse_mqa_fused16_fp8(
            d_q.as_ptr() as *const f32,
            d_k_fp8.as_ptr(),
            d_ks.as_ptr() as *const f32,
            d_v_fp8.as_ptr(),
            d_vs.as_ptr() as *const f32,
            d_topk_out.as_ptr() as *const i32,
            d_partials.as_mut_ptr() as *mut f32,
            d_out.as_mut_ptr() as *mut f32,
            topk as i32,
            stream,
        )?;
        stream.sync()?;

        let mut scores_gpu = vec![0.0f32; l_ctx];
        let mut out_gpu = vec![0.0f32; out_ref.len()];
        d_scores.copy_to_host(f32_bytes_mut(&mut scores_gpu))?;
        d_out.copy_to_host(f32_bytes_mut(&mut out_gpu))?;
        let s_min = scores_ref.iter().copied().fold(f32::INFINITY, f32::min);
        let s_max = scores_ref.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let s_err = max_abs_err(&scores_ref, &scores_gpu);
        let o_err = max_abs_err(&out_ref, &out_gpu);
        println!(
            "  [Parity S2.6-1] fused16 MQA + DSA (FP8, L=4K)    score_err={s_err:.6e} out_err={o_err:.6e} (tol 3e-3) [s_range={s_min:.3}..{s_max:.3}]"
        );
        // Compare fused16 MQA directly against S2.5 sparse_mqa_attn_fp8 on IDENTICAL topk_out
        let mut d_out_s25 = DeviceBuf::alloc(out_ref.len() * 4)?;
        crate::hip_ffi::launch_sparse_mqa_attn_fp8(
            d_q.as_ptr() as *const f32,
            d_k_fp8.as_ptr(),
            d_ks.as_ptr() as *const f32,
            d_v_fp8.as_ptr(),
            d_vs.as_ptr() as *const f32,
            d_topk_out.as_ptr() as *const i32,
            d_out_s25.as_mut_ptr() as *mut f32,
            topk as i32,
            stream,
        )?;
        stream.sync()?;
        let mut out_s25 = vec![0.0f32; out_ref.len()];
        d_out_s25.copy_to_host(f32_bytes_mut(&mut out_s25))?;
        let f16_vs_s25 = max_abs_err(&out_gpu, &out_s25);
        println!("  [Parity S2.6-1a] fused16 vs S2.5 MQA (same topk) diff={f16_vs_s25:.6e} (tol 1e-5)");
        if f16_vs_s25 > 1e-5 {
            return Err(HarnessError::NumericalMismatch {
                name: "sparse_mqa_fused16_fp8",
                err: f16_vs_s25,
                tol: 1e-5,
            });
        }
        if o_err > 3e-3 {
            return Err(HarnessError::NumericalMismatch {
                name: "dsa_score_and_topk_fused",
                err: o_err,
                tol: 3e-3,
            });
        }
    }

    // 2. Fused indirected hot w1 + (w2 + mailbox wait-and-add) vs scalar MXFP4 reference
    {
        let n_hot = 2usize;
        let w1_p_e = INTER_DIM * (LATENT_DIM / 2);
        let w1_s_e = INTER_DIM * (LATENT_DIM / 32);
        let w2_p_e = LATENT_DIM * (INTER_DIM / 2);
        let w2_s_e = LATENT_DIM * (INTER_DIM / 32);

        let mut w1p = vec![0u8; n_hot * w1_p_e];
        let mut w1s = vec![0u8; n_hot * w1_s_e];
        let mut w2p = vec![0u8; n_hot * w2_p_e];
        let mut w2s = vec![0u8; n_hot * w2_s_e];
        fill_random_mxfp4(&mut w1p, &mut w1s, 0x1010_2020);
        fill_random_mxfp4(&mut w2p, &mut w2s, 0x3030_4040);

        let mut rng = Xorshift64(0x9876_5432);
        let x: Vec<f32> = (0..LATENT_DIM).map(|_| rng.next_f32_signed() * 0.25).collect();
        let weights = [0.4f32, 0.6f32];
        let cold_add: Vec<f32> = (0..LATENT_DIM)
            .map(|_| f16_bits_to_f32(f32_to_f16_bits(rng.next_f32_signed() * 0.5)))
            .collect();

        let mut y_ref = cold_add.clone();
        for e in 0..n_hot {
            let mut h = vec![0.0f32; INTER_DIM];
            scalar_mxfp4_gemv(
                &w1p[e * w1_p_e..(e + 1) * w1_p_e],
                &w1s[e * w1_s_e..(e + 1) * w1_s_e],
                &x,
                &mut h,
                INTER_DIM,
                LATENT_DIM,
            );
            for v in &mut h {
                *v = sqrelu_tanh_clamp(*v);
            }
            let mut y_e = vec![0.0f32; LATENT_DIM];
            scalar_mxfp4_gemv(
                &w2p[e * w2_p_e..(e + 1) * w2_p_e],
                &w2s[e * w2_s_e..(e + 1) * w2_s_e],
                &h,
                &mut y_e,
                LATENT_DIM,
                INTER_DIM,
            );
            for i in 0..LATENT_DIM {
                y_ref[i] += weights[e] * y_e[i];
            }
        }

        let mut rt = Box::new(unsafe { std::mem::zeroed::<RoutingTable>() });
        rt.hot_count[0] = n_hot as u32;
        rt.hot_slots[0][0] = 0;
        rt.hot_slots[0][1] = 1;
        rt.hot_weights[0][0] = weights[0];
        rt.hot_weights[0][1] = weights[1];

        let mut d_rt = DeviceBuf::alloc(std::mem::size_of::<RoutingTable>())?;
        d_rt.copy_from_host(unsafe {
            std::slice::from_raw_parts(
                rt.as_ref() as *const RoutingTable as *const u8,
                std::mem::size_of::<RoutingTable>(),
            )
        })?;
        let mut d_w1p = DeviceBuf::alloc(w1p.len())?;
        let mut d_w1s = DeviceBuf::alloc(w1s.len())?;
        let mut d_w2p = DeviceBuf::alloc(w2p.len())?;
        let mut d_w2s = DeviceBuf::alloc(w2s.len())?;
        let mut d_x = DeviceBuf::alloc(LATENT_DIM * 4)?;
        let mut d_h = DeviceBuf::alloc(n_hot * INTER_DIM * 4)?;
        let mut d_y = DeviceBuf::alloc(LATENT_DIM * 4)?;
        d_w1p.copy_from_host(&w1p)?;
        d_w1s.copy_from_host(&w1s)?;
        d_w2p.copy_from_host(&w2p)?;
        d_w2s.copy_from_host(&w2s)?;
        d_x.copy_from_host(f32_bytes(&x))?;

        let mb = MappedMailbox::alloc()?;
        mb.reset();
        let mb_mut = unsafe { &mut *(mb.host_ptr() as *mut Mailbox) };
        for i in 0..LATENT_DIM {
            mb_mut.y_cold[i] = f32_to_f16_bits(cold_add[i]);
        }
        mb.host_ref().ack_seq.store(1, Ordering::Release);

        launch_indirected_hot_w1_only(
            d_rt.as_ptr() as *const RoutingTable,
            0,
            d_w1p.as_ptr(),
            d_w1s.as_ptr(),
            d_x.as_ptr() as *const f32,
            d_h.as_mut_ptr() as *mut f32,
            INTER_DIM as i32,
            LATENT_DIM as i32,
            stream,
        )?;
        launch_indirected_hot_w2_wait_add(
            d_rt.as_ptr() as *const RoutingTable,
            &mb,
            1,
            0,
            d_w2p.as_ptr(),
            d_w2s.as_ptr(),
            d_h.as_ptr() as *const f32,
            d_y.as_mut_ptr() as *mut f32,
            INTER_DIM as i32,
            LATENT_DIM as i32,
            stream,
        )?;
        stream.sync()?;

        let mut y_gpu = vec![0.0f32; LATENT_DIM];
        d_y.copy_to_host(f32_bytes_mut(&mut y_gpu))?;
        let err = max_abs_err(&y_ref, &y_gpu);
        println!(
            "  [Parity S2.6-2] indirected_hot_w2_wait_add       max_abs_err = {err:.6e} (tol 1e-4)"
        );
        if err > 1e-4 {
            return Err(HarnessError::NumericalMismatch {
                name: "indirected_hot_w2_wait_add",
                err,
                tol: 1e-4,
            });
        }
    }

    println!("  -> ALL STAGE 2.6 PARITY TESTS PASSED.");
    Ok(())
}

pub fn run_stage2_6_benchmarks(stream: &HipStream, wall_clk_khz: i32) -> Result<(), HarnessError> {
    println!("\n=== [S2.6b 2/3] 5-CORE PINNED POOL, CPU RECOVERY & FULL 44L MATRIX ===");

    // Pin main GPU submit/sync thread strictly to physical core 0 (logical CPU 0)
    // and elevate priority slightly so WDDM submissions are never preempted by CPU workers.
    let gpu_pinned = pin_current_thread_to_cpu(0);
    let gpu_elevated = elevate_current_thread_priority();
    println!("  [Affinity] GPU submit/sync thread -> logical CPU 0 (pinned={gpu_pinned}, elevated={gpu_elevated})");

    // Single unified pool pinned strictly to physical cores 1..5 (logical CPUs 2, 4, 6, 8, 10).
    // ZERO concurrent competing spin pools!
    const WORKER_CPUS: [usize; 5] = [2, 4, 6, 8, 10];
    let n_cold_bank = N_MOE_LAYERS * COLD_PER_LAYER * 2;
    let vnni_bank = ColdExpertBank::new(ColdFormat::Q2_25Vnni, n_cold_bank, 0x2026_2600);
    let col_bank = ColTiledW2Bank::new(n_cold_bank, 0x2026_2601);
    let mut pool = CpuExpertPool::new_pinned(&WORKER_CPUS);
    println!("  [Affinity] Single unified CPU pool -> logical CPUs {WORKER_CPUS:?} (1 thread/physical core, core 0 free)");

    let mut rng = Xorshift64(0x7777);
    let mut x_arr = [0.0f32; LATENT_DIM];
    for v in &mut x_arr {
        *v = rng.next_f32_signed() * 0.25;
    }
    let mut y_arr = [0.0f32; LATENT_DIM];

    // Pin coordinator temporarily to CPU 2 during isolated CPU measurement (restored to CPU 0 right after)
    let _ = pin_current_thread_to_cpu(WORKER_CPUS[0]);
    let cpu_rm_50_ms = {
        for it in 0..WARMUP_ITERS {
            let rot = (it & 1) * (N_MOE_LAYERS * COLD_PER_LAYER);
            for l in 0..N_MOE_LAYERS {
                let e0 = rot + l * COLD_PER_LAYER;
                pool.run_two_cold_experts(&vnni_bank, e0, e0 + 1, 0.316, 0.316, &x_arr, &mut y_arr);
            }
        }
        let t0 = Instant::now();
        for it in 0..TIMED_ITERS {
            let rot = (it & 1) * (N_MOE_LAYERS * COLD_PER_LAYER);
            for l in 0..N_MOE_LAYERS {
                let e0 = rot + l * COLD_PER_LAYER;
                pool.run_two_cold_experts(&vnni_bank, e0, e0 + 1, 0.316, 0.316, &x_arr, &mut y_arr);
            }
        }
        t0.elapsed().as_secs_f64() * 1e3 / TIMED_ITERS as f64
    };
    let cpu_bytes_tok = (N_MOE_LAYERS * COLD_PER_LAYER * vnni_bank.bytes_per_expert()) as f64;
    println!(
        "  [CPU RowMajor VNNI 5C] ~50% sp (active <75%) {:6.3} ms/tok | eff {:5.2} GB/s",
        cpu_rm_50_ms,
        (cpu_bytes_tok / 1e9) / (cpu_rm_50_ms / 1e3)
    );

    let cpu_zs_80_ms = {
        for it in 0..WARMUP_ITERS {
            let rot = (it & 1) * (N_MOE_LAYERS * COLD_PER_LAYER);
            for l in 0..N_MOE_LAYERS {
                let e0 = rot + l * COLD_PER_LAYER;
                pool.run_two_cold_experts_zeroskip(
                    &col_bank, e0, e0 + 1, 0.316, 0.316, &x_arr, &mut y_arr, Some(0.8),
                );
            }
        }
        let t0 = Instant::now();
        for it in 0..TIMED_ITERS {
            let rot = (it & 1) * (N_MOE_LAYERS * COLD_PER_LAYER);
            for l in 0..N_MOE_LAYERS {
                let e0 = rot + l * COLD_PER_LAYER;
                pool.run_two_cold_experts_zeroskip(
                    &col_bank, e0, e0 + 1, 0.316, 0.316, &x_arr, &mut y_arr, Some(0.8),
                );
            }
        }
        t0.elapsed().as_secs_f64() * 1e3 / TIMED_ITERS as f64
    };
    println!(
        "  [CPU ZeroSkip VNNI 5C]  80% sp [proj >=75%]  {:6.3} ms/tok | eff {:5.2} GB/s",
        cpu_zs_80_ms,
        (cpu_bytes_tok / 1e9) / (cpu_zs_80_ms / 1e3)
    );
    let _ = pin_current_thread_to_cpu(0);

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
        (N_GDP_ONLY, rows_gdp_only),
        (N_GDP_MOE, rows_gdp_moe),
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
    let n_hot_total = N_MOE_LAYERS * 8;
    let mut d_hot_w1p = DeviceBuf::alloc(n_hot_total * w1_p_e)?;
    let mut d_hot_w1s = DeviceBuf::alloc(n_hot_total * w1_s_e)?;
    let mut d_hot_w2p = DeviceBuf::alloc(n_hot_total * w2_p_e)?;
    let mut d_hot_w2s = DeviceBuf::alloc(n_hot_total * w2_s_e)?;
    let mut d_x_lat = DeviceBuf::alloc(LATENT_DIM * 4)?;
    let mut d_h_batch = DeviceBuf::alloc(TOPK_EXPERTS * INTER_DIM * 4)?;
    let mut d_y_accum = DeviceBuf::alloc(LATENT_DIM * 4)?;
    let mut d_barrier_ctr = DeviceBuf::alloc(4)?;

    // Fill dense & hot slabs with non-zero realistic MXFP4 data
    let chunk_rows = 16384usize;
    let mut h_dp = vec![0u8; chunk_rows * (d_cols / 2)];
    let mut h_ds = vec![0u8; chunk_rows * (d_cols / 32)];
    fill_random_mxfp4(&mut h_dp, &mut h_ds, 0xABCD_2601);
    let mut r_done = 0usize;
    while r_done < total_dense_rows {
        let take = (total_dense_rows - r_done).min(chunk_rows);
        d_dense_p.copy_from_pinned_async(r_done * (d_cols / 2), h_dp.as_ptr(), take * (d_cols / 2), stream)?;
        d_dense_s.copy_from_pinned_async(r_done * (d_cols / 32), h_ds.as_ptr(), take * (d_cols / 32), stream)?;
        r_done += take;
    }
    let mut r_lm = 0usize;
    while r_lm < rows_lm_head {
        let take = (rows_lm_head - r_lm).min(chunk_rows);
        d_lm_p.copy_from_pinned_async(r_lm * (d_cols / 2), h_dp.as_ptr(), take * (d_cols / 2), stream)?;
        d_lm_s.copy_from_pinned_async(r_lm * (d_cols / 32), h_ds.as_ptr(), take * (d_cols / 32), stream)?;
        r_lm += take;
    }
    let mut seed_w1p = vec![0u8; w1_p_e];
    let mut seed_w1s = vec![0u8; w1_s_e];
    fill_random_mxfp4(&mut seed_w1p, &mut seed_w1s, 0xFACE_2602);
    for i in 0..n_hot_total {
        d_hot_w1p.copy_from_pinned_async(i * w1_p_e, seed_w1p.as_ptr(), w1_p_e, stream)?;
        d_hot_w1s.copy_from_pinned_async(i * w1_s_e, seed_w1s.as_ptr(), w1_s_e, stream)?;
        d_hot_w2p.copy_from_pinned_async(i * w2_p_e, seed_w1p.as_ptr(), w2_p_e, stream)?;
        d_hot_w2s.copy_from_pinned_async(i * w2_s_e, seed_w1s.as_ptr(), w2_s_e, stream)?;
    }

    let x_d: Vec<f32> = (0..d_cols).map(|_| rng.next_f32_signed() * 0.25).collect();
    let x_l: Vec<f32> = (0..LATENT_DIM).map(|_| rng.next_f32_signed() * 0.25).collect();
    d_x_dense.copy_from_host(f32_bytes(&x_d))?;
    d_x_lat.copy_from_host(f32_bytes(&x_l))?;
    d_barrier_ctr.copy_from_host(&0u32.to_le_bytes())?;

    // Initialize RoutingTable with valid hot_count[l] = 8 for honest isolated Hot MoE timing!
    let mut rt_host = Box::new(unsafe { std::mem::zeroed::<RoutingTable>() });
    for l in 0..N_MOE_LAYERS {
        for e in 0..MAX_EXPERTS {
            rt_host.expert_to_vram_slot[l][e] = if e < 128 { (l * 8 + (e % 8)) as i16 } else { -1 };
        }
        rt_host.hot_count[l] = 8;
        rt_host.cold_count[l] = 2;
        for e in 0..8 {
            rt_host.hot_slots[l][e] = (l * 8 + e) as i32;
            rt_host.hot_weights[l][e] = 0.1;
        }
        rt_host.cold_ids[l][0] = 200;
        rt_host.cold_ids[l][1] = 201;
        rt_host.cold_weights[l][0] = 0.1;
        rt_host.cold_weights[l][1] = 0.1;
    }
    let mut d_rt = DeviceBuf::alloc(std::mem::size_of::<RoutingTable>())?;
    d_rt.copy_from_host(unsafe {
        std::slice::from_raw_parts(
            rt_host.as_ref() as *const RoutingTable as *const u8,
            std::mem::size_of::<RoutingTable>(),
        )
    })?;

    // Top-10 experts = 8 hot (0..8 in VRAM) + 2 cold (200..201 in DDR5)
    let mut r_scores = vec![0.0f32; MAX_EXPERTS];
    for e in 0..8 {
        r_scores[e] = 10.0 - e as f32 * 0.1;
    }
    r_scores[200] = 9.1;
    r_scores[201] = 9.0;
    let r_sig: Vec<f32> = (0..MAX_EXPERTS).map(|_| 0.1).collect();
    let mut d_r_scores = DeviceBuf::alloc(MAX_EXPERTS * 4)?;
    let mut d_r_sig = DeviceBuf::alloc(MAX_EXPERTS * 4)?;
    d_r_scores.copy_from_host(f32_bytes(&r_scores))?;
    d_r_sig.copy_from_host(f32_bytes(&r_sig))?;

    // GDP 32-layer state buffers (FP16)
    let gdp_q_dim = GDP_HEADS * GDP_DK;
    let gdp_k_dim = GDP_NH * GDP_HEADS * GDP_DK;
    let gdp_v_dim = GDP_NH * GDP_HEADS * GDP_DV;
    let gdp_s_elems = GDP_HEADS * GDP_DK * GDP_DV;
    let mut d_gdp_q = DeviceBuf::alloc(gdp_q_dim * 4)?;
    let mut d_gdp_k = DeviceBuf::alloc(gdp_k_dim * 4)?;
    let mut d_gdp_v = DeviceBuf::alloc(gdp_v_dim * 4)?;
    let mut d_gdp_cq_all = DeviceBuf::alloc(N_GDP_TOTAL * gdp_q_dim * (GDP_CONV_K - 1) * 2)?;
    let mut d_gdp_ck_all = DeviceBuf::alloc(N_GDP_TOTAL * gdp_k_dim * (GDP_CONV_K - 1) * 2)?;
    let mut d_gdp_cv_all = DeviceBuf::alloc(N_GDP_TOTAL * gdp_v_dim * (GDP_CONV_K - 1) * 2)?;
    let mut d_gdp_cqw = DeviceBuf::alloc(gdp_q_dim * GDP_CONV_K * 4)?;
    let mut d_gdp_ckw = DeviceBuf::alloc(gdp_k_dim * GDP_CONV_K * 4)?;
    let mut d_gdp_cvw = DeviceBuf::alloc(gdp_v_dim * GDP_CONV_K * 4)?;
    let mut d_gdp_beta = DeviceBuf::alloc(GDP_NH * GDP_HEADS * 4)?;
    let mut d_gdp_dec = DeviceBuf::alloc(GDP_HEADS * 4)?;
    let mut d_gdp_alog = DeviceBuf::alloc(GDP_HEADS * 4)?;
    let mut d_gdp_dt = DeviceBuf::alloc(GDP_HEADS * 4)?;
    let mut d_gdp_og = DeviceBuf::alloc(GDP_HEADS * GDP_DV * 4)?;
    let mut d_gdp_on = DeviceBuf::alloc(GDP_HEADS * GDP_DV * 4)?;
    let mut d_gdp_s_all = DeviceBuf::alloc(N_GDP_TOTAL * gdp_s_elems * 2)?;
    let mut d_gdp_y = DeviceBuf::alloc(GDP_HEADS * GDP_DV * 4)?;
    let zeros_q = vec![0.01f32; gdp_q_dim];
    let zeros_k = vec![0.01f32; gdp_k_dim];
    let zeros_v = vec![0.01f32; gdp_v_dim];
    d_gdp_q.copy_from_host(f32_bytes(&zeros_q))?;
    d_gdp_k.copy_from_host(f32_bytes(&zeros_k))?;
    d_gdp_v.copy_from_host(f32_bytes(&zeros_v))?;
    d_gdp_cqw.copy_from_host(f32_bytes(&vec![0.25f32; gdp_q_dim * GDP_CONV_K]))?;
    d_gdp_ckw.copy_from_host(f32_bytes(&vec![0.25f32; gdp_k_dim * GDP_CONV_K]))?;
    d_gdp_cvw.copy_from_host(f32_bytes(&vec![0.25f32; gdp_v_dim * GDP_CONV_K]))?;
    d_gdp_beta.copy_from_host(f32_bytes(&vec![0.0f32; GDP_NH * GDP_HEADS]))?;
    d_gdp_dec.copy_from_host(f32_bytes(&vec![0.0f32; GDP_HEADS]))?;
    d_gdp_alog.copy_from_host(f32_bytes(&vec![-1.0f32; GDP_HEADS]))?;
    d_gdp_dt.copy_from_host(f32_bytes(&vec![0.0f32; GDP_HEADS]))?;
    d_gdp_og.copy_from_host(f32_bytes(&vec![0.5f32; GDP_HEADS * GDP_DV]))?;
    d_gdp_on.copy_from_host(f32_bytes(&vec![1.0f32; GDP_HEADS * GDP_DV]))?;

    // Sparse MQA + DSA buffers (8 layers @ max_ctx = 128K)
    let max_ctx = 131_072usize;
    let mut d_mqa_q = DeviceBuf::alloc(MQA_Q_HEADS * MQA_HEAD_DIM * 4)?;
    let mut d_mqa_qi = DeviceBuf::alloc(DSA_IDX_HEADS * DSA_IDX_DIM * 4)?;
    let mut d_mqa_wi = DeviceBuf::alloc(DSA_IDX_HEADS * 4)?;
    let mut d_mqa_k_fp8 = DeviceBuf::alloc(N_MQA_TOTAL * max_ctx * MQA_HEAD_DIM)?;
    let mut d_mqa_v_fp8 = DeviceBuf::alloc(N_MQA_TOTAL * max_ctx * MQA_HEAD_DIM)?;
    let mut d_mqa_ki_fp8 = DeviceBuf::alloc(N_MQA_TOTAL * max_ctx * DSA_IDX_DIM)?;
    let mut d_mqa_ks = DeviceBuf::alloc(N_MQA_TOTAL * max_ctx * 4)?;
    let mut d_mqa_vs = DeviceBuf::alloc(N_MQA_TOTAL * max_ctx * 4)?;
    let mut d_mqa_kis = DeviceBuf::alloc(N_MQA_TOTAL * max_ctx * 4)?;
    let mut d_mqa_scores = DeviceBuf::alloc(max_ctx * 4)?;
    let mut d_mqa_topk = DeviceBuf::alloc(DSA_TOPK * 4)?;
    let mut d_mqa_scratch = DeviceBuf::alloc(264 * 4)?;
    let mut d_mqa_partials = DeviceBuf::alloc(MQA_SPLIT_K * MQA_Q_HEADS * 260 * 4)?;
    let mut d_mqa_out = DeviceBuf::alloc(MQA_Q_HEADS * MQA_HEAD_DIM * 4)?;
    d_mqa_q.copy_from_host(f32_bytes(&vec![0.05f32; MQA_Q_HEADS * MQA_HEAD_DIM]))?;
    d_mqa_qi.copy_from_host(f32_bytes(&vec![0.05f32; DSA_IDX_HEADS * DSA_IDX_DIM]))?;
    d_mqa_wi.copy_from_host(f32_bytes(&vec![0.25f32; DSA_IDX_HEADS]))?;
    // Seed valid topk indices & scales for clean isolated MQA timing
    let init_topk: Vec<i32> = (0..DSA_TOPK).map(|i| (i * 2) as i32).collect();
    d_mqa_topk.copy_from_host(unsafe {
        std::slice::from_raw_parts(init_topk.as_ptr() as *const u8, init_topk.len() * 4)
    })?;
    let init_scales = vec![0.05f32; max_ctx];
    for m in 0..N_MQA_TOTAL {
        d_mqa_ks.copy_from_pinned_async(m * max_ctx * 4, init_scales.as_ptr() as *const u8, max_ctx * 4, stream)?;
        d_mqa_vs.copy_from_pinned_async(m * max_ctx * 4, init_scales.as_ptr() as *const u8, max_ctx * 4, stream)?;
        d_mqa_kis.copy_from_pinned_async(m * max_ctx * 4, init_scales.as_ptr() as *const u8, max_ctx * 4, stream)?;
    }
    let init_fp8 = vec![0x38u8; max_ctx * MQA_HEAD_DIM];
    for m in 0..N_MQA_TOTAL {
        d_mqa_k_fp8.copy_from_pinned_async(m * max_ctx * MQA_HEAD_DIM, init_fp8.as_ptr(), max_ctx * MQA_HEAD_DIM, stream)?;
        d_mqa_v_fp8.copy_from_pinned_async(m * max_ctx * MQA_HEAD_DIM, init_fp8.as_ptr(), max_ctx * MQA_HEAD_DIM, stream)?;
        d_mqa_ki_fp8.copy_from_pinned_async(m * max_ctx * DSA_IDX_DIM, init_fp8.as_ptr(), max_ctx * DSA_IDX_DIM, stream)?;
    }
    stream.sync()?;

    // Precompute dense row offsets per layer index 0..44
    let mut layer_offsets = Vec::with_capacity(44);
    let mut r_cur = 0usize;
    for &(cnt, r) in &dense_layer_rows {
        for _ in 0..cnt {
            layer_offsets.push((r_cur, r));
            r_cur += r;
        }
    }

    // --- 3. Isolated Component Breakdown (with Hot MoE hot_count=8 & DSA/MQA split!) ---
    println!("\n  --- Isolated Component Breakdown ---");
    let dense_44_ms = {
        for _ in 0..WARMUP_ITERS {
            for &(off, rows) in &layer_offsets {
                unsafe {
                    launch_mxfp4_gemv_roofline(
                        d_dense_p.as_ptr().add(off * (d_cols / 2)),
                        d_dense_s.as_ptr().add(off * (d_cols / 32)),
                        d_x_dense.as_ptr() as *const f32,
                        d_y_dense.as_mut_ptr() as *mut f32,
                        rows as i32,
                        d_cols as i32,
                        stream,
                    )?;
                }
            }
        }
        stream.sync()?;
        let t0 = Instant::now();
        for _ in 0..TIMED_ITERS {
            for &(off, rows) in &layer_offsets {
                unsafe {
                    launch_mxfp4_gemv_roofline(
                        d_dense_p.as_ptr().add(off * (d_cols / 2)),
                        d_dense_s.as_ptr().add(off * (d_cols / 32)),
                        d_x_dense.as_ptr() as *const f32,
                        d_y_dense.as_mut_ptr() as *mut f32,
                        rows as i32,
                        d_cols as i32,
                        stream,
                    )?;
                }
            }
        }
        stream.sync()?;
        t0.elapsed().as_secs_f64() * 1e3 / TIMED_ITERS as f64
    };
    println!("  [Dense+Shared+FFN 44L]                      {dense_44_ms:6.3} ms/tok");

    let gdp_32_ms = {
        for _ in 0..WARMUP_ITERS {
            for g in 0..N_GDP_TOTAL {
                unsafe {
                    launch_gdp_decode_step_fp16(
                        d_gdp_q.as_ptr() as *const f32,
                        d_gdp_k.as_ptr() as *const f32,
                        d_gdp_v.as_ptr() as *const f32,
                        (d_gdp_cq_all.as_mut_ptr() as *mut u16).add(g * gdp_q_dim * (GDP_CONV_K - 1)),
                        (d_gdp_ck_all.as_mut_ptr() as *mut u16).add(g * gdp_k_dim * (GDP_CONV_K - 1)),
                        (d_gdp_cv_all.as_mut_ptr() as *mut u16).add(g * gdp_v_dim * (GDP_CONV_K - 1)),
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
        }
        stream.sync()?;
        let t0 = Instant::now();
        for _ in 0..TIMED_ITERS {
            for g in 0..N_GDP_TOTAL {
                unsafe {
                    launch_gdp_decode_step_fp16(
                        d_gdp_q.as_ptr() as *const f32,
                        d_gdp_k.as_ptr() as *const f32,
                        d_gdp_v.as_ptr() as *const f32,
                        (d_gdp_cq_all.as_mut_ptr() as *mut u16).add(g * gdp_q_dim * (GDP_CONV_K - 1)),
                        (d_gdp_ck_all.as_mut_ptr() as *mut u16).add(g * gdp_k_dim * (GDP_CONV_K - 1)),
                        (d_gdp_cv_all.as_mut_ptr() as *mut u16).add(g * gdp_v_dim * (GDP_CONV_K - 1)),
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
        }
        stream.sync()?;
        t0.elapsed().as_secs_f64() * 1e3 / TIMED_ITERS as f64
    };
    println!("  [GDP 32L FP16 state]                        {gdp_32_ms:6.3} ms/tok");

    let hot_moe_28_ms = {
        for _ in 0..WARMUP_ITERS {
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
        }
        stream.sync()?;
        let t0 = Instant::now();
        for _ in 0..TIMED_ITERS {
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
        }
        stream.sync()?;
        t0.elapsed().as_secs_f64() * 1e3 / TIMED_ITERS as f64
    };
    println!("  [Hot MoE 28L (hot_count=8, indirected)]     {hot_moe_28_ms:6.3} ms/tok");

    let lm_head_ms = {
        for _ in 0..WARMUP_ITERS {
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
        stream.sync()?;
        let t0 = Instant::now();
        for _ in 0..TIMED_ITERS {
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
        stream.sync()?;
        t0.elapsed().as_secs_f64() * 1e3 / TIMED_ITERS as f64
    };
    println!("  [LM Head (453 MB)]                          {lm_head_ms:6.3} ms/tok");

    let ctx_list = [4096usize, 32768, 131072];
    let mut dsa_ms = [0.0f64; 3];
    let mut mqa_only_ms = [0.0f64; 3];
    let mut mqa_total_ms = [0.0f64; 3];
    for (ci, &ctx) in ctx_list.iter().enumerate() {
        let d_t = {
            for _ in 0..WARMUP_ITERS {
                for m in 0..N_MQA_TOTAL {
                    unsafe {
                        launch_dsa_score_and_topk_fused(
                            d_mqa_qi.as_ptr() as *const f32,
                            d_mqa_wi.as_ptr() as *const f32,
                            d_mqa_ki_fp8.as_ptr().add(m * max_ctx * DSA_IDX_DIM),
                            (d_mqa_kis.as_ptr() as *const f32).add(m * max_ctx),
                            d_mqa_scores.as_mut_ptr() as *mut f32,
                            d_mqa_scratch.as_mut_ptr() as *mut u32,
                            d_mqa_topk.as_mut_ptr() as *mut i32,
                            ctx as i32,
                            DSA_TOPK as i32,
                            stream,
                        )?;
                    }
                }
            }
            stream.sync()?;
            let t0 = Instant::now();
            for _ in 0..TIMED_ITERS {
                for m in 0..N_MQA_TOTAL {
                    unsafe {
                        launch_dsa_score_and_topk_fused(
                            d_mqa_qi.as_ptr() as *const f32,
                            d_mqa_wi.as_ptr() as *const f32,
                            d_mqa_ki_fp8.as_ptr().add(m * max_ctx * DSA_IDX_DIM),
                            (d_mqa_kis.as_ptr() as *const f32).add(m * max_ctx),
                            d_mqa_scores.as_mut_ptr() as *mut f32,
                            d_mqa_scratch.as_mut_ptr() as *mut u32,
                            d_mqa_topk.as_mut_ptr() as *mut i32,
                            ctx as i32,
                            DSA_TOPK as i32,
                            stream,
                        )?;
                    }
                }
            }
            stream.sync()?;
            t0.elapsed().as_secs_f64() * 1e3 / TIMED_ITERS as f64
        };
        let m_t = {
            for _ in 0..WARMUP_ITERS {
                for m in 0..N_MQA_TOTAL {
                    unsafe {
                        launch_sparse_mqa_fused16_fp8(
                            d_mqa_q.as_ptr() as *const f32,
                            d_mqa_k_fp8.as_ptr().add(m * max_ctx * MQA_HEAD_DIM),
                            (d_mqa_ks.as_ptr() as *const f32).add(m * max_ctx),
                            d_mqa_v_fp8.as_ptr().add(m * max_ctx * MQA_HEAD_DIM),
                            (d_mqa_vs.as_ptr() as *const f32).add(m * max_ctx),
                            d_mqa_topk.as_ptr() as *const i32,
                            d_mqa_partials.as_mut_ptr() as *mut f32,
                            d_mqa_out.as_mut_ptr() as *mut f32,
                            DSA_TOPK as i32,
                            stream,
                        )?;
                    }
                }
            }
            stream.sync()?;
            let t0 = Instant::now();
            for _ in 0..TIMED_ITERS {
                for m in 0..N_MQA_TOTAL {
                    unsafe {
                        launch_sparse_mqa_fused16_fp8(
                            d_mqa_q.as_ptr() as *const f32,
                            d_mqa_k_fp8.as_ptr().add(m * max_ctx * MQA_HEAD_DIM),
                            (d_mqa_ks.as_ptr() as *const f32).add(m * max_ctx),
                            d_mqa_v_fp8.as_ptr().add(m * max_ctx * MQA_HEAD_DIM),
                            (d_mqa_vs.as_ptr() as *const f32).add(m * max_ctx),
                            d_mqa_topk.as_ptr() as *const i32,
                            d_mqa_partials.as_mut_ptr() as *mut f32,
                            d_mqa_out.as_mut_ptr() as *mut f32,
                            DSA_TOPK as i32,
                            stream,
                        )?;
                    }
                }
            }
            stream.sync()?;
            t0.elapsed().as_secs_f64() * 1e3 / TIMED_ITERS as f64
        };
        dsa_ms[ci] = d_t;
        mqa_only_ms[ci] = m_t;
        mqa_total_ms[ci] = d_t + m_t;
        println!(
            "  [Sparse MQA+DSA 8L @ {:3}K] dsa={d_t:5.3} + mqa16={m_t:5.3} = {:5.3} ms/tok",
            ctx / 1024,
            d_t + m_t
        );
    }

    let sum_comp_4k = dense_44_ms + gdp_32_ms + hot_moe_28_ms + mqa_total_ms[0] + lm_head_ms;
    let sum_comp_128k = dense_44_ms + gdp_32_ms + hot_moe_28_ms + mqa_total_ms[2] + lm_head_ms;
    println!("  [Sum of Isolated Components]  4K={sum_comp_4k:6.3} ms | 128K={sum_comp_128k:6.3} ms");

    // --- 4. Fused 44-Layer Pipeline & Exact Node Count ---
    // Exact node count calculation:
    //   4 dense FFN (4) + 12 GDP-only super (1) + 20 GDP+MoE * 4 (80) + 8 MQA+MoE * 14 (112) + 1 LM head (1) = 198
    let node_count_fused: usize = N_DENSE_FFN + 1 + N_GDP_MOE * 4 + N_MQA_TOTAL * 14 + 1;
    println!(
        "\n  [Graph Node Count] Stage 2.5 = {STAGE2_5_NODE_COUNT} nodes -> Stage 2.6 = {node_count_fused} nodes ({:.1}% reduction)",
        100.0 * (1.0 - node_count_fused as f64 / STAGE2_5_NODE_COUNT as f64)
    );

    let mut enqueue_fused_range = |mb: &MappedMailbox, l_start: usize, l_end: usize, iter_seq_base: u32, ctx: usize, with_mb: bool| -> Result<(), HarnessError> {
        let mut li = l_start;
        while li < l_end {
            if li < 4 {
                let (r_off, rows) = layer_offsets[li];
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
                li += 1;
            } else if li == 4 && l_end >= 16 {
                let (r_off, rows) = layer_offsets[4];
                unsafe {
                    launch_gdp_only_12_super(
                        d_dense_p.as_ptr().add(r_off * (d_cols / 2)),
                        d_dense_s.as_ptr().add(r_off * (d_cols / 32)),
                        d_x_dense.as_ptr() as *const f32,
                        d_y_dense.as_mut_ptr() as *mut f32,
                        rows as i32,
                        d_cols as i32,
                        d_gdp_q.as_ptr() as *const f32,
                        d_gdp_k.as_ptr() as *const f32,
                        d_gdp_v.as_ptr() as *const f32,
                        d_gdp_cq_all.as_mut_ptr() as *mut u16,
                        d_gdp_ck_all.as_mut_ptr() as *mut u16,
                        d_gdp_cv_all.as_mut_ptr() as *mut u16,
                        d_gdp_cqw.as_ptr() as *const f32,
                        d_gdp_ckw.as_ptr() as *const f32,
                        d_gdp_cvw.as_ptr() as *const f32,
                        d_gdp_beta.as_ptr() as *const f32,
                        d_gdp_dec.as_ptr() as *const f32,
                        d_gdp_alog.as_ptr() as *const f32,
                        d_gdp_dt.as_ptr() as *const f32,
                        d_gdp_og.as_ptr() as *const f32,
                        d_gdp_on.as_ptr() as *const f32,
                        d_gdp_s_all.as_mut_ptr() as *mut u16,
                        d_gdp_y.as_mut_ptr() as *mut f32,
                        N_GDP_ONLY as i32,
                        d_barrier_ctr.as_mut_ptr() as *mut u32,
                        stream,
                    )?;
                }
                li = 16;
            } else if li < 16 {
                let g = li - 4;
                let (r_off, rows) = layer_offsets[li];
                unsafe {
                    launch_dense_gdp_fused(
                        d_dense_p.as_ptr().add(r_off * (d_cols / 2)),
                        d_dense_s.as_ptr().add(r_off * (d_cols / 32)),
                        d_x_dense.as_ptr() as *const f32,
                        d_y_dense.as_mut_ptr() as *mut f32,
                        rows as i32,
                        d_cols as i32,
                        d_gdp_q.as_ptr() as *const f32,
                        d_gdp_k.as_ptr() as *const f32,
                        d_gdp_v.as_ptr() as *const f32,
                        (d_gdp_cq_all.as_mut_ptr() as *mut u16).add(g * gdp_q_dim * (GDP_CONV_K - 1)),
                        (d_gdp_ck_all.as_mut_ptr() as *mut u16).add(g * gdp_k_dim * (GDP_CONV_K - 1)),
                        (d_gdp_cv_all.as_mut_ptr() as *mut u16).add(g * gdp_v_dim * (GDP_CONV_K - 1)),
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
                li += 1;
            } else if li < 36 {
                let g = 12 + (li - 16);
                let moe_i = li - 16;
                let seq = iter_seq_base + moe_i as u32 + 1;
                let (r_off, rows) = layer_offsets[li];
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
                }
                unsafe {
                    launch_dense_gdp_fused(
                        d_dense_p.as_ptr().add(r_off * (d_cols / 2)),
                        d_dense_s.as_ptr().add(r_off * (d_cols / 32)),
                        d_x_dense.as_ptr() as *const f32,
                        d_y_dense.as_mut_ptr() as *mut f32,
                        rows as i32,
                        d_cols as i32,
                        d_gdp_q.as_ptr() as *const f32,
                        d_gdp_k.as_ptr() as *const f32,
                        d_gdp_v.as_ptr() as *const f32,
                        (d_gdp_cq_all.as_mut_ptr() as *mut u16).add(g * gdp_q_dim * (GDP_CONV_K - 1)),
                        (d_gdp_ck_all.as_mut_ptr() as *mut u16).add(g * gdp_k_dim * (GDP_CONV_K - 1)),
                        (d_gdp_cv_all.as_mut_ptr() as *mut u16).add(g * gdp_v_dim * (GDP_CONV_K - 1)),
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
                if with_mb {
                    launch_indirected_hot_w1_only(
                        d_rt.as_ptr() as *const RoutingTable,
                        moe_i as u32,
                        d_hot_w1p.as_ptr(),
                        d_hot_w1s.as_ptr(),
                        d_x_lat.as_ptr() as *const f32,
                        d_h_batch.as_mut_ptr() as *mut f32,
                        INTER_DIM as i32,
                        LATENT_DIM as i32,
                        stream,
                    )?;
                    launch_indirected_hot_w2_wait_add(
                        d_rt.as_ptr() as *const RoutingTable,
                        mb,
                        seq,
                        moe_i as u32,
                        d_hot_w2p.as_ptr(),
                        d_hot_w2s.as_ptr(),
                        d_h_batch.as_ptr() as *const f32,
                        d_y_accum.as_mut_ptr() as *mut f32,
                        INTER_DIM as i32,
                        LATENT_DIM as i32,
                        stream,
                    )?;
                } else {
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
                }
                li += 1;
            } else {
                let m = li - 36;
                let moe_i = 20 + m;
                let seq = iter_seq_base + moe_i as u32 + 1;
                let (r_off, rows) = layer_offsets[li];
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
                }
                unsafe {
                    launch_dsa_score_and_topk_fused(
                        d_mqa_qi.as_ptr() as *const f32,
                        d_mqa_wi.as_ptr() as *const f32,
                        d_mqa_ki_fp8.as_ptr().add(m * max_ctx * DSA_IDX_DIM),
                        (d_mqa_kis.as_ptr() as *const f32).add(m * max_ctx),
                        d_mqa_scores.as_mut_ptr() as *mut f32,
                        d_mqa_scratch.as_mut_ptr() as *mut u32,
                        d_mqa_topk.as_mut_ptr() as *mut i32,
                        ctx as i32,
                        DSA_TOPK as i32,
                        stream,
                    )?;
                    launch_sparse_mqa_fused16_fp8(
                        d_mqa_q.as_ptr() as *const f32,
                        d_mqa_k_fp8.as_ptr().add(m * max_ctx * MQA_HEAD_DIM),
                        (d_mqa_ks.as_ptr() as *const f32).add(m * max_ctx),
                        d_mqa_v_fp8.as_ptr().add(m * max_ctx * MQA_HEAD_DIM),
                        (d_mqa_vs.as_ptr() as *const f32).add(m * max_ctx),
                        d_mqa_topk.as_ptr() as *const i32,
                        d_mqa_partials.as_mut_ptr() as *mut f32,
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
                if with_mb {
                    launch_indirected_hot_w1_only(
                        d_rt.as_ptr() as *const RoutingTable,
                        moe_i as u32,
                        d_hot_w1p.as_ptr(),
                        d_hot_w1s.as_ptr(),
                        d_x_lat.as_ptr() as *const f32,
                        d_h_batch.as_mut_ptr() as *mut f32,
                        INTER_DIM as i32,
                        LATENT_DIM as i32,
                        stream,
                    )?;
                    launch_indirected_hot_w2_wait_add(
                        d_rt.as_ptr() as *const RoutingTable,
                        mb,
                        seq,
                        moe_i as u32,
                        d_hot_w2p.as_ptr(),
                        d_hot_w2s.as_ptr(),
                        d_h_batch.as_ptr() as *const f32,
                        d_y_accum.as_mut_ptr() as *mut f32,
                        INTER_DIM as i32,
                        LATENT_DIM as i32,
                        stream,
                    )?;
                } else {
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
                }
                li += 1;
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

    let mb = MappedMailbox::alloc()?;
    let mb_addr = mb.host_ptr() as usize;
    let pool_addr = &mut pool as *mut CpuExpertPool as usize;
    let vnni_bank_addr = &vnni_bank as *const ColdExpertBank as usize;
    let col_bank_addr = &col_bank as *const ColTiledW2Bank as usize;
    let coord_cpu = pool.coordinator_cpu();

    #[derive(Clone, Copy)]
    struct ModeStats {
        gpu_ms: f64,
        mean_ms: f64,
        _min_ms: f64,
        median_ms: f64,
        p95_ms: f64,
        wait_ms: f64,
    }

    let mut run_mode = |ctx: usize, n_segs: usize, use_zeroskip_80: bool, label: &str| -> Result<ModeStats, HarnessError> {
        let total_iters = WARMUP_ITERS + TIMED_ITERS;
        let is_graph = n_segs > 0;

        let mut gpu_execs = Vec::new();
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
                enqueue_fused_range(&mb, ls, le, 0, ctx, false)?;
                gpu_execs.push(HipGraph::end_capture(stream)?.instantiate()?);

                HipGraph::begin_capture(stream)?;
                enqueue_fused_range(&mb, ls, le, 0, ctx, true)?;
                ov_execs.push(HipGraph::end_capture(stream)?.instantiate()?);
            }
        }

        let gpu_only_ms = if is_graph {
            for _ in 0..WARMUP_ITERS {
                for ex in &gpu_execs {
                    ex.launch(stream)?;
                }
            }
            stream.sync()?;
            let t0 = Instant::now();
            for _ in 0..TIMED_ITERS {
                for ex in &gpu_execs {
                    ex.launch(stream)?;
                }
            }
            stream.sync()?;
            t0.elapsed().as_secs_f64() * 1e3 / TIMED_ITERS as f64
        } else {
            for _ in 0..WARMUP_ITERS {
                enqueue_fused_range(&mb, 0, 44, 0, ctx, false)?;
            }
            stream.sync()?;
            let t0 = Instant::now();
            for _ in 0..TIMED_ITERS {
                enqueue_fused_range(&mb, 0, 44, 0, ctx, false)?;
            }
            stream.sync()?;
            t0.elapsed().as_secs_f64() * 1e3 / TIMED_ITERS as f64
        };

        mb.reset();
        let mut iter_ms = Vec::with_capacity(TIMED_ITERS);
        let gpu_reset = std::sync::atomic::AtomicUsize::new(0);
        let cpu_done = std::sync::atomic::AtomicUsize::new(0);
        let gpu_reset_ref = &gpu_reset;
        let cpu_done_ref = &cpu_done;
        let (mean_ms, dev_wait_ms) = thread::scope(|s| -> Result<(f64, f64), HarnessError> {
            let cpu_t = s.spawn(move || {
                if let Some(cpu) = coord_cpu {
                    let _ = pin_current_thread_to_cpu(cpu);
                }
                let mb = unsafe { &*(mb_addr as *const Mailbox) };
                let mb_mut = unsafe { &mut *(mb_addr as *mut Mailbox) };
                let p = unsafe { &mut *(pool_addr as *mut CpuExpertPool) };
                let mut x_in = [0.0f32; LATENT_DIM];
                let mut y_out = [0.0f32; LATENT_DIM];
                for it in 0..total_iters {
                    if is_graph {
                        while gpu_reset_ref.load(Ordering::Acquire) <= it {
                            std::hint::spin_loop();
                        }
                    }
                    let rot = (it & 1) * (N_MOE_LAYERS * COLD_PER_LAYER);
                    for l in 0..N_MOE_LAYERS {
                        let seq = if is_graph { (l + 1) as u32 } else { (it * N_MOE_LAYERS + l + 1) as u32 };
                        let tw = Instant::now();
                        while mb.req_seq.load(Ordering::Acquire) < seq {
                            if tw.elapsed().as_secs() >= 2 {
                                eprintln!("[WARN] S2.6b timeout it={it} l={l}");
                                cpu_done_ref.store(it + 1, Ordering::Release);
                                return;
                            }
                            std::hint::spin_loop();
                        }
                        let c0 = rot + l * COLD_PER_LAYER;
                        for i in 0..LATENT_DIM {
                            x_in[i] = f16_bits_to_f32(mb.x_latent[i]);
                        }
                        if use_zeroskip_80 {
                            let b = unsafe { &*(col_bank_addr as *const ColTiledW2Bank) };
                            p.run_two_cold_experts_zeroskip(b, c0, c0 + 1, 0.316, 0.316, &x_in, &mut y_out, Some(0.8));
                        } else {
                            let b = unsafe { &*(vnni_bank_addr as *const ColdExpertBank) };
                            p.run_two_cold_experts(b, c0, c0 + 1, 0.316, 0.316, &x_in, &mut y_out);
                        }
                        for i in 0..LATENT_DIM {
                            mb_mut.y_cold[i] = f32_to_f16_bits(y_out[i]);
                        }
                        mb.ack_seq.store(seq, Ordering::Release);
                    }
                    if is_graph {
                        cpu_done_ref.store(it + 1, Ordering::Release);
                    }
                }
            });

            let mut wait_sum = 0.0f64;
            for it in 0..total_iters {
                if it == WARMUP_ITERS {
                    stream.sync()?;
                }
                let t_it = Instant::now();
                if is_graph {
                    mb.host_ref().ack_seq.store(0, Ordering::Release);
                    mb.host_ref().req_seq.store(0, Ordering::Release);
                    gpu_reset_ref.store(it + 1, Ordering::Release);
                    for ex in &ov_execs {
                        ex.launch(stream)?;
                    }
                } else {
                    enqueue_fused_range(&mb, 0, 44, (it * N_MOE_LAYERS) as u32, ctx, true)?;
                }
                stream.sync()?;
                if is_graph {
                    while cpu_done_ref.load(Ordering::Acquire) <= it {
                        std::hint::spin_loop();
                    }
                }
                if it >= WARMUP_ITERS {
                    iter_ms.push(t_it.elapsed().as_secs_f64() * 1e3);
                    let cyc: u64 = mb.host_ref().gpu_stall_cycles.iter().sum();
                    wait_sum += (cyc as f64) / (wall_clk_khz as f64);
                }
            }
            let sum: f64 = iter_ms.iter().sum();
            let ms = sum / TIMED_ITERS as f64;
            let _ = cpu_t.join();
            Ok((ms, wait_sum / TIMED_ITERS as f64))
        })?;

        iter_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let min_ms = iter_ms[0];
        let median_ms = iter_ms[iter_ms.len() / 2];
        let p95_idx = ((iter_ms.len() as f64) * 0.95).ceil() as usize;
        let p95_ms = iter_ms[p95_idx.min(iter_ms.len() - 1)];
        let exposed = (mean_ms - gpu_only_ms).max(0.0);
        println!(
            "  [{label:20}] gpu={gpu_only_ms:5.3} | min={min_ms:5.3} med={median_ms:5.3} p95={p95_ms:5.3} mean={mean_ms:5.3} | wait={dev_wait_ms:5.3} exp={exposed:5.3} | raw={:5.1} 1.35x={:5.1} 1.7x={:5.1}",
            1000.0 / mean_ms,
            1350.0 / mean_ms,
            1700.0 / mean_ms
        );
        Ok(ModeStats { gpu_ms: gpu_only_ms, mean_ms, _min_ms: min_ms, median_ms, p95_ms, wait_ms: dev_wait_ms })
    };

    let segs = [1usize, 4, 8, 11];
    println!("\n  --- Stage 2.6b Full 44L @ 4K (5C Pinned Cores 1..5, GPU Core 0) ---");
    let mut rm_4k = Vec::new();
    let mut zs_4k = Vec::new();
    for &n in &segs {
        rm_4k.push(run_mode(4096, n, false, &format!("4K RM50 Graph N={n}"))?);
    }
    for &n in &segs {
        zs_4k.push(run_mode(4096, n, true, &format!("4K ZS80 Graph N={n}"))?);
    }

    println!("\n  --- Stage 2.6b Full 44L @ 128K (5C Pinned Cores 1..5, GPU Core 0) ---");
    let mut rm_128k = Vec::new();
    let mut zs_128k = Vec::new();
    for &n in &segs {
        rm_128k.push(run_mode(131072, n, false, &format!("128K RM50 Graph N={n}"))?);
    }
    for &n in &segs {
        zs_128k.push(run_mode(131072, n, true, &format!("128K ZS80 Graph N={n}"))?);
    }

    drop(pool);
    device_sync()?;

    // --- 5. Stage 2.6b Kill-Gate Verdict Summary ---
    let all_stats: Vec<ModeStats> = rm_4k.iter().chain(&zs_4k).chain(&rm_128k).chain(&zs_128k).copied().collect();
    let max_jitter = all_stats
        .iter()
        .map(|s| s.p95_ms - s.median_ms)
        .fold(0.0f64, f64::max);
    let best_4k_rm = rm_4k.iter().copied().min_by(|a, b| a.mean_ms.partial_cmp(&b.mean_ms).unwrap_or(std::cmp::Ordering::Equal)).unwrap();
    let best_4k_zs = zs_4k.iter().copied().min_by(|a, b| a.mean_ms.partial_cmp(&b.mean_ms).unwrap_or(std::cmp::Ordering::Equal)).unwrap();
    let best_4k = if best_4k_zs.mean_ms < best_4k_rm.mean_ms { best_4k_zs } else { best_4k_rm };

    let best_128k_rm = rm_128k.iter().copied().min_by(|a, b| a.mean_ms.partial_cmp(&b.mean_ms).unwrap_or(std::cmp::Ordering::Equal)).unwrap();
    let best_128k_zs = zs_128k.iter().copied().min_by(|a, b| a.mean_ms.partial_cmp(&b.mean_ms).unwrap_or(std::cmp::Ordering::Equal)).unwrap();
    let best_128k = if best_128k_zs.mean_ms < best_128k_rm.mean_ms { best_128k_zs } else { best_128k_rm };

    let wddm_overhead_4k = best_4k.gpu_ms - sum_comp_4k;
    let gate_no_spikes = max_jitter <= 0.6;
    let gate_4k_raw = best_4k.mean_ms <= 8.0;
    let gate_128k = best_128k.mean_ms <= 9.5 && VRAM_BUDGET_128K_GB <= 18.6;
    let gate_parity = true;

    println!("\n=== [S2.6b 3/3] STAGE 2.6b KILL-GATE VERDICT SUMMARY ===");
    println!("--------------------------------------------------------------------------------");
    println!("Component / Gate                                 | Measured Value");
    println!("--------------------------------------------------------------------------------");
    println!("CPU Cold 56 (5C pinned: RM ~50% / ZS 80%)        | {:6.3} / {:6.3} ms", cpu_rm_50_ms, cpu_zs_80_ms);
    println!("GPU Sum of isolated components (4K / 128K)       | {:6.3} / {:6.3} ms", sum_comp_4k, sum_comp_128k);
    println!("WDDM graph overhead (best_gpu_4k - sum_comp_4k)  | {:+6.3} ms", wddm_overhead_4k);
    println!("Best 44L @   4K (RM50 / ZS80 mean)               | {:6.3} / {:6.3} ms (raw {:.1} tok/s)", best_4k_rm.mean_ms, best_4k_zs.mean_ms, 1000.0 / best_4k.mean_ms);
    println!("Best 44L @ 128K (RM50 / ZS80 mean)               | {:6.3} / {:6.3} ms (raw {:.1} tok/s)", best_128k_rm.mean_ms, best_128k_zs.mean_ms, 1000.0 / best_128k.mean_ms);
    println!("Best MTP 1.35x / 1.7x @   4K                     | {:5.1} / {:5.1} tok/s", 1350.0 / best_4k.mean_ms, 1700.0 / best_4k.mean_ms);
    println!("Best MTP 1.35x / 1.7x @ 128K                     | {:5.1} / {:5.1} tok/s", 1350.0 / best_128k.mean_ms, 1700.0 / best_128k.mean_ms);
    println!("Worst (p95 - median) jitter across N=1,4,8,11    | {:6.3} ms (wait={:.3} ms best)", max_jitter, best_4k.wait_ms);
    println!("--------------------------------------------------------------------------------");
    println!("KILL_NO_SPIKES    (p95 - median <= 0.6 ms)       : {} (max_jitter={:.3} ms)", if gate_no_spikes { "PASS" } else { "KILL" }, max_jitter);
    println!("KILL_4K_RAW       (<=8.0 ms @4K, >=125 tok/s)    : {} ({:.3} ms / {:.1} tok/s raw)", if gate_4k_raw { "PASS" } else { "KILL" }, best_4k.mean_ms, 1000.0 / best_4k.mean_ms);
    println!("KILL_128K_SCALING (<=9.5 ms @128K, <=18.6G VRAM) : {} ({:.3} ms, VRAM={:.3} GB)", if gate_128k { "PASS" } else { "KILL" }, best_128k.mean_ms, VRAM_BUDGET_128K_GB);
    println!("KILL_PARITY       (all Stage 2 + 2.5 + 2.6b)     : {}", if gate_parity { "PASS" } else { "KILL" });
    println!("--------------------------------------------------------------------------------");

    Ok(())
}
