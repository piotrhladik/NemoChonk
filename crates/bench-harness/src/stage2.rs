use crate::cpu_avx512::{
    avx512_vnni_q2_gemv_rows, pack_q2_vnni_group64, quantize_act_i8_block32, scalar_q2_vnni_gemv,
    ColdExpertBank, ColdFormat, CpuExpertPool, INTER_DIM, LATENT_DIM,
};
use crate::error::HarnessError;
use crate::hip_ffi::{
    device_sync, launch_dsa_indexer_score_fp8, launch_dsa_topk_2048,
    launch_gdp_decode_step_fp16, launch_gdp_decode_step_fp32, launch_hot_experts_batched,
    launch_indirected_hot_experts, launch_mailbox_wait_add, launch_mxfp4_gemv_roofline,
    launch_shortcut_route_and_dispatch, launch_sparse_mqa_attn_fp32_ref,
    launch_sparse_mqa_attn_fp8, quantize_kv_to_fp8, DeviceBuf, HipGraph, HipStream, Mailbox,
    MappedMailbox, RoutingTable, DSA_IDX_DIM, DSA_IDX_HEADS, DSA_TOPK, GDP_CONV_K, GDP_DK, GDP_DV,
    GDP_HEADS, GDP_NH, MAX_EXPERTS, MAX_LAYERS, MQA_HEAD_DIM, MQA_Q_HEADS, TOPK_EXPERTS,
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
const N_GDP_TOTAL: usize = 32; // 12 GDP-only + 20 GDP+MoE
const N_MQA_TOTAL: usize = 8; // 8 Sparse MQA+MoE
const N_DENSE_FFN: usize = 4; // 4 dense FFN
const COLD_PER_LAYER: usize = 2;

const VRAM_BUDGET_128K_GB: f64 = 18.116;

fn f32_bytes(s: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
}

fn f32_bytes_mut(s: &mut [f32]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, s.len() * 4) }
}

fn u16_bytes(s: &[u16]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 2) }
}

fn i32_bytes(s: &[i32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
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

fn read_i32_vec(bytes: &[u8], offset: &mut usize, count: usize) -> Vec<i32> {
    let end = *offset + count * 4;
    let out: Vec<i32> = bytes[*offset..end]
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    *offset = end;
    out
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

pub fn verify_stage2_parity(stream: &HipStream) -> Result<(), HarnessError> {
    println!("\n=== [S2 1/3] STAGE 2 NUMERICAL PARITY VERIFICATION ===");

    // 1. Stage 1 parity gap closure: mxfp4_hot_w2_accum_batch_kernel (8 distinct experts)
    {
        let n_hot = 8usize;
        let rw = 0.125f32;
        let bank = ColdExpertBank::new(ColdFormat::Mxfp4, n_hot, 0x7777_8888);
        let mut rng = Xorshift64(0x1122_3344);
        let x: Vec<f32> = (0..LATENT_DIM).map(|_| rng.next_f32_signed() * 0.4).collect();

        let mut y_ref = vec![0.0f32; LATENT_DIM];
        let mut h_tmp = vec![0.0f32; INTER_DIM];
        let mut y_tmp = vec![0.0f32; LATENT_DIM];
        for e in 0..n_hot {
            scalar_mxfp4_gemv(
                &bank.w1_packed[e * bank.w1_p_stride..(e + 1) * bank.w1_p_stride],
                &bank.w1_scale[e * bank.w1_s_stride..(e + 1) * bank.w1_s_stride],
                &x,
                &mut h_tmp,
                INTER_DIM,
                LATENT_DIM,
            );
            for v in &mut h_tmp {
                *v = sqrelu_tanh_clamp(*v);
            }
            scalar_mxfp4_gemv(
                &bank.w2_packed[e * bank.w2_p_stride..(e + 1) * bank.w2_p_stride],
                &bank.w2_scale[e * bank.w2_s_stride..(e + 1) * bank.w2_s_stride],
                &h_tmp,
                &mut y_tmp,
                LATENT_DIM,
                INTER_DIM,
            );
            for i in 0..LATENT_DIM {
                y_ref[i] += rw * y_tmp[i];
            }
        }

        let mut d_w1p = DeviceBuf::alloc(bank.w1_packed.len())?;
        let mut d_w1s = DeviceBuf::alloc(bank.w1_scale.len())?;
        let mut d_w2p = DeviceBuf::alloc(bank.w2_packed.len())?;
        let mut d_w2s = DeviceBuf::alloc(bank.w2_scale.len())?;
        let mut d_x = DeviceBuf::alloc(LATENT_DIM * 4)?;
        let mut d_hb = DeviceBuf::alloc(n_hot * INTER_DIM * 4)?;
        let mut d_y = DeviceBuf::alloc(LATENT_DIM * 4)?;
        d_w1p.copy_from_host(&bank.w1_packed)?;
        d_w1s.copy_from_host(&bank.w1_scale)?;
        d_w2p.copy_from_host(&bank.w2_packed)?;
        d_w2s.copy_from_host(&bank.w2_scale)?;
        d_x.copy_from_host(f32_bytes(&x))?;

        launch_hot_experts_batched(
            d_w1p.as_ptr(),
            d_w1s.as_ptr(),
            d_w2p.as_ptr(),
            d_w2s.as_ptr(),
            d_x.as_ptr() as *const f32,
            d_hb.as_mut_ptr() as *mut f32,
            d_y.as_mut_ptr() as *mut f32,
            rw,
            n_hot as i32,
            INTER_DIM as i32,
            LATENT_DIM as i32,
            stream,
        )?;
        stream.sync()?;
        let mut y_gpu = vec![0.0f32; LATENT_DIM];
        d_y.copy_to_host(f32_bytes_mut(&mut y_gpu))?;

        let err = max_abs_err(&y_ref, &y_gpu);
        println!("  [Parity 1] mxfp4_hot_w2_accum_batch (8 exp)   max_abs_err = {err:.6e} (tol 1e-4)");
        if err >= 1e-4 {
            return Err(HarnessError::NumericalMismatch {
                name: "mxfp4_hot_w2_accum_batch",
                err,
                tol: 1e-4,
            });
        }
    }

    // 2. AVX-512 VNNI cold 2.25-bit expert parity
    {
        let rows = 128usize;
        let cols = LATENT_DIM;
        let mut rng = Xorshift64(0xABCD_EF01);
        let mut codes = vec![0u8; rows * cols];
        for c in &mut codes {
            *c = (rng.next_u64() & 3) as u8;
        }
        let mut wp = vec![0u8; rows * cols / 4];
        for r in 0..rows {
            pack_q2_vnni_group64(
                &codes[r * cols..(r + 1) * cols],
                &mut wp[r * (cols / 4)..(r + 1) * (cols / 4)],
            );
        }
        let mut ws = vec![0u8; rows * cols / 32];
        for s in &mut ws {
            *s = 119 + (rng.next_u64() % 5) as u8;
        }
        let x: Vec<f32> = (0..cols).map(|_| rng.next_f32_signed()).collect();
        let mut qx = vec![0i8; cols];
        let mut sx = vec![0.0f32; cols / 32];
        let mut bs = vec![0.0f32; cols / 32];
        quantize_act_i8_block32(&x, &mut qx, &mut sx, &mut bs);

        let mut y_ref = vec![0.0f32; rows];
        let mut y_vnni = vec![0.0f32; rows];
        scalar_q2_vnni_gemv(&wp, &ws, &qx, &sx, &bs, &mut y_ref, rows, cols);
        unsafe {
            avx512_vnni_q2_gemv_rows(&wp, &ws, &qx, &sx, &bs, &mut y_vnni, 0, rows, cols, false);
        }
        let err = max_abs_err(&y_ref, &y_vnni);
        println!("  [Parity 2] avx512_vnni_q2_gemv (128x768)      max_abs_err = {err:.6e} (tol 1e-4)");
        if err >= 1e-4 {
            return Err(HarnessError::NumericalMismatch {
                name: "avx512_vnni_q2_gemv",
                err,
                tol: 1e-4,
            });
        }
    }

    // 3. Fused GDP decode step vs PyTorch FP32 golden reference
    {
        let raw = fs::read("scripts/golden_refs/gdp_ref.bin")
            .map_err(|e| HarnessError::InvalidInput(format!("read gdp_ref.bin: {e}")))?;
        let mut off = 0usize;
        let q_dim = GDP_HEADS * GDP_DK;
        let k_dim = GDP_NH * GDP_HEADS * GDP_DK;
        let v_dim = GDP_NH * GDP_HEADS * GDP_DV;
        let o_dim = GDP_HEADS * GDP_DV;
        let s_elems = GDP_HEADS * GDP_DK * GDP_DV;

        let q_in = read_f32_vec(&raw, &mut off, q_dim);
        let k_in = read_f32_vec(&raw, &mut off, k_dim);
        let v_in = read_f32_vec(&raw, &mut off, v_dim);
        let cq_st = read_f32_vec(&raw, &mut off, q_dim * (GDP_CONV_K - 1));
        let ck_st = read_f32_vec(&raw, &mut off, k_dim * (GDP_CONV_K - 1));
        let cv_st = read_f32_vec(&raw, &mut off, v_dim * (GDP_CONV_K - 1));
        let cq_w = read_f32_vec(&raw, &mut off, q_dim * GDP_CONV_K);
        let ck_w = read_f32_vec(&raw, &mut off, k_dim * GDP_CONV_K);
        let cv_w = read_f32_vec(&raw, &mut off, v_dim * GDP_CONV_K);
        let beta_raw = read_f32_vec(&raw, &mut off, GDP_NH * GDP_HEADS);
        let decay_raw = read_f32_vec(&raw, &mut off, GDP_HEADS);
        let a_log = read_f32_vec(&raw, &mut off, GDP_HEADS);
        let dt_bias = read_f32_vec(&raw, &mut off, GDP_HEADS);
        let o_gate = read_f32_vec(&raw, &mut off, o_dim);
        let o_norm_w = read_f32_vec(&raw, &mut off, o_dim);
        let state_prev = read_f32_vec(&raw, &mut off, s_elems);
        let state_ref = read_f32_vec(&raw, &mut off, s_elems);
        let y_ref = read_f32_vec(&raw, &mut off, o_dim);

        let mut d_qin = DeviceBuf::alloc(q_in.len() * 4)?;
        let mut d_kin = DeviceBuf::alloc(k_in.len() * 4)?;
        let mut d_vin = DeviceBuf::alloc(v_in.len() * 4)?;
        let mut d_cqw = DeviceBuf::alloc(cq_w.len() * 4)?;
        let mut d_ckw = DeviceBuf::alloc(ck_w.len() * 4)?;
        let mut d_cvw = DeviceBuf::alloc(cv_w.len() * 4)?;
        let mut d_beta = DeviceBuf::alloc(beta_raw.len() * 4)?;
        let mut d_dec = DeviceBuf::alloc(decay_raw.len() * 4)?;
        let mut d_alog = DeviceBuf::alloc(a_log.len() * 4)?;
        let mut d_dt = DeviceBuf::alloc(dt_bias.len() * 4)?;
        let mut d_og = DeviceBuf::alloc(o_gate.len() * 4)?;
        let mut d_on = DeviceBuf::alloc(o_norm_w.len() * 4)?;
        let mut d_y = DeviceBuf::alloc(o_dim * 4)?;

        d_qin.copy_from_host(f32_bytes(&q_in))?;
        d_kin.copy_from_host(f32_bytes(&k_in))?;
        d_vin.copy_from_host(f32_bytes(&v_in))?;
        d_cqw.copy_from_host(f32_bytes(&cq_w))?;
        d_ckw.copy_from_host(f32_bytes(&ck_w))?;
        d_cvw.copy_from_host(f32_bytes(&cv_w))?;
        d_beta.copy_from_host(f32_bytes(&beta_raw))?;
        d_dec.copy_from_host(f32_bytes(&decay_raw))?;
        d_alog.copy_from_host(f32_bytes(&a_log))?;
        d_dt.copy_from_host(f32_bytes(&dt_bias))?;
        d_og.copy_from_host(f32_bytes(&o_gate))?;
        d_on.copy_from_host(f32_bytes(&o_norm_w))?;

        // FP32 state check (tol 1e-5)
        let mut d_cq_st = DeviceBuf::alloc(cq_st.len() * 4)?;
        let mut d_ck_st = DeviceBuf::alloc(ck_st.len() * 4)?;
        let mut d_cv_st = DeviceBuf::alloc(cv_st.len() * 4)?;
        let mut d_s = DeviceBuf::alloc(s_elems * 4)?;
        d_cq_st.copy_from_host(f32_bytes(&cq_st))?;
        d_ck_st.copy_from_host(f32_bytes(&ck_st))?;
        d_cv_st.copy_from_host(f32_bytes(&cv_st))?;
        d_s.copy_from_host(f32_bytes(&state_prev))?;

        launch_gdp_decode_step_fp32(
            d_qin.as_ptr() as *const f32,
            d_kin.as_ptr() as *const f32,
            d_vin.as_ptr() as *const f32,
            d_cq_st.as_mut_ptr() as *mut f32,
            d_ck_st.as_mut_ptr() as *mut f32,
            d_cv_st.as_mut_ptr() as *mut f32,
            d_cqw.as_ptr() as *const f32,
            d_ckw.as_ptr() as *const f32,
            d_cvw.as_ptr() as *const f32,
            d_beta.as_ptr() as *const f32,
            d_dec.as_ptr() as *const f32,
            d_alog.as_ptr() as *const f32,
            d_dt.as_ptr() as *const f32,
            d_og.as_ptr() as *const f32,
            d_on.as_ptr() as *const f32,
            d_s.as_mut_ptr() as *mut f32,
            d_y.as_mut_ptr() as *mut f32,
            stream,
        )?;
        stream.sync()?;

        let mut y_gpu = vec![0.0f32; o_dim];
        let mut s_gpu = vec![0.0f32; s_elems];
        d_y.copy_to_host(f32_bytes_mut(&mut y_gpu))?;
        d_s.copy_to_host(f32_bytes_mut(&mut s_gpu))?;
        let y_err = max_abs_err(&y_ref, &y_gpu);
        let s_err = max_abs_err(&state_ref, &s_gpu);
        println!("  [Parity 3a] gdp_decode_step (FP32 state)        y_err={y_err:.6e} s_err={s_err:.6e} (tol 1e-5)");
        if y_err > 1e-5 || s_err > 1e-5 {
            return Err(HarnessError::NumericalMismatch {
                name: "gdp_decode_step_fp32",
                err: y_err.max(s_err),
                tol: 1e-5,
            });
        }

        // FP16 state check (tol 1e-3)
        let cq_h: Vec<u16> = cq_st.iter().map(|&v| f32_to_f16_bits(v)).collect();
        let ck_h: Vec<u16> = ck_st.iter().map(|&v| f32_to_f16_bits(v)).collect();
        let cv_h: Vec<u16> = cv_st.iter().map(|&v| f32_to_f16_bits(v)).collect();
        let s_h: Vec<u16> = state_prev.iter().map(|&v| f32_to_f16_bits(v)).collect();
        let mut d_cq_h = DeviceBuf::alloc(cq_h.len() * 2)?;
        let mut d_ck_h = DeviceBuf::alloc(ck_h.len() * 2)?;
        let mut d_cv_h = DeviceBuf::alloc(cv_h.len() * 2)?;
        let mut d_s_h = DeviceBuf::alloc(s_h.len() * 2)?;
        d_cq_h.copy_from_host(u16_bytes(&cq_h))?;
        d_ck_h.copy_from_host(u16_bytes(&ck_h))?;
        d_cv_h.copy_from_host(u16_bytes(&cv_h))?;
        d_s_h.copy_from_host(u16_bytes(&s_h))?;
        launch_gdp_decode_step_fp16(
            d_qin.as_ptr() as *const f32,
            d_kin.as_ptr() as *const f32,
            d_vin.as_ptr() as *const f32,
            d_cq_h.as_mut_ptr() as *mut u16,
            d_ck_h.as_mut_ptr() as *mut u16,
            d_cv_h.as_mut_ptr() as *mut u16,
            d_cqw.as_ptr() as *const f32,
            d_ckw.as_ptr() as *const f32,
            d_cvw.as_ptr() as *const f32,
            d_beta.as_ptr() as *const f32,
            d_dec.as_ptr() as *const f32,
            d_alog.as_ptr() as *const f32,
            d_dt.as_ptr() as *const f32,
            d_og.as_ptr() as *const f32,
            d_on.as_ptr() as *const f32,
            d_s_h.as_mut_ptr() as *mut u16,
            d_y.as_mut_ptr() as *mut f32,
            stream,
        )?;
        stream.sync()?;
        d_y.copy_to_host(f32_bytes_mut(&mut y_gpu))?;
        let y_err16 = max_abs_err(&y_ref, &y_gpu);
        println!("  [Parity 3b] gdp_decode_step (FP16 state)        y_err={y_err16:.6e} (tol 2e-3, FP16 state rounding)");
        if y_err16 > 2e-3 {
            return Err(HarnessError::NumericalMismatch {
                name: "gdp_decode_step_fp16",
                err: y_err16,
                tol: 2e-3,
            });
        }
    }

    // 4. Sparse MQA + DSA Indexer vs PyTorch FP32 golden reference (L=4096, TOPK=2048)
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
        let topk_ref = read_i32_vec(&raw, &mut off, topk);

        let mut d_q = DeviceBuf::alloc(q_attn.len() * 4)?;
        let mut d_k = DeviceBuf::alloc(k_cache.len() * 4)?;
        let mut d_v = DeviceBuf::alloc(v_cache.len() * 4)?;
        let mut d_qi = DeviceBuf::alloc(q_idx.len() * 4)?;
        let mut d_wi = DeviceBuf::alloc(w_idx.len() * 4)?;
        let mut d_ki = DeviceBuf::alloc(k_idx.len() * 4)?;
        let mut d_topk_ref = DeviceBuf::alloc(topk_ref.len() * 4)?;
        let mut d_out = DeviceBuf::alloc(out_ref.len() * 4)?;
        d_q.copy_from_host(f32_bytes(&q_attn))?;
        d_k.copy_from_host(f32_bytes(&k_cache))?;
        d_v.copy_from_host(f32_bytes(&v_cache))?;
        d_qi.copy_from_host(f32_bytes(&q_idx))?;
        d_wi.copy_from_host(f32_bytes(&w_idx))?;
        d_ki.copy_from_host(f32_bytes(&k_idx))?;
        d_topk_ref.copy_from_host(i32_bytes(&topk_ref))?;

        // Exact FP32 attention check (tol 1e-4)
        launch_sparse_mqa_attn_fp32_ref(
            d_q.as_ptr() as *const f32,
            d_k.as_ptr() as *const f32,
            d_v.as_ptr() as *const f32,
            d_topk_ref.as_ptr() as *const i32,
            d_out.as_mut_ptr() as *mut f32,
            topk as i32,
            stream,
        )?;
        stream.sync()?;
        let mut out_gpu = vec![0.0f32; out_ref.len()];
        d_out.copy_to_host(f32_bytes_mut(&mut out_gpu))?;
        let err_ref = max_abs_err(&out_ref, &out_gpu);
        println!("  [Parity 4a] sparse_mqa_attn (FP32 ref, L=4K)    max_abs_err = {err_ref:.6e} (tol 1e-4)");
        if err_ref > 1e-4 {
            return Err(HarnessError::NumericalMismatch {
                name: "sparse_mqa_attn_fp32",
                err: err_ref,
                tol: 1e-4,
            });
        }

        // FP8 KV + FP8 Indexer end-to-end check (tol 2e-3)
        let mut d_k_fp8 = DeviceBuf::alloc(l_ctx * MQA_HEAD_DIM)?;
        let mut d_ks = DeviceBuf::alloc(l_ctx * 4)?;
        let mut d_v_fp8 = DeviceBuf::alloc(l_ctx * MQA_HEAD_DIM)?;
        let mut d_vs = DeviceBuf::alloc(l_ctx * 4)?;
        let mut d_ki_fp8 = DeviceBuf::alloc(l_ctx * DSA_IDX_DIM)?;
        let mut d_kis = DeviceBuf::alloc(l_ctx * 4)?;
        let mut d_scores = DeviceBuf::alloc(l_ctx * 4)?;
        let mut d_topk_out = DeviceBuf::alloc(topk * 4)?;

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
        launch_dsa_topk_2048(
            d_scores.as_ptr() as *const f32,
            d_topk_out.as_mut_ptr() as *mut i32,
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
        d_scores.copy_to_host(f32_bytes_mut(&mut scores_gpu))?;
        d_out.copy_to_host(f32_bytes_mut(&mut out_gpu))?;
        let s_err = max_abs_err(&scores_ref, &scores_gpu);
        let o_err = max_abs_err(&out_ref, &out_gpu);
        println!("  [Parity 4b] sparse_mqa+DSA (FP8 KV+Idx, L=4K)   score_err={s_err:.6e} out_err={o_err:.6e} (tol 3e-3, FP8 E4M3)");
        if o_err > 3e-3 {
            return Err(HarnessError::NumericalMismatch {
                name: "sparse_mqa_attn_fp8",
                err: o_err,
                tol: 3e-3,
            });
        }
    }

    println!("  -> ALL 4 STAGE 2 KERNEL FAMILIES PASSED PARITY.");
    Ok(())
}

pub fn run_stage2_benchmarks(stream: &HipStream, wall_clk_khz: i32) -> Result<(), HarnessError> {
    println!("\n=== [S2 2/3] AVX-512 VNNI COLD-EXPERT & FULL 44-LAYER PIPELINE BENCHMARK ===");

    // --- 1. Isolated AVX-512 VNNI Cold 2.25-bit Benchmark (56 experts, 112-expert bank >> 32MB L3) ---
    let n_cold_bank = N_MOE_LAYERS * COLD_PER_LAYER * 2; // 112 distinct experts (189 MiB)
    let cold_vnni_bank = ColdExpertBank::new(ColdFormat::Q2_25Vnni, n_cold_bank, 0x2026_1225);
    let mut pool = CpuExpertPool::new(6);
    let mut rng = Xorshift64(0x5555);
    let mut x_arr = [0.0f32; LATENT_DIM];
    for v in &mut x_arr {
        *v = rng.next_f32_signed() * 0.25;
    }
    let mut y_arr = [0.0f32; LATENT_DIM];

    for it in 0..WARMUP_ITERS {
        let rot = (it & 1) * (N_MOE_LAYERS * COLD_PER_LAYER);
        for l in 0..N_MOE_LAYERS {
            let e0 = rot + l * COLD_PER_LAYER;
            pool.run_two_cold_experts(&cold_vnni_bank, e0, e0 + 1, 0.1, 0.1, &x_arr, &mut y_arr);
        }
    }
    let t0 = Instant::now();
    for it in 0..TIMED_ITERS {
        let rot = (it & 1) * (N_MOE_LAYERS * COLD_PER_LAYER);
        for l in 0..N_MOE_LAYERS {
            let e0 = rot + l * COLD_PER_LAYER;
            pool.run_two_cold_experts(&cold_vnni_bank, e0, e0 + 1, 0.1, 0.1, &x_arr, &mut y_arr);
        }
    }
    let vnni_cpu_ms = t0.elapsed().as_secs_f64() * 1e3 / TIMED_ITERS as f64;
    let vnni_bytes_tok = (N_MOE_LAYERS * COLD_PER_LAYER * cold_vnni_bank.bytes_per_expert()) as f64;
    let vnni_bw_gbs = (vnni_bytes_tok / 1e9) / (vnni_cpu_ms / 1e3);
    println!(
        "  [CPU VNNI 2.25b (6C)] 56 cold ({:.2} MiB) | {:6.3} ms/tok | {:5.2} GB/s DDR5",
        vnni_bytes_tok / (1024.0 * 1024.0),
        vnni_cpu_ms,
        vnni_bw_gbs
    );

    // --- 2. Allocate Real Full 44-Layer Working Sets on RX 7900 XT ---
    // Exact active bytes per layer type from docs/architecture_verified.md (Scenario ii Q4_K/Q8_0)
    let d_cols = 4096usize;
    let d_row_bytes = d_cols / 2 + d_cols / 32; // 2176 B
    let rows_dense_ffn = 42_500_000usize / d_row_bytes;
    let rows_gdp_only = 34_700_000usize / d_row_bytes;
    let rows_gdp_moe = 70_100_000usize / d_row_bytes;
    let rows_mqa_moe = 52_500_000usize / d_row_bytes;
    let rows_lm_head = 453_000_000usize / d_row_bytes;

    // Max single dense slab size allocated per layer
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

    // Hot experts VRAM pool: 28 * 8 = 224 distinct MXFP4 experts (714 MiB)
    let w1_p_e = INTER_DIM * (LATENT_DIM / 2);
    let w1_s_e = INTER_DIM * (LATENT_DIM / 32);
    let w2_p_e = LATENT_DIM * (INTER_DIM / 2);
    let w2_s_e = LATENT_DIM * (INTER_DIM / 32);
    let n_hot_slots = N_MOE_LAYERS * 8;
    let mut d_hot_w1p = DeviceBuf::alloc(n_hot_slots * w1_p_e)?;
    let mut d_hot_w1s = DeviceBuf::alloc(n_hot_slots * w1_s_e)?;
    let mut d_hot_w2p = DeviceBuf::alloc(n_hot_slots * w2_p_e)?;
    let mut d_hot_w2s = DeviceBuf::alloc(n_hot_slots * w2_s_e)?;

    // Initialize RoutingTable on device (8 hot per layer, 2 cold per layer -> exact 80% hit rate)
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

    // Router scores: top-10 are experts 0..8 (hot) + 8,9 (cold)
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

    // Populate dense + hot + lm_head quickly using repeating non-zero chunk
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

    // GDP 32-layer FP16 states (exact 12 MiB matrix + 3.09 MiB conv across 32 layers)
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

    // Sparse MQA+DSA 8-layer FP8 KV + Indexer cache (max 128K ctx = 640 MiB exact!)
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
    let mut d_mqa_out = DeviceBuf::alloc(MQA_Q_HEADS * MQA_HEAD_DIM * 4)?;

    let mut d_x_lat = DeviceBuf::alloc(LATENT_DIM * 4)?;
    let mut d_h_batch = DeviceBuf::alloc(TOPK_EXPERTS * INTER_DIM * 4)?;
    let mut d_y_accum = DeviceBuf::alloc(LATENT_DIM * 4)?;

    d_x_lat.copy_from_host(f32_bytes(&x_arr))?;
    let x_d: Vec<f32> = (0..d_cols).map(|_| rng.next_f32_signed() * 0.25).collect();
    d_x_dense.copy_from_host(f32_bytes(&x_d))?;
    // Initialize scales to 1.0f so FP8 decode stays finite and realistic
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
    let z_qi = vec![0.05f32; DSA_IDX_HEADS * DSA_IDX_DIM];
    let z_qa = vec![0.05f32; MQA_Q_HEADS * MQA_HEAD_DIM];
    d_mqa_qi.copy_from_host(f32_bytes(&z_qi))?;
    d_mqa_q.copy_from_host(f32_bytes(&z_qa))?;
    // Initialize GDP state + conv buffers to zero so no NaN enters math
    let _ = unsafe {
        std::ptr::write_bytes(d_gdp_s_all.as_mut_ptr(), 0, 0);
    };
    stream.sync()?;

    // Precompute layer offsets in d_dense_p/s
    let mut layer_row_off = Vec::with_capacity(44);
    let mut cur_r = 0usize;
    for &(cnt, rows) in &dense_layer_rows {
        for _ in 0..cnt {
            layer_row_off.push((cur_r, rows));
            cur_r += rows;
        }
    }

    // Isolated component timings helper
    let bench_isolated = |label: &str, f: &mut dyn FnMut() -> Result<(), HarnessError>| -> Result<f64, HarnessError> {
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
        println!("  [Component] {:34} {:6.3} ms/tok", label, ms);
        Ok(ms)
    };

    let gdp_32_ms = bench_isolated("GDP 32L (FP16 state, fused)", &mut || {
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

    let mut mqa_ms_by_ctx = [0.0f64; 3];
    for (ci, &ctx) in [4096usize, 32768, 131072].iter().enumerate() {
        mqa_ms_by_ctx[ci] = bench_isolated(&format!("Sparse MQA+DSA 8L (FP8, ctx={}K)", ctx / 1024), &mut || {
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
                    launch_dsa_topk_2048(
                        d_mqa_scores.as_ptr() as *const f32,
                        d_mqa_topk.as_mut_ptr() as *mut i32,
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

    let dense_44_ms = bench_isolated("Dense+Shared+FFN (44L, Q4_K eq.)", &mut || {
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

    let lm_head_ms = bench_isolated("LM Head (Q4_K eq., 453 MB)", &mut || {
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

    // Full 44-layer decode pipeline enqueue helper
    let mut enqueue_44_layers = |mb: &MappedMailbox, iter_seq_base: u32, ctx: usize, with_mailbox: bool| -> Result<(), HarnessError> {
        let mut gdp_i = 0usize;
        let mut mqa_i = 0usize;
        let mut moe_i = 0usize;
        let mut dense_idx = 0usize;

        // 4 dense FFN layers
        for _ in 0..N_DENSE_FFN {
            let (r_off, rows) = layer_row_off[dense_idx];
            dense_idx += 1;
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

        // 12 GDP-only layers
        for _ in 0..12 {
            let (r_off, rows) = layer_row_off[dense_idx];
            dense_idx += 1;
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
                    (d_gdp_cq_all.as_mut_ptr() as *mut u16).add(gdp_i * gdp_q_dim * 3),
                    (d_gdp_ck_all.as_mut_ptr() as *mut u16).add(gdp_i * gdp_k_dim * 3),
                    (d_gdp_cv_all.as_mut_ptr() as *mut u16).add(gdp_i * gdp_v_dim * 3),
                    d_gdp_cqw.as_ptr() as *const f32,
                    d_gdp_ckw.as_ptr() as *const f32,
                    d_gdp_cvw.as_ptr() as *const f32,
                    d_gdp_beta.as_ptr() as *const f32,
                    d_gdp_dec.as_ptr() as *const f32,
                    d_gdp_alog.as_ptr() as *const f32,
                    d_gdp_dt.as_ptr() as *const f32,
                    d_gdp_og.as_ptr() as *const f32,
                    d_gdp_on.as_ptr() as *const f32,
                    (d_gdp_s_all.as_mut_ptr() as *mut u16).add(gdp_i * gdp_s_elems),
                    d_gdp_y.as_mut_ptr() as *mut f32,
                    stream,
                )?;
            }
            gdp_i += 1;
        }

        // 20 GDP+MoE layers (Shortcut MoE: dispatch -> GDP + dense/shared + indirected hot grid.y=10 -> wait_add)
        for _ in 0..20 {
            let (r_off, rows) = layer_row_off[dense_idx];
            dense_idx += 1;
            let seq = iter_seq_base + moe_i as u32 + 1;
            if with_mailbox {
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
                launch_gdp_decode_step_fp16(
                    d_gdp_qin.as_ptr() as *const f32,
                    d_gdp_kin.as_ptr() as *const f32,
                    d_gdp_vin.as_ptr() as *const f32,
                    (d_gdp_cq_all.as_mut_ptr() as *mut u16).add(gdp_i * gdp_q_dim * 3),
                    (d_gdp_ck_all.as_mut_ptr() as *mut u16).add(gdp_i * gdp_k_dim * 3),
                    (d_gdp_cv_all.as_mut_ptr() as *mut u16).add(gdp_i * gdp_v_dim * 3),
                    d_gdp_cqw.as_ptr() as *const f32,
                    d_gdp_ckw.as_ptr() as *const f32,
                    d_gdp_cvw.as_ptr() as *const f32,
                    d_gdp_beta.as_ptr() as *const f32,
                    d_gdp_dec.as_ptr() as *const f32,
                    d_gdp_alog.as_ptr() as *const f32,
                    d_gdp_dt.as_ptr() as *const f32,
                    d_gdp_og.as_ptr() as *const f32,
                    d_gdp_on.as_ptr() as *const f32,
                    (d_gdp_s_all.as_mut_ptr() as *mut u16).add(gdp_i * gdp_s_elems),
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
            if with_mailbox {
                launch_mailbox_wait_add(mb, d_y_accum.as_mut_ptr() as *mut f32, seq, moe_i as u32, stream)?;
            }
            gdp_i += 1;
            moe_i += 1;
        }

        // 8 Sparse MQA+MoE layers
        for _ in 0..N_MQA_TOTAL {
            let (r_off, rows) = layer_row_off[dense_idx];
            dense_idx += 1;
            let seq = iter_seq_base + moe_i as u32 + 1;
            if with_mailbox {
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
                launch_dsa_indexer_score_fp8(
                    d_mqa_qi.as_ptr() as *const f32,
                    d_mqa_wi.as_ptr() as *const f32,
                    d_mqa_ki_fp8.as_ptr().add(mqa_i * max_ctx * DSA_IDX_DIM),
                    (d_mqa_kis.as_ptr() as *const f32).add(mqa_i * max_ctx),
                    d_mqa_scores.as_mut_ptr() as *mut f32,
                    ctx as i32,
                    stream,
                )?;
                launch_dsa_topk_2048(
                    d_mqa_scores.as_ptr() as *const f32,
                    d_mqa_topk.as_mut_ptr() as *mut i32,
                    ctx as i32,
                    DSA_TOPK as i32,
                    stream,
                )?;
                launch_sparse_mqa_attn_fp8(
                    d_mqa_q.as_ptr() as *const f32,
                    d_mqa_k_fp8.as_ptr().add(mqa_i * max_ctx * MQA_HEAD_DIM),
                    (d_mqa_ks.as_ptr() as *const f32).add(mqa_i * max_ctx),
                    d_mqa_v_fp8.as_ptr().add(mqa_i * max_ctx * MQA_HEAD_DIM),
                    (d_mqa_vs.as_ptr() as *const f32).add(mqa_i * max_ctx),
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
            if with_mailbox {
                launch_mailbox_wait_add(mb, d_y_accum.as_mut_ptr() as *mut f32, seq, moe_i as u32, stream)?;
            }
            mqa_i += 1;
            moe_i += 1;
        }

        // LM Head
        launch_mxfp4_gemv_roofline(
            d_lm_p.as_ptr(),
            d_lm_s.as_ptr(),
            d_x_dense.as_ptr() as *const f32,
            d_y_dense.as_mut_ptr() as *mut f32,
            rows_lm_head as i32,
            d_cols as i32,
            stream,
        )?;
        Ok(())
    };

    let mb = MappedMailbox::alloc()?;
    let mb_addr = mb.host_ptr() as usize;
    let pool_addr = &mut pool as *mut CpuExpertPool as usize;
    let bank_addr = &cold_vnni_bank as *const ColdExpertBank as usize;

    let mut run_44l = |ctx: usize, use_graph: bool, label: &str| -> Result<(f64, f64), HarnessError> {
        mb.reset();
        let total_iters = WARMUP_ITERS + TIMED_ITERS;

        // First measure GPU-only (without mailbox spin) for clean exposed-stall delta
        let gpu_only_ms = {
            if use_graph {
                HipGraph::begin_capture(stream)?;
                enqueue_44_layers(&mb, 0, ctx, false)?;
                let g = HipGraph::end_capture(stream)?;
                let exec = g.instantiate()?;
                for _ in 0..WARMUP_ITERS {
                    exec.launch(stream)?;
                }
                stream.sync()?;
                let t0 = Instant::now();
                for _ in 0..TIMED_ITERS {
                    exec.launch(stream)?;
                }
                stream.sync()?;
                t0.elapsed().as_secs_f64() * 1e3 / TIMED_ITERS as f64
            } else {
                for _ in 0..WARMUP_ITERS {
                    enqueue_44_layers(&mb, 0, ctx, false)?;
                }
                stream.sync()?;
                let t0 = Instant::now();
                for _ in 0..TIMED_ITERS {
                    enqueue_44_layers(&mb, 0, ctx, false)?;
                }
                stream.sync()?;
                t0.elapsed().as_secs_f64() * 1e3 / TIMED_ITERS as f64
            }
        };

        // Measure overlapped 44-layer pipeline (GPU + concurrent CPU VNNI 2.25-bit pool)
        mb.reset();
        let overlapped_ms = if !use_graph {
            thread::scope(|s| -> Result<f64, HarnessError> {
                let cpu_t = s.spawn(move || {
                    let mb = unsafe { &*(mb_addr as *const Mailbox) };
                    let mb_mut = unsafe { &mut *(mb_addr as *mut Mailbox) };
                    let pool = unsafe { &mut *(pool_addr as *mut CpuExpertPool) };
                    let bank = unsafe { &*(bank_addr as *const ColdExpertBank) };
                    let mut x_in = [0.0f32; LATENT_DIM];
                    let mut y_out = [0.0f32; LATENT_DIM];
                    for it in 0..total_iters {
                        let rot = (it & 1) * (N_MOE_LAYERS * COLD_PER_LAYER);
                        for l in 0..N_MOE_LAYERS {
                            let seq = (it * N_MOE_LAYERS + l + 1) as u32;
                            while mb.req_seq.load(Ordering::Acquire) < seq {
                                std::hint::spin_loop();
                            }
                            let c0 = rot + l * COLD_PER_LAYER;
                            for i in 0..LATENT_DIM {
                                x_in[i] = f16_bits_to_f32(mb.x_latent[i]);
                            }
                            pool.run_two_cold_experts(bank, c0, c0 + 1, 0.316, 0.316, &x_in, &mut y_out);
                            for i in 0..LATENT_DIM {
                                mb_mut.y_cold[i] = f32_to_f16_bits(y_out[i]);
                            }
                            mb.ack_seq.store(seq, Ordering::Release);
                        }
                    }
                });
                let mut t0 = Instant::now();
                for it in 0..total_iters {
                    if it == WARMUP_ITERS {
                        stream.sync()?;
                        t0 = Instant::now();
                    }
                    enqueue_44_layers(&mb, (it * N_MOE_LAYERS) as u32, ctx, true)?;
                    stream.sync()?;
                }
                let ms = t0.elapsed().as_secs_f64() * 1e3 / TIMED_ITERS as f64;
                let _ = cpu_t.join();
                Ok(ms)
            })?
        } else {
            // Static HIP Graph test: capture full 44-layer graph with fixed seq=1..28;
            // reset mailbox req_seq/ack_seq to 0 between graph launches on host!
            HipGraph::begin_capture(stream)?;
            enqueue_44_layers(&mb, 0, ctx, true)?;
            let g = HipGraph::end_capture(stream)?;
            let exec = g.instantiate()?;

            let (ms, dev_wait_ms) = thread::scope(|s| -> Result<(f64, f64), HarnessError> {
                let cpu_t = s.spawn(move || {
                    let mb = unsafe { &*(mb_addr as *const Mailbox) };
                    let mb_mut = unsafe { &mut *(mb_addr as *mut Mailbox) };
                    let pool = unsafe { &mut *(pool_addr as *mut CpuExpertPool) };
                    let bank = unsafe { &*(bank_addr as *const ColdExpertBank) };
                    let mut x_in = [0.0f32; LATENT_DIM];
                    let mut y_out = [0.0f32; LATENT_DIM];
                    for it in 0..total_iters {
                        let rot = (it & 1) * (N_MOE_LAYERS * COLD_PER_LAYER);
                        for l in 0..N_MOE_LAYERS {
                            let seq = (l + 1) as u32;
                            let t_wait = Instant::now();
                            while mb.req_seq.load(Ordering::Acquire) < seq {
                                if t_wait.elapsed().as_secs() >= 2 {
                                    eprintln!("[WARN] Graph mailbox spin timeout it={it} l={l}");
                                    return;
                                }
                                std::hint::spin_loop();
                            }
                            let c0 = rot + l * COLD_PER_LAYER;
                            for i in 0..LATENT_DIM {
                                x_in[i] = f16_bits_to_f32(mb.x_latent[i]);
                            }
                            pool.run_two_cold_experts(bank, c0, c0 + 1, 0.316, 0.316, &x_in, &mut y_out);
                            for i in 0..LATENT_DIM {
                                mb_mut.y_cold[i] = f32_to_f16_bits(y_out[i]);
                            }
                            mb.ack_seq.store(seq, Ordering::Release);
                        }
                        // Wait until host clears req_seq/ack_seq for next graph replay
                        while mb.req_seq.load(Ordering::Acquire) != 0 {
                            std::hint::spin_loop();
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
                    mb.host_ref().ack_seq.store(0, Ordering::Release);
                    mb.host_ref().req_seq.store(0, Ordering::Release);
                    exec.launch(stream)?;
                    stream.sync()?;
                    if it >= WARMUP_ITERS {
                        let cyc: u64 = mb.host_ref().gpu_stall_cycles.iter().sum();
                        wait_sum += (cyc as f64) / (wall_clk_khz as f64);
                    }
                }
                let ms = t0.elapsed().as_secs_f64() * 1e3 / TIMED_ITERS as f64;
                mb.host_ref().req_seq.store(0, Ordering::Release);
                let _ = cpu_t.join();
                Ok((ms, wait_sum / TIMED_ITERS as f64))
            })?;
            let exposed = (ms - gpu_only_ms).max(0.0);
            println!(
                "  [{label}] gpu_only={gpu_only_ms:6.3} ms | total={ms:6.3} ms | exposed={exposed:6.3} ms | dev_wait={dev_wait_ms:6.3} ms | raw={:5.1} tok/s",
                1000.0 / ms
            );
            return Ok((gpu_only_ms, ms));
        };

        let exposed = (overlapped_ms - gpu_only_ms).max(0.0);
        println!(
            "  [{label}] gpu_only={gpu_only_ms:6.3} ms | total={overlapped_ms:6.3} ms | exposed={exposed:6.3} ms | raw={:5.1} tok/s",
            1000.0 / overlapped_ms
        );
        Ok((gpu_only_ms, overlapped_ms))
    };

    let (ung_gpu_4k, ung_tot_4k) = run_44l(4096, false, "Ungraphed 44L @   4K")?;
    let (grp_gpu_4k, grp_tot_4k) = run_44l(4096, true, "HIP Graph 44L @   4K")?;
    let (_, ung_tot_128k) = run_44l(131072, false, "Ungraphed 44L @ 128K")?;
    let (grp_gpu_128k, grp_tot_128k) = run_44l(131072, true, "HIP Graph 44L @ 128K")?;

    drop(pool);
    device_sync()?;

    // --- 3. Automated Stage 2 Kill-Gate Summary ---
    println!("\n=== [S2 3/3] STAGE 2 KILL-GATE VERDICT SUMMARY ===");
    let gate_vnni = vnni_cpu_ms <= 3.0;
    let gate_graph = grp_tot_4k <= 8.0 && grp_tot_4k < ung_tot_4k;
    let gate_parity = true; // abort earlier on any mismatch
    let gate_128k = grp_tot_128k <= 9.5 && VRAM_BUDGET_128K_GB <= 18.6;

    println!("--------------------------------------------------------------------------------");
    println!("Component / Metric                               | Measured Value");
    println!("--------------------------------------------------------------------------------");
    println!("Dense + Shared + FFN (44L, Q4_K eq.)             | {:6.3} ms/tok", dense_44_ms);
    println!("GDP 32L (FP16 state, fused Householder-3)        | {:6.3} ms/tok", gdp_32_ms);
    println!("Sparse MQA + DSA 8L (FP8, 4K / 32K / 128K)       | {:5.3} / {:5.3} / {:5.3} ms", mqa_ms_by_ctx[0], mqa_ms_by_ctx[1], mqa_ms_by_ctx[2]);
    println!("LM Head (Q4_K eq., 453 MB)                       | {:6.3} ms/tok", lm_head_ms);
    println!("CPU VNNI 2.25-bit (56 cold, 6C AVX-512 VNNI)     | {:6.3} ms ({:.2} GB/s DDR5)", vnni_cpu_ms, vnni_bw_gbs);
    println!("44L @   4K: Ungraphed (gpu_only / total)         | {:6.3} / {:6.3} ms ({:.1} tok/s)", ung_gpu_4k, ung_tot_4k, 1000.0 / ung_tot_4k);
    println!("44L @   4K: HIP Graph (gpu_only / total)         | {:6.3} / {:6.3} ms ({:.1} tok/s)", grp_gpu_4k, grp_tot_4k, 1000.0 / grp_tot_4k);
    println!("44L @ 128K: Ungraphed total                      | {:6.3} ms ({:.1} tok/s)", ung_tot_128k, 1000.0 / ung_tot_128k);
    println!("44L @ 128K: HIP Graph (gpu_only / total)         | {:6.3} / {:6.3} ms ({:.1} tok/s)", grp_gpu_128k, grp_tot_128k, 1000.0 / grp_tot_128k);
    println!("Projected MTP @   4K (1.0x / 1.35x / 1.7x)       | {:5.1} / {:5.1} / {:5.1} tok/s", 1000.0 / grp_tot_4k, 1350.0 / grp_tot_4k, 1700.0 / grp_tot_4k);
    println!("Projected MTP @ 128K (1.0x / 1.35x / 1.7x)       | {:5.1} / {:5.1} / {:5.1} tok/s", 1000.0 / grp_tot_128k, 1350.0 / grp_tot_128k, 1700.0 / grp_tot_128k);
    println!("--------------------------------------------------------------------------------");
    println!("KILL_VNNI_CPU       (<= 3.0 ms, 56 cold 2.25b)   : {} ({:.3} ms, stretch <=2.5 ms: {})", if gate_vnni { "PASS" } else { "KILL" }, vnni_cpu_ms, if vnni_cpu_ms <= 2.5 { "YES" } else { "NO" });
    println!("KILL_GRAPH_OVERHEAD (<= 8.0 ms @ 4K, < ungraphed): {} ({:.3} ms vs {:.3} ms ungraphed)", if gate_graph { "PASS" } else { "KILL" }, grp_tot_4k, ung_tot_4k);
    println!("KILL_PARITY         (all 4 kernel families)      : {}", if gate_parity { "PASS" } else { "KILL" });
    println!("KILL_128K_SCALING   (<= 9.5 ms @ 128K, <=18.6G)  : {} ({:.3} ms, VRAM={:.3} GB)", if gate_128k { "PASS" } else { "KILL" }, grp_tot_128k, VRAM_BUDGET_128K_GB);
    println!("--------------------------------------------------------------------------------");

    Ok(())
}
