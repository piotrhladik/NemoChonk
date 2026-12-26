mod cpu_avx512;
mod error;
mod hip_ffi;
mod quant;
mod stage2;
mod stage2_5;
mod stage2_6;

use crate::cpu_avx512::{ColdExpertBank, ColdFormat, CpuExpertPool, INTER_DIM, LATENT_DIM};
use crate::error::HarnessError;
use crate::hip_ffi::{
    device_sync, init_device, launch_dram_bw_probe, launch_expert_w1_sqrelu,
    launch_expert_w2_accum, launch_hot_experts_batched, launch_mailbox_signal,
    launch_mailbox_wait_add, launch_mxfp4_gemv_roofline, DeviceBuf, HipStream, MappedMailbox,
    PinnedBuf, MAX_LAYERS,
};
use crate::quant::{
    f16_bits_to_f32, f32_to_f16_bits, fill_random_mxfp4, scalar_mxfp4_gemv, scalar_q2_gemv,
    sqrelu_tanh_clamp, Xorshift64,
};
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Instant;

const N_LAYERS: usize = MAX_LAYERS; // 28 MoE layers
const HOT_PER_LAYER: usize = 8; // 80% hit rate at top_k=10
const COLD_PER_LAYER: usize = 2; // 20% miss rate -> 56 cold experts/token
const WARMUP_ITERS: usize = 10;
const TIMED_ITERS: usize = 50;

// Verified Scenario (ii) bytes from docs/architecture_verified.md
const SCENARIO_II_VRAM_WEIGHTS_GB: f64 = 17.283;
const SCENARIO_II_VRAM_TOTAL_128K_GB: f64 = 18.116; // +GDP 27MiB + 128K FP8 KV/Idx 640MiB + 128MiB ws
const SCENARIO_II_RAM_TOTAL_GB: f64 = 18.663; // 70% cold 2.25-bit + MTP cold 2.25-bit

// Dense bytes inside the 28-layer overlap window (Scenario ii: 3.204 - 0.749 hot - 0.453 LM head)
const DENSE_PER_LAYER_TARGET_BYTES: usize = 71_500_000;
const LM_HEAD_TARGET_BYTES: usize = 453_000_000;

fn run_numerical_verification(stream: &HipStream) -> Result<(), HarnessError> {
    println!("\n=== [1/4] NUMERICAL CORRECTNESS VERIFICATION ===");

    let mut rng = Xorshift64(0xCAFE_BABE_1234_5678);
    let x_lat: Vec<f32> = (0..LATENT_DIM).map(|_| rng.next_f32_signed() * 0.5).collect();

    // Test 1: HIP MXFP4 roofline kernel (rows=128, cols=4096) vs scalar FP32
    {
        let rows = 128usize;
        let cols = 4096usize;
        let mut wp = vec![0u8; rows * cols / 2];
        let mut ws = vec![0u8; rows * cols / 32];
        fill_random_mxfp4(&mut wp, &mut ws, 11);
        let x: Vec<f32> = (0..cols).map(|_| rng.next_f32_signed() * 0.5).collect();
        let mut y_ref = vec![0.0f32; rows];
        scalar_mxfp4_gemv(&wp, &ws, &x, &mut y_ref, rows, cols);

        let mut d_wp = DeviceBuf::alloc(wp.len())?;
        let mut d_ws = DeviceBuf::alloc(ws.len())?;
        let mut d_x = DeviceBuf::alloc(cols * 4)?;
        let mut d_y = DeviceBuf::alloc(rows * 4)?;
        d_wp.copy_from_host(&wp)?;
        d_ws.copy_from_host(&ws)?;
        d_x.copy_from_host(bytemuck_f32_to_bytes(&x))?;
        launch_mxfp4_gemv_roofline(
            d_wp.as_ptr(),
            d_ws.as_ptr(),
            d_x.as_ptr() as *const f32,
            d_y.as_mut_ptr() as *mut f32,
            rows as i32,
            cols as i32,
            stream,
        )?;
        stream.sync()?;
        let mut y_gpu = vec![0.0f32; rows];
        d_y.copy_to_host(bytemuck_f32_to_bytes_mut(&mut y_gpu))?;

        let err = max_abs_err(&y_ref, &y_gpu);
        println!("  HIP MXFP4 roofline GEMV (128x4096)  max_abs_err = {err:.6e} (tol 1e-4)");
        if err >= 1e-4 {
            return Err(HarnessError::NumericalMismatch {
                name: "hip_mxfp4_roofline",
                err,
                tol: 1e-4,
            });
        }
    }

    // Test 2: HIP & AVX-512 MXFP4 expert (w1_sqrelu [4096, 768] -> w2 [768, 4096]) vs scalar FP32
    let bank_mxfp4 = ColdExpertBank::new(ColdFormat::Mxfp4, 1, 2026);
    let bank_q2 = ColdExpertBank::new(ColdFormat::Q2_25, 1, 2027);
    let mut h_ref = vec![0.0f32; INTER_DIM];
    let mut y_ref = vec![0.0f32; LATENT_DIM];
    {
        scalar_mxfp4_gemv(
            &bank_mxfp4.w1_packed,
            &bank_mxfp4.w1_scale,
            &x_lat,
            &mut h_ref,
            INTER_DIM,
            LATENT_DIM,
        );
        for v in &mut h_ref {
            *v = sqrelu_tanh_clamp(*v);
        }
        scalar_mxfp4_gemv(
            &bank_mxfp4.w2_packed,
            &bank_mxfp4.w2_scale,
            &h_ref,
            &mut y_ref,
            LATENT_DIM,
            INTER_DIM,
        );

        let mut d_w1p = DeviceBuf::alloc(bank_mxfp4.w1_p_stride)?;
        let mut d_w1s = DeviceBuf::alloc(bank_mxfp4.w1_s_stride)?;
        let mut d_w2p = DeviceBuf::alloc(bank_mxfp4.w2_p_stride)?;
        let mut d_w2s = DeviceBuf::alloc(bank_mxfp4.w2_s_stride)?;
        let mut d_x = DeviceBuf::alloc(LATENT_DIM * 4)?;
        let mut d_h = DeviceBuf::alloc(INTER_DIM * 4)?;
        let mut d_y = DeviceBuf::alloc(LATENT_DIM * 4)?;
        d_w1p.copy_from_host(&bank_mxfp4.w1_packed)?;
        d_w1s.copy_from_host(&bank_mxfp4.w1_scale)?;
        d_w2p.copy_from_host(&bank_mxfp4.w2_packed)?;
        d_w2s.copy_from_host(&bank_mxfp4.w2_scale)?;
        d_x.copy_from_host(bytemuck_f32_to_bytes(&x_lat))?;
        launch_expert_w1_sqrelu(
            d_w1p.as_ptr(),
            d_w1s.as_ptr(),
            d_x.as_ptr() as *const f32,
            d_h.as_mut_ptr() as *mut f32,
            INTER_DIM as i32,
            LATENT_DIM as i32,
            stream,
        )?;
        launch_expert_w2_accum(
            d_w2p.as_ptr(),
            d_w2s.as_ptr(),
            d_h.as_ptr() as *const f32,
            d_y.as_mut_ptr() as *mut f32,
            1.0,
            LATENT_DIM as i32,
            INTER_DIM as i32,
            true,
            stream,
        )?;
        stream.sync()?;
        let mut y_gpu = vec![0.0f32; LATENT_DIM];
        d_y.copy_to_host(bytemuck_f32_to_bytes_mut(&mut y_gpu))?;

        let err = max_abs_err(&y_ref, &y_gpu);
        println!("  HIP MXFP4 expert w1+sqrelu+w2       max_abs_err = {err:.6e} (tol 1e-4)");
        if err >= 1e-4 {
            return Err(HarnessError::NumericalMismatch {
                name: "hip_mxfp4_expert",
                err,
                tol: 1e-4,
            });
        }

        // AVX-512 MXFP4 check (2 identical experts weighted 0.5 each)
        let mut pool = CpuExpertPool::new(6);
        let mut x_arr = [0.0f32; LATENT_DIM];
        x_arr.copy_from_slice(&x_lat);
        let mut y_avx = [0.0f32; LATENT_DIM];
        pool.run_two_cold_experts(&bank_mxfp4, 0, 0, 0.5, 0.5, &x_arr, &mut y_avx);
        let err_avx = max_abs_err(&y_ref, &y_avx);
        println!("  AVX-512 MXFP4 expert w1+sqrelu+w2   max_abs_err = {err_avx:.6e} (tol 1e-4)");
        if err_avx >= 1e-4 {
            return Err(HarnessError::NumericalMismatch {
                name: "avx512_mxfp4_expert",
                err: err_avx,
                tol: 1e-4,
            });
        }

        // AVX-512 2.25-bit check
        let mut h_q2 = vec![0.0f32; INTER_DIM];
        let mut y_q2_ref = vec![0.0f32; LATENT_DIM];
        scalar_q2_gemv(
            &bank_q2.w1_packed,
            &bank_q2.w1_scale,
            &x_lat,
            &mut h_q2,
            INTER_DIM,
            LATENT_DIM,
        );
        for v in &mut h_q2 {
            *v = sqrelu_tanh_clamp(*v);
        }
        scalar_q2_gemv(
            &bank_q2.w2_packed,
            &bank_q2.w2_scale,
            &h_q2,
            &mut y_q2_ref,
            LATENT_DIM,
            INTER_DIM,
        );
        let mut y_q2_avx = [0.0f32; LATENT_DIM];
        pool.run_two_cold_experts(&bank_q2, 0, 0, 0.5, 0.5, &x_arr, &mut y_q2_avx);
        let err_q2 = max_abs_err(&y_q2_ref, &y_q2_avx);
        println!("  AVX-512 2.25-bit expert w1+sqrelu+w2 max_abs_err = {err_q2:.6e} (tol 1e-4)");
        if err_q2 >= 1e-4 {
            return Err(HarnessError::NumericalMismatch {
                name: "avx512_q2_expert",
                err: err_q2,
                tol: 1e-4,
            });
        }
    }

    // Test 3: Mapped pinned mailbox 28-layer coherence round-trip (GPU <-> CPU atomic flag + FP16)
    {
        let mb = MappedMailbox::alloc()?;
        let mut d_x = DeviceBuf::alloc(LATENT_DIM * 4)?;
        let mut d_y = DeviceBuf::alloc(LATENT_DIM * 4)?;
        d_x.copy_from_host(bytemuck_f32_to_bytes(&x_lat))?;
        let zeros = vec![0.0f32; LATENT_DIM];
        d_y.copy_from_host(bytemuck_f32_to_bytes(&zeros))?;
        mb.reset();

        let mb_host_addr = mb.host_ptr() as usize;
        let cpu_handle = thread::spawn(move || -> f32 {
            let mb = unsafe { &*(mb_host_addr as *const hip_ffi::Mailbox) };
            let mut max_in_err = 0.0f32;
            for l in 0..N_LAYERS {
                let target_seq = (l + 1) as u32;
                let spin_t0 = Instant::now();
                while mb.req_seq.load(Ordering::Acquire) < target_seq {
                    if spin_t0.elapsed().as_secs() >= 2 {
                        eprintln!("[WARN] CPU mailbox spin TIMEOUT waiting for req_seq={target_seq}, current={}", mb.req_seq.load(Ordering::Relaxed));
                        return -1.0;
                    }
                    std::hint::spin_loop();
                }
                let mb_mut = unsafe { &mut *(mb_host_addr as *mut hip_ffi::Mailbox) };
                for i in 0..LATENT_DIM {
                    let v = f16_bits_to_f32(mb.x_latent[i]);
                    let out_v = v + (l as f32) * 0.01;
                    mb_mut.y_cold[i] = f32_to_f16_bits(out_v);
                    let expected_in = f16_bits_to_f32(f32_to_f16_bits(v));
                    max_in_err = max_in_err.max((v - expected_in).abs());
                }
                mb.ack_seq.store(target_seq, Ordering::Release);
            }
            max_in_err
        });

        for l in 0..N_LAYERS {
            let seq = (l + 1) as u32;
            launch_mailbox_signal(&mb, d_x.as_ptr() as *const f32, seq, l as u32, 0, 1, stream)?;
            launch_mailbox_wait_add(&mb, d_y.as_mut_ptr() as *mut f32, seq, l as u32, stream)?;
        }
        stream.sync()?;
        let cpu_res = cpu_handle.join().map_err(|_| HarnessError::InvalidInput("cpu thread panicked".into()))?;
        let timeouts = mb.host_ref().gpu_stall_cycles.iter().filter(|&&c| c == u64::MAX).count();
        if cpu_res < 0.0 || timeouts > 0 {
            return Err(HarnessError::InvalidInput(format!(
                "mailbox coherence timeout: cpu_res={cpu_res}, gpu_timeouts={timeouts}"
            )));
        }

        let mut y_gpu = vec![0.0f32; LATENT_DIM];
        d_y.copy_to_host(bytemuck_f32_to_bytes_mut(&mut y_gpu))?;
        let mut y_exp = vec![0.0f32; LATENT_DIM];
        for i in 0..LATENT_DIM {
            let mut acc = 0.0f32;
            let x_h = f16_bits_to_f32(f32_to_f16_bits(x_lat[i]));
            for l in 0..N_LAYERS {
                acc += f16_bits_to_f32(f32_to_f16_bits(x_h + (l as f32) * 0.01));
            }
            y_exp[i] = acc;
        }
        let err = max_abs_err(&y_exp, &y_gpu);
        println!("  Mapped mailbox 28-layer round-trip  max_abs_err = {err:.6e} (tol 1e-2, FP16 transport)");
        if err >= 1e-2 {
            return Err(HarnessError::NumericalMismatch {
                name: "mapped_mailbox_28l",
                err,
                tol: 1e-2,
            });
        }
    }

    println!("  -> ALL NUMERICAL CHECKS PASSED.");
    Ok(())
}

struct Bench1Result {
    bw_3_6_gbs: f64,
    ms_3_6: f64,
    bw_6_5_gbs: f64,
    ms_6_5: f64,
}

fn run_bench1_roofline(stream: &HipStream) -> Result<Bench1Result, HarnessError> {
    println!("\n=== [2/4] BENCH 1: RX 7900 XT GDDR6 MXFP4 GEMV ROOFLINE ===");
    let cols = 4096usize;
    let p_row = cols / 2; // 2048 B
    let s_row = cols / 32; // 128 B
    let row_bytes = p_row + s_row; // 2176 B

    let rows_65 = 6_500_000_000usize / row_bytes;
    let rows_36 = 3_600_000_000usize / row_bytes;
    let actual_65_bytes = rows_65 * row_bytes;
    let actual_36_bytes = rows_36 * row_bytes;

    println!(
        "  Allocating {:.3} GB MXFP4 slab ({} rows x {} cols) in VRAM...",
        actual_65_bytes as f64 / 1e9,
        rows_65,
        cols
    );
    let mut d_wp = DeviceBuf::alloc(rows_65 * p_row)?;
    let mut d_ws = DeviceBuf::alloc(rows_65 * s_row)?;
    let mut d_x = DeviceBuf::alloc(cols * 4)?;
    let mut d_y = DeviceBuf::alloc(rows_65 * 4)?;

    // Fill via repeating 64 MiB chunk with non-zero realistic MXFP4 data (fast!)
    let chunk_rows = 32768usize;
    let mut h_wp = vec![0u8; chunk_rows * p_row];
    let mut h_ws = vec![0u8; chunk_rows * s_row];
    fill_random_mxfp4(&mut h_wp, &mut h_ws, 0x1234_5678);
    let mut r_done = 0usize;
    while r_done < rows_65 {
        let take = (rows_65 - r_done).min(chunk_rows);
        d_wp.copy_from_pinned_async(r_done * p_row, h_wp.as_ptr(), take * p_row, stream)?;
        d_ws.copy_from_pinned_async(r_done * s_row, h_ws.as_ptr(), take * s_row, stream)?;
        r_done += take;
    }
    let mut rng = Xorshift64(555);
    let x: Vec<f32> = (0..cols).map(|_| rng.next_f32_signed() * 0.25).collect();
    d_x.copy_from_host(bytemuck_f32_to_bytes(&x))?;
    stream.sync()?;

    let mut measure_slab = |rows: usize, bytes: usize, label: &str| -> Result<(f64, f64), HarnessError> {
        for _ in 0..WARMUP_ITERS {
            launch_mxfp4_gemv_roofline(
                d_wp.as_ptr(),
                d_ws.as_ptr(),
                d_x.as_ptr() as *const f32,
                d_y.as_mut_ptr() as *mut f32,
                rows as i32,
                cols as i32,
                stream,
            )?;
        }
        stream.sync()?;

        let t0 = Instant::now();
        for _ in 0..TIMED_ITERS {
            launch_mxfp4_gemv_roofline(
                d_wp.as_ptr(),
                d_ws.as_ptr(),
                d_x.as_ptr() as *const f32,
                d_y.as_mut_ptr() as *mut f32,
                rows as i32,
                cols as i32,
                stream,
            )?;
        }
        stream.sync()?;

        let total_ms = t0.elapsed().as_secs_f64() * 1e3;
        let ms_per_pass = total_ms / TIMED_ITERS as f64;
        let bw_gbs = (bytes as f64 / 1e9) / (ms_per_pass / 1e3);
        let pct_peak = bw_gbs / 800.0 * 100.0;
        let raw_tps = 1000.0 / ms_per_pass;
        println!(
            "  [{label}] {:.3} GB | {:6.3} ms/pass | {:6.1} GB/s ({:4.1}% peak) | MTP 1.0x={:5.1} | 1.35x={:5.1} | 1.7x={:5.1} tok/s",
            bytes as f64 / 1e9,
            ms_per_pass,
            bw_gbs,
            pct_peak,
            raw_tps,
            raw_tps * 1.35,
            raw_tps * 1.70
        );
        Ok((bw_gbs, ms_per_pass))
    };

    let (bw_3_6_gbs, ms_3_6) = measure_slab(rows_36, actual_36_bytes, "3.6 GB Mixed")?;
    let (bw_6_5_gbs, ms_6_5) = measure_slab(rows_65, actual_65_bytes, "6.5 GB Q8+FP4")?;

    // Pure GDDR6 uint4 streaming read ceiling probe (on the 6.5 GB slab)
    for _ in 0..5 {
        launch_dram_bw_probe(d_wp.as_ptr(), d_y.as_mut_ptr() as *mut f32, rows_65 * p_row, stream)?;
    }
    stream.sync()?;
    let t0 = Instant::now();
    for _ in 0..20 {
        launch_dram_bw_probe(d_wp.as_ptr(), d_y.as_mut_ptr() as *mut f32, rows_65 * p_row, stream)?;
    }
    stream.sync()?;
    let probe_ms = t0.elapsed().as_secs_f64() * 1e3 / 20.0;
    let probe_gbs = ((rows_65 * p_row) as f64 / 1e9) / (probe_ms / 1e3);
    println!(
        "  [GDDR6 raw uint4 read] {:.3} GB | {:6.3} ms/pass | {:6.1} GB/s ({:4.1}% peak)",
        (rows_65 * p_row) as f64 / 1e9,
        probe_ms,
        probe_gbs,
        probe_gbs / 800.0 * 100.0
    );

    Ok(Bench1Result {
        bw_3_6_gbs,
        ms_3_6,
        bw_6_5_gbs,
        ms_6_5,
    })
}

struct Bench2Result {
    pcie_h2d_only_ms: f64,
    pcie_h2d_bw_gbs: f64,
    pcie_cold_total_ms: f64,
    gpu_28l_ms: f64,
    lm_head_ms: f64,
    mailbox_rtt_28l_ms: f64,
    cpu_cold_mxfp4_ms: f64,
    cpu_cold_q2_ms: f64,
    overlapped_mxfp4_ms: f64,
    exposed_stall_mxfp4_ms: f64,
    dev_stall_mxfp4_ms: f64,
    overlapped_q2_ms: f64,
    exposed_stall_q2_ms: f64,
    dev_stall_q2_ms: f64,
}

fn run_bench2_killgate(stream: &HipStream, wall_clk_khz: i32) -> Result<Bench2Result, HarnessError> {
    println!("\n=== [3/4] BENCH 2: 28-LAYER KILL-GATE (PCIE STREAMING vs LATENT OFFLOAD) ===");
    println!("  Config: 28 layers, top_k=10 (8 hot GPU / 2 cold CPU = 56 cold/tok), d_latent=768, d_inter=4096");

    let w1_p_e = INTER_DIM * (LATENT_DIM / 2); // 1,572,864 B
    let w1_s_e = INTER_DIM * (LATENT_DIM / 32); // 98,304 B
    let w2_p_e = LATENT_DIM * (INTER_DIM / 2); // 1,572,864 B
    let w2_s_e = LATENT_DIM * (INTER_DIM / 32); // 98,304 B
    let cold_mxfp4_expert_bytes = w1_p_e + w1_s_e + w2_p_e + w2_s_e; // 3,342,336 B (3.1875 MiB)
    let cold_token_bytes = N_LAYERS * COLD_PER_LAYER * cold_mxfp4_expert_bytes; // 187,170,816 B (178.50 MiB)

    // Dense slab per layer (4096 cols, exact bytes matching Scenario ii non-routed body)
    let d_cols = 4096usize;
    let d_row_bytes = d_cols / 2 + d_cols / 32; // 2176 B
    let dense_rows_per_layer = DENSE_PER_LAYER_TARGET_BYTES / d_row_bytes;
    let dense_p_layer = dense_rows_per_layer * (d_cols / 2);
    let dense_s_layer = dense_rows_per_layer * (d_cols / 32);
    let lm_rows = LM_HEAD_TARGET_BYTES / d_row_bytes;
    let lm_p_bytes = lm_rows * (d_cols / 2);
    let lm_s_bytes = lm_rows * (d_cols / 32);

    // Hot experts: 28 * 8 = 224 distinct experts in VRAM (714 MiB > 80 MiB Infinity Cache)
    let n_hot_total = N_LAYERS * HOT_PER_LAYER;
    println!(
        "  Allocating GPU working sets: hot={} MiB, dense={} MiB, lm_head={} MiB...",
        (n_hot_total * cold_mxfp4_expert_bytes) / (1024 * 1024),
        (N_LAYERS * (dense_p_layer + dense_s_layer)) / (1024 * 1024),
        (lm_p_bytes + lm_s_bytes) / (1024 * 1024),
    );

    let mut d_hot_w1p = DeviceBuf::alloc(n_hot_total * w1_p_e)?;
    let mut d_hot_w1s = DeviceBuf::alloc(n_hot_total * w1_s_e)?;
    let mut d_hot_w2p = DeviceBuf::alloc(n_hot_total * w2_p_e)?;
    let mut d_hot_w2s = DeviceBuf::alloc(n_hot_total * w2_s_e)?;

    // Staging buffer for PCIe streaming baseline (2 cold experts)
    let mut d_stage_w1p = DeviceBuf::alloc(COLD_PER_LAYER * w1_p_e)?;
    let mut d_stage_w1s = DeviceBuf::alloc(COLD_PER_LAYER * w1_s_e)?;
    let mut d_stage_w2p = DeviceBuf::alloc(COLD_PER_LAYER * w2_p_e)?;
    let mut d_stage_w2s = DeviceBuf::alloc(COLD_PER_LAYER * w2_s_e)?;

    // Dense body slabs (28 distinct layers to defeat cache) + LM head slab
    let mut d_dense_p = DeviceBuf::alloc(N_LAYERS * dense_p_layer)?;
    let mut d_dense_s = DeviceBuf::alloc(N_LAYERS * dense_s_layer)?;
    let mut d_lm_p = DeviceBuf::alloc(lm_p_bytes)?;
    let mut d_lm_s = DeviceBuf::alloc(lm_s_bytes)?;

    // Activation vectors (h_batch holds HOT_PER_LAYER intermediate vectors for fused launch)
    let mut d_x_lat = DeviceBuf::alloc(LATENT_DIM * 4)?;
    let mut d_h = DeviceBuf::alloc(INTER_DIM * HOT_PER_LAYER * 4)?;
    let mut d_y_accum = DeviceBuf::alloc(LATENT_DIM * 4)?;
    let mut d_x_dense = DeviceBuf::alloc(d_cols * 4)?;
    let mut d_y_dense = DeviceBuf::alloc(dense_rows_per_layer.max(lm_rows) * 4)?;

    // Populate GPU buffers with deterministic non-zero data
    let mut seed_w1p = vec![0u8; w1_p_e];
    let mut seed_w1s = vec![0u8; w1_s_e];
    fill_random_mxfp4(&mut seed_w1p, &mut seed_w1s, 0xABCD_0001);
    for i in 0..n_hot_total {
        d_hot_w1p.copy_from_pinned_async(i * w1_p_e, seed_w1p.as_ptr(), w1_p_e, stream)?;
        d_hot_w1s.copy_from_pinned_async(i * w1_s_e, seed_w1s.as_ptr(), w1_s_e, stream)?;
        d_hot_w2p.copy_from_pinned_async(i * w2_p_e, seed_w1p.as_ptr(), w2_p_e, stream)?;
        d_hot_w2s.copy_from_pinned_async(i * w2_s_e, seed_w1s.as_ptr(), w2_s_e, stream)?;
    }
    let mut seed_dp = vec![0u8; dense_p_layer];
    let mut seed_ds = vec![0u8; dense_s_layer];
    fill_random_mxfp4(&mut seed_dp, &mut seed_ds, 0xDEAD_0002);
    for l in 0..N_LAYERS {
        d_dense_p.copy_from_pinned_async(l * dense_p_layer, seed_dp.as_ptr(), dense_p_layer, stream)?;
        d_dense_s.copy_from_pinned_async(l * dense_s_layer, seed_ds.as_ptr(), dense_s_layer, stream)?;
    }
    let mut lm_off = 0usize;
    while lm_off < lm_p_bytes {
        let take = (lm_p_bytes - lm_off).min(dense_p_layer);
        d_lm_p.copy_from_pinned_async(lm_off, seed_dp.as_ptr(), take, stream)?;
        lm_off += take;
    }
    let mut lm_soff = 0usize;
    while lm_soff < lm_s_bytes {
        let take = (lm_s_bytes - lm_soff).min(dense_s_layer);
        d_lm_s.copy_from_pinned_async(lm_soff, seed_ds.as_ptr(), take, stream)?;
        lm_soff += take;
    }
    let mut rng = Xorshift64(0x9999);
    let x_lat: Vec<f32> = (0..LATENT_DIM).map(|_| rng.next_f32_signed() * 0.25).collect();
    let x_dense: Vec<f32> = (0..d_cols).map(|_| rng.next_f32_signed() * 0.25).collect();
    d_x_lat.copy_from_host(bytemuck_f32_to_bytes(&x_lat))?;
    d_x_dense.copy_from_host(bytemuck_f32_to_bytes(&x_dense))?;
    stream.sync()?;

    // Host cold expert banks (112 experts = 2 full tokens -> >> 32 MB Ryzen 5 7500F L3 cache!)
    let n_cold_bank = N_LAYERS * COLD_PER_LAYER * 2; // 112 distinct experts
    println!(
        "  Allocating CPU DDR5 cold banks: 112 experts MXFP4 ({} MiB) + 2.25-bit ({} MiB)...",
        (n_cold_bank * cold_mxfp4_expert_bytes) / (1024 * 1024),
        (n_cold_bank * (INTER_DIM * LATENT_DIM / 4 + INTER_DIM * LATENT_DIM / 32) * 2) / (1024 * 1024),
    );
    let cold_bank_mxfp4 = ColdExpertBank::new(ColdFormat::Mxfp4, n_cold_bank, 0x3141_5926);
    let cold_bank_q2 = ColdExpertBank::new(ColdFormat::Q2_25, n_cold_bank, 0x2718_2818);

    // Pinned host bank for PCIe weight-streaming baseline (112 contiguous MXFP4 experts)
    let mut pinned_cold = PinnedBuf::alloc(n_cold_bank * cold_mxfp4_expert_bytes)?;
    {
        let dst = pinned_cold.as_slice_mut();
        for i in 0..n_cold_bank {
            let base = i * cold_mxfp4_expert_bytes;
            dst[base..base + w1_p_e].copy_from_slice(&cold_bank_mxfp4.w1_packed[i * w1_p_e..(i + 1) * w1_p_e]);
            let o1 = base + w1_p_e;
            dst[o1..o1 + w1_s_e].copy_from_slice(&cold_bank_mxfp4.w1_scale[i * w1_s_e..(i + 1) * w1_s_e]);
            let o2 = o1 + w1_s_e;
            dst[o2..o2 + w2_p_e].copy_from_slice(&cold_bank_mxfp4.w2_packed[i * w2_p_e..(i + 1) * w2_p_e]);
            let o3 = o2 + w2_p_e;
            dst[o3..o3 + w2_s_e].copy_from_slice(&cold_bank_mxfp4.w2_scale[i * w2_s_e..(i + 1) * w2_s_e]);
        }
    }

    // --- (a0) Isolated PCIe H2D-only bandwidth (56 cold experts = 178.50 MiB/tok) ---
    let pcie_h2d_only_ms = {
        let mut t0 = Instant::now();
        for it in 0..(WARMUP_ITERS + TIMED_ITERS) {
            if it == WARMUP_ITERS {
                stream.sync()?;
                t0 = Instant::now();
            }
            let rot = (it & 1) * (N_LAYERS * COLD_PER_LAYER);
            for l in 0..N_LAYERS {
                let eid = rot + l * COLD_PER_LAYER;
                let src = unsafe { pinned_cold.as_ptr().add(eid * cold_mxfp4_expert_bytes) };
                d_stage_w1p.copy_from_pinned_async(0, src, w1_p_e, stream)?;
                d_stage_w1s.copy_from_pinned_async(0, unsafe { src.add(w1_p_e) }, w1_s_e, stream)?;
                d_stage_w2p.copy_from_pinned_async(0, unsafe { src.add(w1_p_e + w1_s_e) }, w2_p_e, stream)?;
                d_stage_w2s.copy_from_pinned_async(0, unsafe { src.add(w1_p_e + w1_s_e + w2_p_e) }, w2_s_e, stream)?;
                let src2 = unsafe { pinned_cold.as_ptr().add((eid + 1) * cold_mxfp4_expert_bytes) };
                d_stage_w1p.copy_from_pinned_async(w1_p_e, src2, w1_p_e, stream)?;
                d_stage_w1s.copy_from_pinned_async(w1_s_e, unsafe { src2.add(w1_p_e) }, w1_s_e, stream)?;
                d_stage_w2p.copy_from_pinned_async(w2_p_e, unsafe { src2.add(w1_p_e + w1_s_e) }, w2_p_e, stream)?;
                d_stage_w2s.copy_from_pinned_async(w2_s_e, unsafe { src2.add(w1_p_e + w1_s_e + w2_p_e) }, w2_s_e, stream)?;
            }
        }
        stream.sync()?;
        t0.elapsed().as_secs_f64() * 1e3 / TIMED_ITERS as f64
    };
    let pcie_h2d_bw_gbs = (cold_token_bytes as f64 / 1e9) / (pcie_h2d_only_ms / 1e3);
    println!(
        "  [Baseline H2D only]   178.50 MiB/tok | {:6.3} ms/tok | {:5.2} GB/s PCIe",
        pcie_h2d_only_ms, pcie_h2d_bw_gbs
    );

    // --- (a) Baseline PCIe Weight-Streaming + GPU batched cold GEMV (2 experts/layer) ---
    let pcie_cold_total_ms = {
        let mut t0 = Instant::now();
        for it in 0..(WARMUP_ITERS + TIMED_ITERS) {
            if it == WARMUP_ITERS {
                stream.sync()?;
                t0 = Instant::now();
            }
            let rot = (it & 1) * (N_LAYERS * COLD_PER_LAYER);
            for l in 0..N_LAYERS {
                for c in 0..COLD_PER_LAYER {
                    let eid = rot + l * COLD_PER_LAYER + c;
                    let src = unsafe { pinned_cold.as_ptr().add(eid * cold_mxfp4_expert_bytes) };
                    d_stage_w1p.copy_from_pinned_async(c * w1_p_e, src, w1_p_e, stream)?;
                    d_stage_w1s.copy_from_pinned_async(c * w1_s_e, unsafe { src.add(w1_p_e) }, w1_s_e, stream)?;
                    d_stage_w2p.copy_from_pinned_async(c * w2_p_e, unsafe { src.add(w1_p_e + w1_s_e) }, w2_p_e, stream)?;
                    d_stage_w2s.copy_from_pinned_async(c * w2_s_e, unsafe { src.add(w1_p_e + w1_s_e + w2_p_e) }, w2_s_e, stream)?;
                }
                launch_hot_experts_batched(
                    d_stage_w1p.as_ptr(),
                    d_stage_w1s.as_ptr(),
                    d_stage_w2p.as_ptr(),
                    d_stage_w2s.as_ptr(),
                    d_x_lat.as_ptr() as *const f32,
                    d_h.as_mut_ptr() as *mut f32,
                    d_y_accum.as_mut_ptr() as *mut f32,
                    0.1,
                    COLD_PER_LAYER as i32,
                    INTER_DIM as i32,
                    LATENT_DIM as i32,
                    stream,
                )?;
            }
        }
        stream.sync()?;
        t0.elapsed().as_secs_f64() * 1e3 / TIMED_ITERS as f64
    };
    println!(
        "  [Baseline PCIe+GEMV]  56 cold MXFP4  | {:6.3} ms/tok (batched 2/layer)",
        pcie_cold_total_ms
    );

    // --- (b) GPU-only pass (28 layers: dense body + batched 8 hot MXFP4 experts) + LM head ---
    let gpu_28l_ms = {
        let mut t0 = Instant::now();
        for it in 0..(WARMUP_ITERS + TIMED_ITERS) {
            if it == WARMUP_ITERS {
                stream.sync()?;
                t0 = Instant::now();
            }
            for l in 0..N_LAYERS {
                let hot_base = l * HOT_PER_LAYER;
                unsafe {
                    launch_mxfp4_gemv_roofline(
                        d_dense_p.as_ptr().add(l * dense_p_layer),
                        d_dense_s.as_ptr().add(l * dense_s_layer),
                        d_x_dense.as_ptr() as *const f32,
                        d_y_dense.as_mut_ptr() as *mut f32,
                        dense_rows_per_layer as i32,
                        d_cols as i32,
                        stream,
                    )?;
                    launch_hot_experts_batched(
                        d_hot_w1p.as_ptr().add(hot_base * w1_p_e),
                        d_hot_w1s.as_ptr().add(hot_base * w1_s_e),
                        d_hot_w2p.as_ptr().add(hot_base * w2_p_e),
                        d_hot_w2s.as_ptr().add(hot_base * w2_s_e),
                        d_x_lat.as_ptr() as *const f32,
                        d_h.as_mut_ptr() as *mut f32,
                        d_y_accum.as_mut_ptr() as *mut f32,
                        0.1,
                        HOT_PER_LAYER as i32,
                        INTER_DIM as i32,
                        LATENT_DIM as i32,
                        stream,
                    )?;
                }
            }
        }
        stream.sync()?;
        t0.elapsed().as_secs_f64() * 1e3 / TIMED_ITERS as f64
    };
    let lm_head_ms = {
        for _ in 0..WARMUP_ITERS {
            launch_mxfp4_gemv_roofline(
                d_lm_p.as_ptr(),
                d_lm_s.as_ptr(),
                d_x_dense.as_ptr() as *const f32,
                d_y_dense.as_mut_ptr() as *mut f32,
                lm_rows as i32,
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
                lm_rows as i32,
                d_cols as i32,
                stream,
            )?;
        }
        stream.sync()?;
        t0.elapsed().as_secs_f64() * 1e3 / TIMED_ITERS as f64
    };
    println!(
        "  [GPU-only 28L body]   2.751 GB/tok   | {:6.3} ms/tok (+ LM head {:5.3} ms = {:6.3} ms total)",
        gpu_28l_ms,
        lm_head_ms,
        gpu_28l_ms + lm_head_ms
    );

    // --- (c) CPU-only cold experts (28 layers x 2 cold = 56 experts) ---
    let mut pool = CpuExpertPool::new(6);
    let mut x_arr = [0.0f32; LATENT_DIM];
    x_arr.copy_from_slice(&x_lat);
    let mut y_arr = [0.0f32; LATENT_DIM];

    let mut measure_cpu_cold = |bank: &ColdExpertBank, label: &str| -> f64 {
        for it in 0..WARMUP_ITERS {
            let rot = (it & 1) * (N_LAYERS * COLD_PER_LAYER);
            for l in 0..N_LAYERS {
                let e0 = rot + l * COLD_PER_LAYER;
                pool.run_two_cold_experts(bank, e0, e0 + 1, 0.1, 0.1, &x_arr, &mut y_arr);
            }
        }
        let t0 = Instant::now();
        for it in 0..TIMED_ITERS {
            let rot = (it & 1) * (N_LAYERS * COLD_PER_LAYER);
            for l in 0..N_LAYERS {
                let e0 = rot + l * COLD_PER_LAYER;
                pool.run_two_cold_experts(bank, e0, e0 + 1, 0.1, 0.1, &x_arr, &mut y_arr);
            }
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / TIMED_ITERS as f64;
        let bytes_tok = (N_LAYERS * COLD_PER_LAYER * bank.bytes_per_expert()) as f64;
        let bw = (bytes_tok / 1e9) / (ms / 1e3);
        println!(
            "  [{label}] {:6.2} MiB/tok | {:6.3} ms/tok | {:5.2} GB/s DDR5 (6C AVX-512)",
            bytes_tok / (1024.0 * 1024.0),
            ms,
            bw
        );
        ms
    };
    let cpu_cold_mxfp4_ms = measure_cpu_cold(&cold_bank_mxfp4, "CPU cold MXFP4    ");
    let cpu_cold_q2_ms = measure_cpu_cold(&cold_bank_q2, "CPU cold 2.25-bit ");

    // --- (d) Isolated 28-layer Mailbox RTT (zero compute) ---
    let mb = MappedMailbox::alloc()?;
    let mb_addr = mb.host_ptr() as usize;
    let mailbox_rtt_28l_ms = {
        mb.reset();
        let total_iters = WARMUP_ITERS + TIMED_ITERS;
        let cpu_t = thread::spawn(move || {
            let mb = unsafe { &*(mb_addr as *const hip_ffi::Mailbox) };
            let mb_mut = unsafe { &mut *(mb_addr as *mut hip_ffi::Mailbox) };
            for it in 0..total_iters {
                for l in 0..N_LAYERS {
                    let seq = (it * N_LAYERS + l + 1) as u32;
                    while mb.req_seq.load(Ordering::Acquire) < seq {
                        std::hint::spin_loop();
                    }
                    // Read 1.5 KB + write 1.5 KB round-trip
                    for i in 0..LATENT_DIM {
                        mb_mut.y_cold[i] = mb.x_latent[i];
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
            for l in 0..N_LAYERS {
                let seq = (it * N_LAYERS + l + 1) as u32;
                launch_mailbox_signal(&mb, d_x_lat.as_ptr() as *const f32, seq, l as u32, 0, 1, stream)?;
                launch_mailbox_wait_add(&mb, d_y_accum.as_mut_ptr() as *mut f32, seq, l as u32, stream)?;
            }
            stream.sync()?;
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3 / TIMED_ITERS as f64;
        let _ = cpu_t.join();
        elapsed_ms
    };
    println!(
        "  [Mailbox RTT 28L]     28x1.5 KB ping | {:6.3} ms/tok ({:.1} us/layer)",
        mailbox_rtt_28l_ms,
        mailbox_rtt_28l_ms * 1000.0 / N_LAYERS as f64
    );

    // --- (e) Full Overlapped Zero-Bubble Latent-Offload (28 layers) ---
    let mut run_overlapped = |bank: &ColdExpertBank, pool: &mut CpuExpertPool, label: &str| -> Result<(f64, f64, f64), HarnessError> {
        mb.reset();
        let total_iters = WARMUP_ITERS + TIMED_ITERS;
        let bank_ptr = bank as *const ColdExpertBank as usize;
        let pool_ptr = pool as *mut CpuExpertPool as usize;

        // Use scoped thread so lifetimes are strictly verified by compiler
        let (overlapped_ms, dev_stall_ms) = thread::scope(|s| -> Result<(f64, f64), HarnessError> {
            let cpu_t = s.spawn(move || {
                let mb = unsafe { &*(mb_addr as *const hip_ffi::Mailbox) };
                let mb_mut = unsafe { &mut *(mb_addr as *mut hip_ffi::Mailbox) };
                let bank = unsafe { &*(bank_ptr as *const ColdExpertBank) };
                let pool = unsafe { &mut *(pool_ptr as *mut CpuExpertPool) };
                let mut x_in = [0.0f32; LATENT_DIM];
                let mut y_out = [0.0f32; LATENT_DIM];
                for it in 0..total_iters {
                    for l in 0..N_LAYERS {
                        let seq = (it * N_LAYERS + l + 1) as u32;
                        while mb.req_seq.load(Ordering::Acquire) < seq {
                            std::hint::spin_loop();
                        }
                        let c0 = mb.cold_ids[0] as usize;
                        let c1 = mb.cold_ids[1] as usize;
                        for i in 0..LATENT_DIM {
                            x_in[i] = f16_bits_to_f32(mb.x_latent[i]);
                        }
                        pool.run_two_cold_experts(bank, c0, c1, 0.1, 0.1, &x_in, &mut y_out);
                        for i in 0..LATENT_DIM {
                            mb_mut.y_cold[i] = f32_to_f16_bits(y_out[i]);
                        }
                        mb.ack_seq.store(seq, Ordering::Release);
                    }
                }
            });

            let mut t0 = Instant::now();
            let mut stall_sum_ms = 0.0f64;
            for it in 0..total_iters {
                if it == WARMUP_ITERS {
                    stream.sync()?;
                    t0 = Instant::now();
                }
                let rot = (it & 1) * (N_LAYERS * COLD_PER_LAYER);
                for l in 0..N_LAYERS {
                    let seq = (it * N_LAYERS + l + 1) as u32;
                    let c0 = (rot + l * COLD_PER_LAYER) as u32;
                    let c1 = c0 + 1;
                    // Shortcut MoE: signal CPU BEFORE mixer (dense) + batched hot experts!
                    let hot_base = l * HOT_PER_LAYER;
                    launch_mailbox_signal(&mb, d_x_lat.as_ptr() as *const f32, seq, l as u32, c0, c1, stream)?;
                    unsafe {
                        launch_mxfp4_gemv_roofline(
                            d_dense_p.as_ptr().add(l * dense_p_layer),
                            d_dense_s.as_ptr().add(l * dense_s_layer),
                            d_x_dense.as_ptr() as *const f32,
                            d_y_dense.as_mut_ptr() as *mut f32,
                            dense_rows_per_layer as i32,
                            d_cols as i32,
                            stream,
                        )?;
                        launch_hot_experts_batched(
                            d_hot_w1p.as_ptr().add(hot_base * w1_p_e),
                            d_hot_w1s.as_ptr().add(hot_base * w1_s_e),
                            d_hot_w2p.as_ptr().add(hot_base * w2_p_e),
                            d_hot_w2s.as_ptr().add(hot_base * w2_s_e),
                            d_x_lat.as_ptr() as *const f32,
                            d_h.as_mut_ptr() as *mut f32,
                            d_y_accum.as_mut_ptr() as *mut f32,
                            0.1,
                            HOT_PER_LAYER as i32,
                            INTER_DIM as i32,
                            LATENT_DIM as i32,
                            stream,
                        )?;
                    }
                    launch_mailbox_wait_add(&mb, d_y_accum.as_mut_ptr() as *mut f32, seq, l as u32, stream)?;
                }
                stream.sync()?;
                if it >= WARMUP_ITERS {
                    let cyc: u64 = mb.host_ref().gpu_stall_cycles.iter().sum();
                    stall_sum_ms += (cyc as f64) / (wall_clk_khz as f64);
                }
            }
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3 / TIMED_ITERS as f64;
            let _ = cpu_t.join();
            Ok((elapsed_ms, stall_sum_ms / TIMED_ITERS as f64))
        })?;

        let exposed_ms = (overlapped_ms - gpu_28l_ms).max(0.0);
        println!(
            "  [{label}] total={:6.3} ms | gpu_only={:6.3} ms | exposed={:6.3} ms | dev_wait={:6.3} ms",
            overlapped_ms, gpu_28l_ms, exposed_ms, dev_stall_ms
        );
        Ok((overlapped_ms, exposed_ms, dev_stall_ms))
    };

    let (overlapped_mxfp4_ms, exposed_stall_mxfp4_ms, dev_stall_mxfp4_ms) =
        run_overlapped(&cold_bank_mxfp4, &mut pool, "Ours Overlap MXFP4  ")?;
    let (overlapped_q2_ms, exposed_stall_q2_ms, dev_stall_q2_ms) =
        run_overlapped(&cold_bank_q2, &mut pool, "Ours Overlap 2.25b  ")?;

    drop(pool);
    device_sync()?;

    Ok(Bench2Result {
        pcie_h2d_only_ms,
        pcie_h2d_bw_gbs,
        pcie_cold_total_ms,
        gpu_28l_ms,
        lm_head_ms,
        mailbox_rtt_28l_ms,
        cpu_cold_mxfp4_ms,
        cpu_cold_q2_ms,
        overlapped_mxfp4_ms,
        exposed_stall_mxfp4_ms,
        dev_stall_mxfp4_ms,
        overlapped_q2_ms,
        exposed_stall_q2_ms,
        dev_stall_q2_ms,
    })
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn bytemuck_f32_to_bytes(s: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
}

fn bytemuck_f32_to_bytes_mut(s: &mut [f32]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, s.len() * 4) }
}

fn main() -> Result<(), HarnessError> {
    println!("================================================================================");
    println!(" NemoChonk-Nano-95B-A7B Stage 1 Falsification Harness (Rust + HIP + AVX-512)");
    println!("================================================================================");

    // Verify CPU AVX-512 flags
    let has_avx512f = is_x86_feature_detected!("avx512f");
    let has_vnni = is_x86_feature_detected!("avx512vnni");
    let has_bf16 = is_x86_feature_detected!("avx512bf16");
    let has_f16c = is_x86_feature_detected!("f16c");
    let has_fma = is_x86_feature_detected!("fma");
    println!(
        "CPU SIMD: avx512f={has_avx512f} vnni={has_vnni} bf16={has_bf16} f16c={has_f16c} fma={has_fma}"
    );
    if !has_avx512f {
        return Err(HarnessError::MissingCpuFeature("avx512f"));
    }

    let info = init_device()?;
    println!(
        "GPU: {} | VRAM={:.2} GiB | WGPs={} | L2={} KiB | wave={} | mem_bus={}-bit | mapHost={} | hostAtomic={} | wallClk={} kHz",
        info.name,
        info.total_global_mem as f64 / (1024.0 * 1024.0 * 1024.0),
        info.multi_processor_count,
        info.l2_cache_size / 1024,
        info.warp_size,
        info.mem_bus_width,
        info.can_map_host_memory,
        info.host_native_atomic_supported,
        info.wall_clock_rate_khz
    );

    let stream = HipStream::new()?;
    let run_stage1 = std::env::args().any(|a| a == "--stage1");
    let run_stage2 = std::env::args().any(|a| a == "--stage2");
    let run_stage2_5 = std::env::args().any(|a| a == "--stage2-5");
    if run_stage1 {
        run_numerical_verification(&stream)?;
        let b1 = run_bench1_roofline(&stream)?;
        let b2 = run_bench2_killgate(&stream, info.wall_clock_rate_khz)?;
        print_stage1_summary(b1, b2);
        return Ok(());
    }
    if run_stage2 {
        stage2::verify_stage2_parity(&stream)?;
        stage2::run_stage2_benchmarks(&stream, info.wall_clock_rate_khz)?;
        return Ok(());
    }
    if run_stage2_5 {
        stage2_5::verify_stage2_5_parity(&stream)?;
        stage2_5::run_stage2_5_benchmarks(&stream, info.wall_clock_rate_khz)?;
        return Ok(());
    }
    stage2_6::verify_stage2_6_parity(&stream)?;
    stage2_6::run_stage2_6_benchmarks(&stream, info.wall_clock_rate_khz)?;
    Ok(())
}

fn print_stage1_summary(b1: Bench1Result, b2: Bench2Result) {

    // --- [4/4] Automated Kill-Gate Verdict ---
    println!("\n=== [4/4] KILL-GATE VERDICT SUMMARY ===");

    // Effective cold-path cost: report honest isolated speedup AND device-measured wait speedup
    let iso_gain_mxfp4 = b2.pcie_cold_total_ms / b2.cpu_cold_mxfp4_ms;
    let iso_gain_q2 = b2.pcie_cold_total_ms / b2.cpu_cold_q2_ms;
    let eff_denom_mxfp4 = b2.exposed_stall_mxfp4_ms.max(b2.dev_stall_mxfp4_ms).max(1e-3);
    let eff_denom_q2 = b2.exposed_stall_q2_ms.max(b2.dev_stall_q2_ms).max(1e-3);
    let gain_mxfp4 = b2.pcie_cold_total_ms / eff_denom_mxfp4;
    let gain_q2 = b2.pcie_cold_total_ms / eff_denom_q2;

    // Projected total single-token pass (overlapped 28L + LM head)
    let proj_tok_ms_mxfp4 = b2.overlapped_mxfp4_ms + b2.lm_head_ms;
    let proj_tok_ms_q2 = b2.overlapped_q2_ms + b2.lm_head_ms;
    let proj_tps_raw_q2 = 1000.0 / proj_tok_ms_q2;

    let gate_pcie_gain = gain_q2 >= 3.0;
    let gate_overlap = b2.exposed_stall_q2_ms <= 2.0;
    let gate_roofline = proj_tok_ms_q2 <= 9.5;
    let gate_memory = SCENARIO_II_VRAM_TOTAL_128K_GB <= 18.6 && SCENARIO_II_RAM_TOTAL_GB <= 20.0;

    println!("--------------------------------------------------------------------------------");
    println!("Metric                                   | MXFP4 Cold (4.25b) | 2.25-bit Cold");
    println!("--------------------------------------------------------------------------------");
    println!("Bench 1: 3.6 GB Roofline                 | {:6.1} GB/s ({:.2} ms)", b1.bw_3_6_gbs, b1.ms_3_6);
    println!("Bench 1: 6.5 GB Roofline                 | {:6.1} GB/s ({:.2} ms)", b1.bw_6_5_gbs, b1.ms_6_5);
    println!("Baseline PCIe H2D-only (178.5 MiB/tok)   | {:6.3} ms ({:.2} GB/s)", b2.pcie_h2d_only_ms, b2.pcie_h2d_bw_gbs);
    println!("Baseline PCIe + GPU cold GEMV            | {:6.3} ms", b2.pcie_cold_total_ms);
    println!("CPU-only cold 56 experts (6C AVX-512)    | {:6.3} ms          | {:6.3} ms", b2.cpu_cold_mxfp4_ms, b2.cpu_cold_q2_ms);
    println!("Isolated speedup vs PCIe (no overlap)    | {:6.2}x            | {:6.2}x", iso_gain_mxfp4, iso_gain_q2);
    println!("Mailbox RTT 28L (zero compute)           | {:6.3} ms ({:.1} us/layer)", b2.mailbox_rtt_28l_ms, b2.mailbox_rtt_28l_ms * 1000.0 / N_LAYERS as f64);
    println!("GPU-only 28L (dense + 8 hot) + LM head   | {:6.3} + {:5.3} = {:6.3} ms", b2.gpu_28l_ms, b2.lm_head_ms, b2.gpu_28l_ms + b2.lm_head_ms);
    println!("Overlapped 28L wall-clock                | {:6.3} ms          | {:6.3} ms", b2.overlapped_mxfp4_ms, b2.overlapped_q2_ms);
    println!("Exposed CPU stall (total - gpu_only)     | {:6.3} ms          | {:6.3} ms", b2.exposed_stall_mxfp4_ms, b2.exposed_stall_q2_ms);
    println!("Device wall_clock64 wait sum (28L)       | {:6.3} ms          | {:6.3} ms", b2.dev_stall_mxfp4_ms, b2.dev_stall_q2_ms);
    println!("Effective cold speedup (PCIe / exposed)  | {:6.2}x            | {:6.2}x", gain_mxfp4, gain_q2);
    println!("Projected total tok latency (+LM head)   | {:6.3} ms          | {:6.3} ms", proj_tok_ms_mxfp4, proj_tok_ms_q2);
    println!(
        "Projected tok/s (2.25b): 1.0x={:.1} | 1.35x={:.1} | 1.7x={:.1}",
        proj_tps_raw_q2,
        proj_tps_raw_q2 * 1.35,
        proj_tps_raw_q2 * 1.70
    );
    println!("Memory (Scenario ii, 128K FP8 KV+MTP)    | VRAM={:.3} GB (wt {:.3}) | RAM={:.3} GB", SCENARIO_II_VRAM_TOTAL_128K_GB, SCENARIO_II_VRAM_WEIGHTS_GB, SCENARIO_II_RAM_TOTAL_GB);
    println!("--------------------------------------------------------------------------------");
    println!("KILL_PCIE_GAIN (>= 3.0x cold gain)       : {} ({:.2}x with 2.25-bit; {:.2}x with MXFP4)", if gate_pcie_gain { "PASS" } else { "KILL" }, gain_q2, gain_mxfp4);
    println!("KILL_OVERLAP   (<= 2.0 ms exposed stall) : {} ({:.3} ms with 2.25-bit; {:.3} ms with MXFP4)", if gate_overlap { "PASS" } else { "KILL" }, b2.exposed_stall_q2_ms, b2.exposed_stall_mxfp4_ms);
    println!("KILL_ROOFLINE  (<= 9.5 ms total, >=105/s): {} ({:.3} ms / {:.1} tok/s raw)", if gate_roofline { "PASS" } else { "KILL" }, proj_tok_ms_q2, proj_tps_raw_q2);
    println!("KILL_MEMORY    (<=18.6G VRAM, <=20G RAM) : {} (VRAM={:.3} GB, RAM={:.3} GB)", if gate_memory { "PASS" } else { "KILL" }, SCENARIO_II_VRAM_TOTAL_128K_GB, SCENARIO_II_RAM_TOTAL_GB);
    println!("--------------------------------------------------------------------------------");
}
