#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use crate::quant::{e8m0_to_f32, sqrelu_tanh_clamp, E2M1_LUT};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

pub const LATENT_DIM: usize = 768;
pub const INTER_DIM: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColdFormat {
    Mxfp4,
    Q2_25,
    Q2_25Vnni,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdaptiveColdKernel {
    RowMajorVnni,
    ColTiledZeroSkip,
}

pub fn select_adaptive_cold_kernel(measured_sparsity: f32) -> AdaptiveColdKernel {
    if measured_sparsity >= 0.75 {
        AdaptiveColdKernel::ColTiledZeroSkip
    } else {
        AdaptiveColdKernel::RowMajorVnni
    }
}

#[cfg(windows)]
mod win_affinity {
    const THREAD_PRIORITY_ABOVE_NORMAL: i32 = 1;

    extern "system" {
        fn GetCurrentThread() -> isize;
        fn SetThreadAffinityMask(h_thread: isize, dw_thread_affinity_mask: usize) -> usize;
        fn SetThreadPriority(h_thread: isize, n_priority: i32) -> i32;
    }

    pub fn pin_current_thread_to_cpu(logical_cpu: usize) -> bool {
        if logical_cpu >= usize::BITS as usize {
            return false;
        }
        let mask = 1usize << logical_cpu;
        unsafe { SetThreadAffinityMask(GetCurrentThread(), mask) != 0 }
    }

    pub fn elevate_current_thread_priority() -> bool {
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) != 0 }
    }
}

pub fn pin_current_thread_to_cpu(logical_cpu: usize) -> bool {
    #[cfg(windows)]
    {
        win_affinity::pin_current_thread_to_cpu(logical_cpu)
    }
    #[cfg(not(windows))]
    {
        let _ = logical_cpu;
        false
    }
}

pub fn elevate_current_thread_priority() -> bool {
    #[cfg(windows)]
    {
        win_affinity::elevate_current_thread_priority()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

#[inline]
pub fn quantize_act_i8_block32(x: &[f32], q_out: &mut [i8], scales_out: &mut [f32], block_sums_out: &mut [f32]) {
    let n_blocks = x.len() / 32;
    for b in 0..n_blocks {
        let xs = &x[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        for &v in xs {
            amax = amax.max(v.abs());
        }
        let scale = if amax > 1e-12 { amax / 127.0 } else { 0.0 };
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let mut sum_i32 = 0i32;
        let q = &mut q_out[b * 32..(b + 1) * 32];
        for i in 0..32 {
            let v = (xs[i] * inv).round().clamp(-127.0, 127.0) as i8;
            q[i] = v;
            sum_i32 += v as i32;
        }
        scales_out[b] = scale;
        block_sums_out[b] = sum_i32 as f32;
    }
}

/// Repack linear 2-bit-per-weight buffer into VNNI planar 64-weight (16-byte) groups:
/// For each group of 64 elements, byte `i` (0..16) holds elements {i, i+16, i+32, i+48} at shifts {0,2,4,6}.
/// This lets a single `_mm512_broadcast_i32x4 + srlv + and + dpbusd` process 64 weights in 1 instruction.
pub fn pack_q2_vnni_group64(codes_u8: &[u8], out_packed: &mut [u8]) {
    debug_assert_eq!(codes_u8.len() % 64, 0);
    debug_assert_eq!(out_packed.len(), codes_u8.len() / 4);
    let n_groups = codes_u8.len() / 64;
    for g in 0..n_groups {
        let src = &codes_u8[g * 64..(g + 1) * 64];
        let dst = &mut out_packed[g * 16..(g + 1) * 16];
        for i in 0..16 {
            let b0 = src[i] & 3;
            let b1 = src[i + 16] & 3;
            let b2 = src[i + 32] & 3;
            let b3 = src[i + 48] & 3;
            dst[i] = b0 | (b1 << 2) | (b2 << 4) | (b3 << 6);
        }
    }
}

pub fn scalar_q2_vnni_gemv(
    w_packed: &[u8],
    w_scale: &[u8],
    q_x: &[i8],
    s_x: &[f32],
    x_bsum: &[f32],
    y: &mut [f32],
    rows: usize,
    cols: usize,
) {
    let n_blocks = cols / 32;
    let n_groups = cols / 64;
    let p_row_stride = cols / 4;
    for r in 0..rows {
        let wp = &w_packed[r * p_row_stride..(r + 1) * p_row_stride];
        let ws = &w_scale[r * n_blocks..(r + 1) * n_blocks];
        let mut sum = 0.0f32;
        for g in 0..n_groups {
            let gp = &wp[g * 16..(g + 1) * 16];
            let qg = &q_x[g * 64..(g + 1) * 64];
            let mut dot0 = 0i32;
            let mut dot1 = 0i32;
            for i in 0..16 {
                let byte = gp[i];
                let c0 = (byte & 3) as i32;
                let c1 = ((byte >> 2) & 3) as i32;
                let c2 = ((byte >> 4) & 3) as i32;
                let c3 = ((byte >> 6) & 3) as i32;
                dot0 += c0 * (qg[i] as i32);
                dot0 += c1 * (qg[i + 16] as i32);
                dot1 += c2 * (qg[i + 32] as i32);
                dot1 += c3 * (qg[i + 48] as i32);
            }
            let b0 = g * 2;
            let b1 = b0 + 1;
            let eff0 = e8m0_to_f32(ws[b0]) * s_x[b0];
            let eff1 = e8m0_to_f32(ws[b1]) * s_x[b1];
            sum += eff0 * ((dot0 as f32) - 1.5 * x_bsum[b0]);
            sum += eff1 * ((dot1 as f32) - 1.5 * x_bsum[b1]);
        }
        y[r] = sum;
    }
}

pub struct ColdExpertBank {
    pub format: ColdFormat,
    pub n_experts: usize,
    pub w1_packed: Vec<u8>,
    pub w1_scale: Vec<u8>,
    pub w2_packed: Vec<u8>,
    pub w2_scale: Vec<u8>,
    pub w1_p_stride: usize,
    pub w1_s_stride: usize,
    pub w2_p_stride: usize,
    pub w2_s_stride: usize,
}

impl ColdExpertBank {
    pub fn new(format: ColdFormat, n_experts: usize, seed: u64) -> Self {
        let bits_div = match format {
            ColdFormat::Mxfp4 => 2,
            ColdFormat::Q2_25 | ColdFormat::Q2_25Vnni => 4,
        };
        let w1_p_stride = INTER_DIM * (LATENT_DIM / bits_div);
        let w1_s_stride = INTER_DIM * (LATENT_DIM / 32);
        let w2_p_stride = LATENT_DIM * (INTER_DIM / bits_div);
        let w2_s_stride = LATENT_DIM * (INTER_DIM / 32);

        let mut w1_packed = vec![0u8; n_experts * w1_p_stride];
        let mut w1_scale = vec![0u8; n_experts * w1_s_stride];
        let mut w2_packed = vec![0u8; n_experts * w2_p_stride];
        let mut w2_scale = vec![0u8; n_experts * w2_s_stride];

        match format {
            ColdFormat::Mxfp4 => {
                crate::quant::fill_random_mxfp4(&mut w1_packed, &mut w1_scale, seed);
                crate::quant::fill_random_mxfp4(&mut w2_packed, &mut w2_scale, seed ^ 0xA5A5_5A5A);
            }
            ColdFormat::Q2_25 | ColdFormat::Q2_25Vnni => {
                // Random byte patterns are already valid uniform 2-bit codes in both layouts!
                crate::quant::fill_random_q2(&mut w1_packed, &mut w1_scale, seed);
                crate::quant::fill_random_q2(&mut w2_packed, &mut w2_scale, seed ^ 0x5A5A_A5A5);
            }
        }

        Self {
            format,
            n_experts,
            w1_packed,
            w1_scale,
            w2_packed,
            w2_scale,
            w1_p_stride,
            w1_s_stride,
            w2_p_stride,
            w2_s_stride,
        }
    }

    pub fn bytes_per_expert(&self) -> usize {
        self.w1_p_stride + self.w1_s_stride + self.w2_p_stride + self.w2_s_stride
    }
}

/// Column-tiled 2.25-bit bank for exact zero-skipping `ReLU^2` `w2`.
/// Stores `w2` as `INTER_DIM (4096)` input-channel slices of `LATENT_DIM (768)` outputs
/// (192B packed 2-bit codes + 24B E8M0 block-32 scales per slice = exact 2.25 bpw!).
pub struct ColTiledW2Bank {
    pub n_experts: usize,
    pub w1_packed: Vec<u8>,
    pub w1_scale: Vec<u8>,
    pub w2_col_packed: Vec<u8>,
    pub w2_col_scale: Vec<u8>,
    pub w1_p_stride: usize,
    pub w1_s_stride: usize,
    pub w2_col_p_stride: usize,
    pub w2_col_s_stride: usize,
}

impl ColTiledW2Bank {
    pub fn new(n_experts: usize, seed: u64) -> Self {
        let w1_p_stride = INTER_DIM * (LATENT_DIM / 4);
        let w1_s_stride = INTER_DIM * (LATENT_DIM / 32);
        let w2_col_p_stride = INTER_DIM * (LATENT_DIM / 4);
        let w2_col_s_stride = INTER_DIM * (LATENT_DIM / 32);

        let mut w1_packed = vec![0u8; n_experts * w1_p_stride];
        let mut w1_scale = vec![0u8; n_experts * w1_s_stride];
        let mut w2_col_packed = vec![0u8; n_experts * w2_col_p_stride];
        let mut w2_col_scale = vec![0u8; n_experts * w2_col_s_stride];

        crate::quant::fill_random_q2(&mut w1_packed, &mut w1_scale, seed);
        crate::quant::fill_random_q2(&mut w2_col_packed, &mut w2_col_scale, seed ^ 0x9E37_79B9);

        Self {
            n_experts,
            w1_packed,
            w1_scale,
            w2_col_packed,
            w2_col_scale,
            w1_p_stride,
            w1_s_stride,
            w2_col_p_stride,
            w2_col_s_stride,
        }
    }

    pub fn bytes_per_expert(&self) -> usize {
        self.w1_p_stride + self.w1_s_stride + self.w2_col_p_stride + self.w2_col_s_stride
    }
}

pub fn scalar_col_tiled_w2(
    w2_col_packed: &[u8],
    w2_col_scale: &[u8],
    h: &[f32],
    y: &mut [f32],
    inter_dim: usize,
    latent_dim: usize,
) {
    let p_slice = latent_dim / 4;
    let s_slice = latent_dim / 32;
    let q2_lut = [-1.5f32, -0.5, 0.5, 1.5];
    y.fill(0.0);
    for k in 0..inter_dim {
        let hk = h[k];
        if hk == 0.0 {
            continue;
        }
        let wp = &w2_col_packed[k * p_slice..(k + 1) * p_slice];
        let ws = &w2_col_scale[k * s_slice..(k + 1) * s_slice];
        for b in 0..s_slice {
            let eff = hk * e8m0_to_f32(ws[b]);
            let bp = &wp[b * 8..(b + 1) * 8];
            let base = b * 32;
            for i in 0..4 {
                let u = bp[i] as u32;
                y[base + i * 4 + 0] += eff * q2_lut[(u & 3) as usize];
                y[base + i * 4 + 1] += eff * q2_lut[((u >> 2) & 3) as usize];
                y[base + i * 4 + 2] += eff * q2_lut[((u >> 4) & 3) as usize];
                y[base + i * 4 + 3] += eff * q2_lut[((u >> 6) & 3) as usize];
            }
            for i in 0..4 {
                let u = bp[4 + i] as u32;
                y[base + 16 + i * 4 + 0] += eff * q2_lut[(u & 3) as usize];
                y[base + 16 + i * 4 + 1] += eff * q2_lut[((u >> 2) & 3) as usize];
                y[base + 16 + i * 4 + 2] += eff * q2_lut[((u >> 4) & 3) as usize];
                y[base + 16 + i * 4 + 3] += eff * q2_lut[((u >> 6) & 3) as usize];
            }
        }
    }
}

/// Exact zero-skipping AVX-512 column-tiled 2.25-bit `w2`.
/// Each thread owns an output tile `[out_start..out_end]` (for 6C on 768, 128 outputs/core = 8 ZMM regs!).
/// Accumulates strictly non-zero `h[k] > 0` slices in ZMM registers with ZERO horizontal reductions!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
pub unsafe fn avx512_col_tiled_w2_zeroskip_tile(
    w2_col_packed: &[u8],
    w2_col_scale: &[u8],
    h: &[f32],
    nz_idx: &[u16],
    y_out: &mut [f32],
    out_start: usize,
    out_end: usize,
) {
    let p_slice = LATENT_DIM / 4;
    let s_slice = LATENT_DIM / 32;
    let shift_idx = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    let mask_3 = _mm512_set1_epi32(3);
    let q2_lut = _mm512_setr_ps(
        -1.5, -0.5, 0.5, 1.5, -1.5, -0.5, 0.5, 1.5,
        -1.5, -0.5, 0.5, 1.5, -1.5, -0.5, 0.5, 1.5,
    );

    if out_end - out_start == 128 {
        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let mut a3 = _mm512_setzero_ps();
        let mut a4 = _mm512_setzero_ps();
        let mut a5 = _mm512_setzero_ps();
        let mut a6 = _mm512_setzero_ps();
        let mut a7 = _mm512_setzero_ps();
        let bp_off = out_start / 4;
        let bs_off = out_start / 32;
        let wp_base = w2_col_packed.as_ptr();
        let ws_base = w2_col_scale.as_ptr();

        for idx_pos in 0..nz_idx.len() {
            let k = *nz_idx.get_unchecked(idx_pos) as usize;
            let hk = *h.get_unchecked(k);
            let bp = wp_base.add(k * p_slice + bp_off);
            let bs = ws_base.add(k * s_slice + bs_off);

            let e0 = _mm512_mul_ps(q2_lut, _mm512_set1_ps(hk * e8m0_to_f32(*bs.add(0))));
            let e1 = _mm512_mul_ps(q2_lut, _mm512_set1_ps(hk * e8m0_to_f32(*bs.add(1))));
            let e2 = _mm512_mul_ps(q2_lut, _mm512_set1_ps(hk * e8m0_to_f32(*bs.add(2))));
            let e3 = _mm512_mul_ps(q2_lut, _mm512_set1_ps(hk * e8m0_to_f32(*bs.add(3))));

            let u0 = (bp.add(0) as *const u32).read_unaligned() as i32;
            let u1 = (bp.add(4) as *const u32).read_unaligned() as i32;
            let u2 = (bp.add(8) as *const u32).read_unaligned() as i32;
            let u3 = (bp.add(12) as *const u32).read_unaligned() as i32;
            let u4 = (bp.add(16) as *const u32).read_unaligned() as i32;
            let u5 = (bp.add(20) as *const u32).read_unaligned() as i32;
            let u6 = (bp.add(24) as *const u32).read_unaligned() as i32;
            let u7 = (bp.add(28) as *const u32).read_unaligned() as i32;

            let c0 = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32(u0), shift_idx), mask_3);
            let c1 = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32(u1), shift_idx), mask_3);
            let c2 = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32(u2), shift_idx), mask_3);
            let c3 = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32(u3), shift_idx), mask_3);
            let c4 = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32(u4), shift_idx), mask_3);
            let c5 = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32(u5), shift_idx), mask_3);
            let c6 = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32(u6), shift_idx), mask_3);
            let c7 = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32(u7), shift_idx), mask_3);

            a0 = _mm512_add_ps(a0, _mm512_permutexvar_ps(c0, e0));
            a1 = _mm512_add_ps(a1, _mm512_permutexvar_ps(c1, e0));
            a2 = _mm512_add_ps(a2, _mm512_permutexvar_ps(c2, e1));
            a3 = _mm512_add_ps(a3, _mm512_permutexvar_ps(c3, e1));
            a4 = _mm512_add_ps(a4, _mm512_permutexvar_ps(c4, e2));
            a5 = _mm512_add_ps(a5, _mm512_permutexvar_ps(c5, e2));
            a6 = _mm512_add_ps(a6, _mm512_permutexvar_ps(c6, e3));
            a7 = _mm512_add_ps(a7, _mm512_permutexvar_ps(c7, e3));
        }

        let dst = y_out.as_mut_ptr().add(out_start);
        _mm512_storeu_ps(dst.add(0), a0);
        _mm512_storeu_ps(dst.add(16), a1);
        _mm512_storeu_ps(dst.add(32), a2);
        _mm512_storeu_ps(dst.add(48), a3);
        _mm512_storeu_ps(dst.add(64), a4);
        _mm512_storeu_ps(dst.add(80), a5);
        _mm512_storeu_ps(dst.add(96), a6);
        _mm512_storeu_ps(dst.add(112), a7);
        return;
    }

    for base in (out_start..out_end).step_by(32) {
        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let bp_off = base / 4;
        let bs_off = base / 32;
        for &k_u16 in nz_idx {
            let k = k_u16 as usize;
            let hk = *h.get_unchecked(k);
            let bp = w2_col_packed.as_ptr().add(k * p_slice + bp_off);
            let bs = *w2_col_scale.get_unchecked(k * s_slice + bs_off);
            let e = _mm512_mul_ps(q2_lut, _mm512_set1_ps(hk * e8m0_to_f32(bs)));
            let u0 = (bp as *const u32).read_unaligned() as i32;
            let u1 = (bp.add(4) as *const u32).read_unaligned() as i32;
            let c0 = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32(u0), shift_idx), mask_3);
            let c1 = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32(u1), shift_idx), mask_3);
            a0 = _mm512_add_ps(a0, _mm512_permutexvar_ps(c0, e));
            a1 = _mm512_add_ps(a1, _mm512_permutexvar_ps(c1, e));
        }
        _mm512_storeu_ps(y_out.as_mut_ptr().add(base), a0);
        _mm512_storeu_ps(y_out.as_mut_ptr().add(base + 16), a1);
    }
}

pub struct ColTiledExpertPool {
    pool: CpuExpertPool,
    nz_buf: [Vec<u16>; 2],
}

impl ColTiledExpertPool {
    pub fn new(n_threads: usize) -> Self {
        Self {
            pool: CpuExpertPool::new(n_threads),
            nz_buf: [Vec::with_capacity(INTER_DIM), Vec::with_capacity(INTER_DIM)],
        }
    }

    pub fn run_two_cold_experts_zeroskip(
        &mut self,
        bank: &ColTiledW2Bank,
        eid0: usize,
        eid1: usize,
        w0: f32,
        w1: f32,
        x_latent: &[f32; LATENT_DIM],
        y_out: &mut [f32; LATENT_DIM],
        force_sparsity: Option<f32>,
    ) {
        let e0 = eid0 % bank.n_experts;
        let e1 = eid1 % bank.n_experts;

        quantize_act_i8_block32(x_latent, &mut self.pool.qx_lat, &mut self.pool.sx_lat, &mut self.pool.bsum_lat);
        let s = &self.pool.shared;
        s.bank_ptr.store(bank as *const ColTiledW2Bank as usize, Ordering::Relaxed);
        s.eid0.store(e0, Ordering::Relaxed);
        s.eid1.store(e1, Ordering::Relaxed);
        s.qx_ptr.store(self.pool.qx_lat.as_ptr() as usize, Ordering::Relaxed);
        s.sx_ptr.store(self.pool.sx_lat.as_ptr() as usize, Ordering::Relaxed);
        s.bsum_ptr.store(self.pool.bsum_lat.as_ptr() as usize, Ordering::Relaxed);
        s.h0_ptr.store(self.pool.h_buf[0].as_mut_ptr() as usize, Ordering::Relaxed);
        s.h1_ptr.store(self.pool.h_buf[1].as_mut_ptr() as usize, Ordering::Relaxed);
        s.y0_ptr.store(self.pool.y_tmp[0].as_mut_ptr() as usize, Ordering::Relaxed);
        s.y1_ptr.store(self.pool.y_tmp[1].as_mut_ptr() as usize, Ordering::Relaxed);
        self.pool.sync_epoch(4);

        for i in 0..2 {
            let nz = &mut self.nz_buf[i];
            nz.clear();
            let h = &mut self.pool.h_buf[i];
            match force_sparsity {
                None => {
                    for (k, &v) in h.iter().enumerate() {
                        if v > 0.0 {
                            nz.push(k as u16);
                        }
                    }
                }
                Some(sp) => {
                    let keep = ((1.0 - sp) * INTER_DIM as f32).round().clamp(0.0, INTER_DIM as f32) as usize;
                    for k in 0..keep {
                        if h[k] == 0.0 {
                            h[k] = 0.25;
                        }
                        nz.push(k as u16);
                    }
                }
            }
        }

        let s = &self.pool.shared;
        s.qh0_ptr.store(self.nz_buf[0].as_ptr() as usize, Ordering::Relaxed);
        s.qh1_ptr.store(self.nz_buf[1].as_ptr() as usize, Ordering::Relaxed);
        s.sh0_ptr.store(self.nz_buf[0].len(), Ordering::Relaxed);
        s.sh1_ptr.store(self.nz_buf[1].len(), Ordering::Relaxed);
        self.pool.sync_epoch(5);

        for j in 0..LATENT_DIM {
            y_out[j] = w0 * self.pool.y_tmp[0][j] + w1 * self.pool.y_tmp[1][j];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn prepare_x_split_mxfp4(x: &[f32], x_even: &mut [f32], x_odd: &mut [f32]) {
    let n_blocks = x.len() / 32;
    let even_idx = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    let odd_idx = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    for b in 0..n_blocks {
        let bx = x.as_ptr().add(b * 32);
        let x0 = _mm512_loadu_ps(bx);
        let x1 = _mm512_loadu_ps(bx.add(16));
        _mm512_storeu_ps(x_even.as_mut_ptr().add(b * 16), _mm512_permutex2var_ps(x0, even_idx, x1));
        _mm512_storeu_ps(x_odd.as_mut_ptr().add(b * 16), _mm512_permutex2var_ps(x0, odd_idx, x1));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn avx512_mxfp4_gemv_rows_presplit(
    w_packed: &[u8],
    w_scale: &[u8],
    x_even: &[f32],
    x_odd: &[f32],
    y: &mut [f32],
    row_start: usize,
    row_end: usize,
    cols: usize,
    apply_sqrelu: bool,
) {
    let k_blocks = cols / 32;
    let p_row_stride = cols / 2;
    let lut = _mm512_loadu_ps(E2M1_LUT.as_ptr());
    let mask_0f = _mm512_set1_epi32(0x0F);

    for r in row_start..row_end {
        let wp = w_packed.as_ptr().add(r * p_row_stride);
        let ws = w_scale.as_ptr().add(r * k_blocks);
        let mut total = _mm512_setzero_ps();

        for b in 0..k_blocks {
            let bp = wp.add(b * 16);
            let scale = _mm512_set1_ps(e8m0_to_f32(*ws.add(b)));

            let raw_bytes = _mm_loadu_si128(bp as *const __m128i);
            let bytes_i32 = _mm512_cvtepu8_epi32(raw_bytes);
            let lo_idx = _mm512_and_si512(bytes_i32, mask_0f);
            let hi_idx = _mm512_srli_epi32(bytes_i32, 4);

            let w_lo = _mm512_permutexvar_ps(lo_idx, lut);
            let w_hi = _mm512_permutexvar_ps(hi_idx, lut);

            let xe = _mm512_loadu_ps(x_even.as_ptr().add(b * 16));
            let xo = _mm512_loadu_ps(x_odd.as_ptr().add(b * 16));
            let block_dot = _mm512_fmadd_ps(w_hi, xo, _mm512_mul_ps(w_lo, xe));
            total = _mm512_fmadd_ps(block_dot, scale, total);
        }
        let s = _mm512_reduce_add_ps(total);
        *y.get_unchecked_mut(r) = if apply_sqrelu { sqrelu_tanh_clamp(s) } else { s };
    }
}

/// High-throughput AVX-512 VNNI 2.25-bit GEMV (`_mm512_dpbusd_epi32`).
/// Processes 64 weights (2 block-32 scale groups) per single VNNI instruction!
/// Zero float conversions, zero LUT permutes, zero per-weight bias ops inside the inner loop.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vnni")]
pub unsafe fn avx512_vnni_q2_gemv_rows(
    w_packed: &[u8],
    w_scale: &[u8],
    q_x: &[i8],
    s_x: &[f32],
    x_bsum: &[f32],
    y: &mut [f32],
    row_start: usize,
    row_end: usize,
    cols: usize,
    apply_sqrelu: bool,
) {
    let n_blocks = cols / 32;
    let n_groups = cols / 64;
    let p_row_stride = cols / 4;
    let mask_03 = _mm512_set1_epi32(0x0303_0303u32 as i32);
    let shifts = _mm512_setr_epi32(
        0, 0, 0, 0,
        2, 2, 2, 2,
        4, 4, 4, 4,
        6, 6, 6, 6,
    );
    let zero_i = _mm512_setzero_si512();
    let neg_1_5 = -1.5f32;

    for r in row_start..row_end {
        let wp = w_packed.as_ptr().add(r * p_row_stride);
        let ws = w_scale.as_ptr().add(r * n_blocks);
        let mut tot_f0 = _mm512_setzero_ps();
        let mut tot_f1 = _mm512_setzero_ps();
        let mut bias_acc = 0.0f32;

        // 2-way group64 unroll (128 weights/iter): ZERO hadd, ZERO extract, ONE reduce per row!
        let mut g = 0usize;
        while g + 1 < n_groups {
            let b0 = g * 2;
            let eff0a = e8m0_to_f32(*ws.add(b0)) * (*s_x.get_unchecked(b0));
            let eff0b = e8m0_to_f32(*ws.add(b0 + 1)) * (*s_x.get_unchecked(b0 + 1));
            let eff1a = e8m0_to_f32(*ws.add(b0 + 2)) * (*s_x.get_unchecked(b0 + 2));
            let eff1b = e8m0_to_f32(*ws.add(b0 + 3)) * (*s_x.get_unchecked(b0 + 3));

            let bp0 = wp.add(g * 16);
            let qx0 = _mm512_loadu_si512(q_x.as_ptr().add(g * 64) as *const __m512i);
            let z0 = _mm512_broadcast_i32x4(_mm_loadu_si128(bp0 as *const __m128i));
            let c0 = _mm512_and_si512(_mm512_srlv_epi32(z0, shifts), mask_03);
            let acc0 = _mm512_dpbusd_epi32(zero_i, c0, qx0);
            let sv0 = _mm512_mask_blend_ps(0xFF00u16, _mm512_set1_ps(eff0a), _mm512_set1_ps(eff0b));
            tot_f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc0), sv0, tot_f0);

            let bp1 = wp.add((g + 1) * 16);
            let qx1 = _mm512_loadu_si512(q_x.as_ptr().add((g + 1) * 64) as *const __m512i);
            let z1 = _mm512_broadcast_i32x4(_mm_loadu_si128(bp1 as *const __m128i));
            let c1 = _mm512_and_si512(_mm512_srlv_epi32(z1, shifts), mask_03);
            let acc1 = _mm512_dpbusd_epi32(zero_i, c1, qx1);
            let sv1 = _mm512_mask_blend_ps(0xFF00u16, _mm512_set1_ps(eff1a), _mm512_set1_ps(eff1b));
            tot_f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc1), sv1, tot_f1);

            bias_acc += eff0a * (*x_bsum.get_unchecked(b0))
                + eff0b * (*x_bsum.get_unchecked(b0 + 1))
                + eff1a * (*x_bsum.get_unchecked(b0 + 2))
                + eff1b * (*x_bsum.get_unchecked(b0 + 3));
            g += 2;
        }
        while g < n_groups {
            let b0 = g * 2;
            let eff0a = e8m0_to_f32(*ws.add(b0)) * (*s_x.get_unchecked(b0));
            let eff0b = e8m0_to_f32(*ws.add(b0 + 1)) * (*s_x.get_unchecked(b0 + 1));
            let bp0 = wp.add(g * 16);
            let qx0 = _mm512_loadu_si512(q_x.as_ptr().add(g * 64) as *const __m512i);
            let z0 = _mm512_broadcast_i32x4(_mm_loadu_si128(bp0 as *const __m128i));
            let c0 = _mm512_and_si512(_mm512_srlv_epi32(z0, shifts), mask_03);
            let acc0 = _mm512_dpbusd_epi32(zero_i, c0, qx0);
            let sv0 = _mm512_mask_blend_ps(0xFF00u16, _mm512_set1_ps(eff0a), _mm512_set1_ps(eff0b));
            tot_f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc0), sv0, tot_f0);
            bias_acc += eff0a * (*x_bsum.get_unchecked(b0)) + eff0b * (*x_bsum.get_unchecked(b0 + 1));
            g += 1;
        }
        let sum = _mm512_reduce_add_ps(_mm512_add_ps(tot_f0, tot_f1)) + neg_1_5 * bias_acc;
        *y.get_unchecked_mut(r) = if apply_sqrelu { sqrelu_tanh_clamp(sum) } else { sum };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn avx512_q2_gemv_rows_fast(
    w_packed: &[u8],
    w_scale: &[u8],
    x: &[f32],
    y: &mut [f32],
    row_start: usize,
    row_end: usize,
    cols: usize,
    apply_sqrelu: bool,
) {
    let k_blocks = cols / 32;
    let p_row_stride = cols / 4;
    let mask_3 = _mm512_set1_epi32(3);
    let q2_lut = _mm512_setr_ps(
        -1.5, -0.5, 0.5, 1.5, -1.5, -0.5, 0.5, 1.5,
        -1.5, -0.5, 0.5, 1.5, -1.5, -0.5, 0.5, 1.5,
    );
    let shift_idx = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);

    for r in row_start..row_end {
        let wp = w_packed.as_ptr().add(r * p_row_stride);
        let ws = w_scale.as_ptr().add(r * k_blocks);
        let mut total0 = _mm512_setzero_ps();
        let mut total1 = _mm512_setzero_ps();

        let mut b = 0usize;
        while b + 1 < k_blocks {
            let bp0 = wp.add(b * 8);
            let bx0 = x.as_ptr().add(b * 32);
            let scale0 = _mm512_set1_ps(e8m0_to_f32(*ws.add(b)));
            let lo0 = (bp0 as *const u32).read_unaligned() as i32;
            let hi0 = (bp0.add(4) as *const u32).read_unaligned() as i32;
            let c0a = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32(lo0), shift_idx), mask_3);
            let c0b = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32(hi0), shift_idx), mask_3);
            let w0a = _mm512_permutexvar_ps(c0a, q2_lut);
            let w0b = _mm512_permutexvar_ps(c0b, q2_lut);
            let d0 = _mm512_fmadd_ps(w0b, _mm512_loadu_ps(bx0.add(16)), _mm512_mul_ps(w0a, _mm512_loadu_ps(bx0)));
            total0 = _mm512_fmadd_ps(d0, scale0, total0);

            let bp1 = wp.add((b + 1) * 8);
            let bx1 = x.as_ptr().add((b + 1) * 32);
            let scale1 = _mm512_set1_ps(e8m0_to_f32(*ws.add(b + 1)));
            let lo1 = (bp1 as *const u32).read_unaligned() as i32;
            let hi1 = (bp1.add(4) as *const u32).read_unaligned() as i32;
            let c1a = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32(lo1), shift_idx), mask_3);
            let c1b = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32(hi1), shift_idx), mask_3);
            let w1a = _mm512_permutexvar_ps(c1a, q2_lut);
            let w1b = _mm512_permutexvar_ps(c1b, q2_lut);
            let d1 = _mm512_fmadd_ps(w1b, _mm512_loadu_ps(bx1.add(16)), _mm512_mul_ps(w1a, _mm512_loadu_ps(bx1)));
            total1 = _mm512_fmadd_ps(d1, scale1, total1);
            b += 2;
        }
        let s = _mm512_reduce_add_ps(_mm512_add_ps(total0, total1));
        *y.get_unchecked_mut(r) = if apply_sqrelu { sqrelu_tanh_clamp(s) } else { s };
    }
}

// Low-latency spinning thread pool with FUSED 2-expert dispatch (2 barriers/layer total!).
#[repr(align(64))]
struct SharedWork {
    epoch: AtomicUsize,
    done: AtomicUsize,
    stop: AtomicBool,
    n_threads: usize,
    bank_ptr: AtomicUsize,
    eid0: AtomicUsize,
    eid1: AtomicUsize,
    phase: AtomicUsize, // 1 = w1_sqrelu (both experts), 2 = w2 (both experts)
    x_even_ptr: AtomicUsize,
    x_odd_ptr: AtomicUsize,
    x_raw_ptr: AtomicUsize,
    qx_ptr: AtomicUsize,
    sx_ptr: AtomicUsize,
    bsum_ptr: AtomicUsize,
    h0_ptr: AtomicUsize,
    h1_ptr: AtomicUsize,
    qh0_ptr: AtomicUsize,
    qh1_ptr: AtomicUsize,
    sh0_ptr: AtomicUsize,
    sh1_ptr: AtomicUsize,
    bh0_ptr: AtomicUsize,
    bh1_ptr: AtomicUsize,
    y0_ptr: AtomicUsize,
    y1_ptr: AtomicUsize,
}

pub struct CpuExpertPool {
    shared: Arc<SharedWork>,
    workers: Vec<JoinHandle<()>>,
    local_epoch: usize,
    x_even: Vec<f32>,
    x_odd: Vec<f32>,
    qx_lat: Vec<i8>,
    sx_lat: Vec<f32>,
    bsum_lat: Vec<f32>,
    h_buf: [Vec<f32>; 2],
    qh_buf: [Vec<i8>; 2],
    sh_buf: [Vec<f32>; 2],
    bh_buf: [Vec<f32>; 2],
    y_tmp: [Vec<f32>; 2],
    nz_buf: [Vec<u16>; 2],
    coord_cpu: Option<usize>,
}

impl CpuExpertPool {
    pub fn new(n_threads: usize) -> Self {
        Self::new_inner(n_threads, None)
    }

    /// Creates a worker pool pinned strictly to the provided logical CPUs.
    /// `cpus[0]` is reserved for the thread calling `run_two_cold_experts*` (coordinator).
    /// `cpus[1..]` are assigned 1-per-worker so no two workers share a physical core.
    pub fn new_pinned(cpus: &[usize]) -> Self {
        assert!(!cpus.is_empty(), "new_pinned requires at least 1 CPU");
        Self::new_inner(cpus.len(), Some(cpus))
    }

    fn new_inner(n_threads: usize, cpus: Option<&[usize]>) -> Self {
        let shared = Arc::new(SharedWork {
            epoch: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            n_threads,
            bank_ptr: AtomicUsize::new(0),
            eid0: AtomicUsize::new(0),
            eid1: AtomicUsize::new(0),
            phase: AtomicUsize::new(0),
            x_even_ptr: AtomicUsize::new(0),
            x_odd_ptr: AtomicUsize::new(0),
            x_raw_ptr: AtomicUsize::new(0),
            qx_ptr: AtomicUsize::new(0),
            sx_ptr: AtomicUsize::new(0),
            bsum_ptr: AtomicUsize::new(0),
            h0_ptr: AtomicUsize::new(0),
            h1_ptr: AtomicUsize::new(0),
            qh0_ptr: AtomicUsize::new(0),
            qh1_ptr: AtomicUsize::new(0),
            sh0_ptr: AtomicUsize::new(0),
            sh1_ptr: AtomicUsize::new(0),
            bh0_ptr: AtomicUsize::new(0),
            bh1_ptr: AtomicUsize::new(0),
            y0_ptr: AtomicUsize::new(0),
            y1_ptr: AtomicUsize::new(0),
        });

        let mut workers = Vec::with_capacity(n_threads.saturating_sub(1));
        for tid in 1..n_threads {
            let s = Arc::clone(&shared);
            let pin_cpu = cpus.map(|c| c[tid]);
            workers.push(thread::spawn(move || {
                if let Some(cpu) = pin_cpu {
                    let _ = pin_current_thread_to_cpu(cpu);
                }
                let mut seen = 0usize;
                loop {
                    while s.epoch.load(Ordering::Acquire) == seen {
                        if s.stop.load(Ordering::Relaxed) {
                            return;
                        }
                        std::hint::spin_loop();
                    }
                    seen = s.epoch.load(Ordering::Acquire);
                    if s.stop.load(Ordering::Relaxed) {
                        return;
                    }
                    unsafe { run_worker_fused(&s, tid) };
                    s.done.fetch_add(1, Ordering::Release);
                }
            }));
        }

        Self {
            shared,
            workers,
            local_epoch: 0,
            x_even: vec![0.0; INTER_DIM / 2],
            x_odd: vec![0.0; INTER_DIM / 2],
            qx_lat: vec![0i8; LATENT_DIM],
            sx_lat: vec![0.0; LATENT_DIM / 32],
            bsum_lat: vec![0.0; LATENT_DIM / 32],
            h_buf: [vec![0.0; INTER_DIM], vec![0.0; INTER_DIM]],
            qh_buf: [vec![0i8; INTER_DIM], vec![0i8; INTER_DIM]],
            sh_buf: [vec![0.0; INTER_DIM / 32], vec![0.0; INTER_DIM / 32]],
            bh_buf: [vec![0.0; INTER_DIM / 32], vec![0.0; INTER_DIM / 32]],
            y_tmp: [vec![0.0; LATENT_DIM], vec![0.0; LATENT_DIM]],
            nz_buf: [Vec::with_capacity(INTER_DIM), Vec::with_capacity(INTER_DIM)],
            coord_cpu: cpus.map(|c| c[0]),
        }
    }

    pub fn coordinator_cpu(&self) -> Option<usize> {
        self.coord_cpu
    }

    pub fn run_two_cold_experts_zeroskip(
        &mut self,
        bank: &ColTiledW2Bank,
        eid0: usize,
        eid1: usize,
        w0: f32,
        w1: f32,
        x_latent: &[f32; LATENT_DIM],
        y_out: &mut [f32; LATENT_DIM],
        force_sparsity: Option<f32>,
    ) {
        let e0 = eid0 % bank.n_experts;
        let e1 = eid1 % bank.n_experts;

        quantize_act_i8_block32(x_latent, &mut self.qx_lat, &mut self.sx_lat, &mut self.bsum_lat);
        let s = &self.shared;
        s.bank_ptr.store(bank as *const ColTiledW2Bank as usize, Ordering::Relaxed);
        s.eid0.store(e0, Ordering::Relaxed);
        s.eid1.store(e1, Ordering::Relaxed);
        s.qx_ptr.store(self.qx_lat.as_ptr() as usize, Ordering::Relaxed);
        s.sx_ptr.store(self.sx_lat.as_ptr() as usize, Ordering::Relaxed);
        s.bsum_ptr.store(self.bsum_lat.as_ptr() as usize, Ordering::Relaxed);
        s.h0_ptr.store(self.h_buf[0].as_mut_ptr() as usize, Ordering::Relaxed);
        s.h1_ptr.store(self.h_buf[1].as_mut_ptr() as usize, Ordering::Relaxed);
        s.y0_ptr.store(self.y_tmp[0].as_mut_ptr() as usize, Ordering::Relaxed);
        s.y1_ptr.store(self.y_tmp[1].as_mut_ptr() as usize, Ordering::Relaxed);
        self.sync_epoch(4);

        for i in 0..2 {
            let nz = &mut self.nz_buf[i];
            nz.clear();
            let h = &mut self.h_buf[i];
            match force_sparsity {
                None => {
                    for (k, &v) in h.iter().enumerate() {
                        if v > 0.0 {
                            nz.push(k as u16);
                        }
                    }
                }
                Some(sp) => {
                    let keep = ((1.0 - sp) * INTER_DIM as f32).round().clamp(0.0, INTER_DIM as f32) as usize;
                    for k in 0..keep {
                        if h[k] == 0.0 {
                            h[k] = 0.25;
                        }
                        nz.push(k as u16);
                    }
                }
            }
        }

        let s = &self.shared;
        s.qh0_ptr.store(self.nz_buf[0].as_ptr() as usize, Ordering::Relaxed);
        s.qh1_ptr.store(self.nz_buf[1].as_ptr() as usize, Ordering::Relaxed);
        s.sh0_ptr.store(self.nz_buf[0].len(), Ordering::Relaxed);
        s.sh1_ptr.store(self.nz_buf[1].len(), Ordering::Relaxed);
        self.sync_epoch(5);

        for j in 0..LATENT_DIM {
            y_out[j] = w0 * self.y_tmp[0][j] + w1 * self.y_tmp[1][j];
        }
    }

    #[inline]
    fn sync_epoch(&mut self, phase: usize) {
        self.shared.phase.store(phase, Ordering::Relaxed);
        self.shared.done.store(0, Ordering::Release);
        self.local_epoch += 1;
        self.shared.epoch.store(self.local_epoch, Ordering::Release);
        unsafe { run_worker_fused(&self.shared, 0) };
        let expected = self.shared.n_threads - 1;
        while self.shared.done.load(Ordering::Acquire) < expected {
            std::hint::spin_loop();
        }
    }

    pub fn run_two_cold_experts(
        &mut self,
        bank: &ColdExpertBank,
        eid0: usize,
        eid1: usize,
        w0: f32,
        w1: f32,
        x_latent: &[f32; LATENT_DIM],
        y_out: &mut [f32; LATENT_DIM],
    ) {
        let e0 = eid0 % bank.n_experts;
        let e1 = eid1 % bank.n_experts;

        self.shared.bank_ptr.store(bank as *const ColdExpertBank as usize, Ordering::Relaxed);
        self.shared.eid0.store(e0, Ordering::Relaxed);
        self.shared.eid1.store(e1, Ordering::Relaxed);
        self.shared.x_raw_ptr.store(x_latent.as_ptr() as usize, Ordering::Relaxed);
        self.shared.h0_ptr.store(self.h_buf[0].as_mut_ptr() as usize, Ordering::Relaxed);
        self.shared.h1_ptr.store(self.h_buf[1].as_mut_ptr() as usize, Ordering::Relaxed);
        self.shared.y0_ptr.store(self.y_tmp[0].as_mut_ptr() as usize, Ordering::Relaxed);
        self.shared.y1_ptr.store(self.y_tmp[1].as_mut_ptr() as usize, Ordering::Relaxed);

        match bank.format {
            ColdFormat::Mxfp4 => {
                unsafe {
                    prepare_x_split_mxfp4(
                        x_latent,
                        &mut self.x_even[..LATENT_DIM / 2],
                        &mut self.x_odd[..LATENT_DIM / 2],
                    );
                }
                self.shared.x_even_ptr.store(self.x_even.as_ptr() as usize, Ordering::Relaxed);
                self.shared.x_odd_ptr.store(self.x_odd.as_ptr() as usize, Ordering::Relaxed);
                self.sync_epoch(1);
                // MXFP4 w2 uses per-expert h_buf; fall back to two small dispatches
                for i in 0..2 {
                    unsafe {
                        prepare_x_split_mxfp4(
                            &self.h_buf[i],
                            &mut self.x_even[..INTER_DIM / 2],
                            &mut self.x_odd[..INTER_DIM / 2],
                        );
                    }
                    let e_id = if i == 0 { e0 } else { e1 };
                    self.shared.eid0.store(e_id, Ordering::Relaxed);
                    self.shared.eid1.store(e_id, Ordering::Relaxed);
                    self.shared.y0_ptr.store(self.y_tmp[i].as_mut_ptr() as usize, Ordering::Relaxed);
                    self.sync_epoch(3);
                }
            }
            ColdFormat::Q2_25 => {
                self.sync_epoch(1);
                self.sync_epoch(2);
            }
            ColdFormat::Q2_25Vnni => {
                // Single fused quantize + single barrier for BOTH experts w1, then single barrier for BOTH experts w2!
                quantize_act_i8_block32(x_latent, &mut self.qx_lat, &mut self.sx_lat, &mut self.bsum_lat);
                self.shared.qx_ptr.store(self.qx_lat.as_ptr() as usize, Ordering::Relaxed);
                self.shared.sx_ptr.store(self.sx_lat.as_ptr() as usize, Ordering::Relaxed);
                self.shared.bsum_ptr.store(self.bsum_lat.as_ptr() as usize, Ordering::Relaxed);
                self.shared.qh0_ptr.store(self.qh_buf[0].as_mut_ptr() as usize, Ordering::Relaxed);
                self.shared.qh1_ptr.store(self.qh_buf[1].as_mut_ptr() as usize, Ordering::Relaxed);
                self.shared.sh0_ptr.store(self.sh_buf[0].as_mut_ptr() as usize, Ordering::Relaxed);
                self.shared.sh1_ptr.store(self.sh_buf[1].as_mut_ptr() as usize, Ordering::Relaxed);
                self.shared.bh0_ptr.store(self.bh_buf[0].as_mut_ptr() as usize, Ordering::Relaxed);
                self.shared.bh1_ptr.store(self.bh_buf[1].as_mut_ptr() as usize, Ordering::Relaxed);

                // Phase 1: workers compute w1 for BOTH experts (fused 1 barrier)
                self.sync_epoch(1);

                // Quantize both intermediate h vectors (only 4096 elems each, ~2 us total!)
                quantize_act_i8_block32(&self.h_buf[0], &mut self.qh_buf[0], &mut self.sh_buf[0], &mut self.bh_buf[0]);
                quantize_act_i8_block32(&self.h_buf[1], &mut self.qh_buf[1], &mut self.sh_buf[1], &mut self.bh_buf[1]);

                // Phase 2: workers compute w2 for BOTH experts (fused 1 barrier!)
                self.sync_epoch(2);
            }
        }

        for j in 0..LATENT_DIM {
            y_out[j] = w0 * self.y_tmp[0][j] + w1 * self.y_tmp[1][j];
        }
    }
}

impl Drop for CpuExpertPool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        self.local_epoch += 1;
        self.shared.epoch.store(self.local_epoch, Ordering::Release);
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

unsafe fn run_worker_fused(s: &SharedWork, tid: usize) {
    let bank = &*(s.bank_ptr.load(Ordering::Relaxed) as *const ColdExpertBank);
    let eid0 = s.eid0.load(Ordering::Relaxed);
    let eid1 = s.eid1.load(Ordering::Relaxed);
    let phase = s.phase.load(Ordering::Relaxed);
    let n_threads = s.n_threads;

    if phase == 1 {
        let rows = INTER_DIM;
        let chunk = (rows + n_threads - 1) / n_threads;
        let rs = (tid * chunk).min(rows);
        let re = (rs + chunk).min(rows);
        if rs >= re {
            return;
        }
        let h0 = std::slice::from_raw_parts_mut(s.h0_ptr.load(Ordering::Relaxed) as *mut f32, INTER_DIM);
        let h1 = std::slice::from_raw_parts_mut(s.h1_ptr.load(Ordering::Relaxed) as *mut f32, INTER_DIM);
        let wp0 = &bank.w1_packed[eid0 * bank.w1_p_stride..(eid0 + 1) * bank.w1_p_stride];
        let ws0 = &bank.w1_scale[eid0 * bank.w1_s_stride..(eid0 + 1) * bank.w1_s_stride];
        let wp1 = &bank.w1_packed[eid1 * bank.w1_p_stride..(eid1 + 1) * bank.w1_p_stride];
        let ws1 = &bank.w1_scale[eid1 * bank.w1_s_stride..(eid1 + 1) * bank.w1_s_stride];

        match bank.format {
            ColdFormat::Mxfp4 => {
                let xe = std::slice::from_raw_parts(s.x_even_ptr.load(Ordering::Relaxed) as *const f32, LATENT_DIM / 2);
                let xo = std::slice::from_raw_parts(s.x_odd_ptr.load(Ordering::Relaxed) as *const f32, LATENT_DIM / 2);
                avx512_mxfp4_gemv_rows_presplit(wp0, ws0, xe, xo, h0, rs, re, LATENT_DIM, true);
                avx512_mxfp4_gemv_rows_presplit(wp1, ws1, xe, xo, h1, rs, re, LATENT_DIM, true);
            }
            ColdFormat::Q2_25 => {
                let x = std::slice::from_raw_parts(s.x_raw_ptr.load(Ordering::Relaxed) as *const f32, LATENT_DIM);
                avx512_q2_gemv_rows_fast(wp0, ws0, x, h0, rs, re, LATENT_DIM, true);
                avx512_q2_gemv_rows_fast(wp1, ws1, x, h1, rs, re, LATENT_DIM, true);
            }
            ColdFormat::Q2_25Vnni => {
                let qx = std::slice::from_raw_parts(s.qx_ptr.load(Ordering::Relaxed) as *const i8, LATENT_DIM);
                let sx = std::slice::from_raw_parts(s.sx_ptr.load(Ordering::Relaxed) as *const f32, LATENT_DIM / 32);
                let bs = std::slice::from_raw_parts(s.bsum_ptr.load(Ordering::Relaxed) as *const f32, LATENT_DIM / 32);
                avx512_vnni_q2_gemv_rows(wp0, ws0, qx, sx, bs, h0, rs, re, LATENT_DIM, true);
                avx512_vnni_q2_gemv_rows(wp1, ws1, qx, sx, bs, h1, rs, re, LATENT_DIM, true);
            }
        }
    } else if phase == 2 {
        let rows = LATENT_DIM;
        let chunk = (rows + n_threads - 1) / n_threads;
        let rs = (tid * chunk).min(rows);
        let re = (rs + chunk).min(rows);
        if rs >= re {
            return;
        }
        let y0 = std::slice::from_raw_parts_mut(s.y0_ptr.load(Ordering::Relaxed) as *mut f32, LATENT_DIM);
        let y1 = std::slice::from_raw_parts_mut(s.y1_ptr.load(Ordering::Relaxed) as *mut f32, LATENT_DIM);
        let wp0 = &bank.w2_packed[eid0 * bank.w2_p_stride..(eid0 + 1) * bank.w2_p_stride];
        let ws0 = &bank.w2_scale[eid0 * bank.w2_s_stride..(eid0 + 1) * bank.w2_s_stride];
        let wp1 = &bank.w2_packed[eid1 * bank.w2_p_stride..(eid1 + 1) * bank.w2_p_stride];
        let ws1 = &bank.w2_scale[eid1 * bank.w2_s_stride..(eid1 + 1) * bank.w2_s_stride];

        match bank.format {
            ColdFormat::Q2_25 => {
                let h0 = std::slice::from_raw_parts(s.h0_ptr.load(Ordering::Relaxed) as *const f32, INTER_DIM);
                let h1 = std::slice::from_raw_parts(s.h1_ptr.load(Ordering::Relaxed) as *const f32, INTER_DIM);
                avx512_q2_gemv_rows_fast(wp0, ws0, h0, y0, rs, re, INTER_DIM, false);
                avx512_q2_gemv_rows_fast(wp1, ws1, h1, y1, rs, re, INTER_DIM, false);
            }
            ColdFormat::Q2_25Vnni => {
                let qh0 = std::slice::from_raw_parts(s.qh0_ptr.load(Ordering::Relaxed) as *const i8, INTER_DIM);
                let sh0 = std::slice::from_raw_parts(s.sh0_ptr.load(Ordering::Relaxed) as *const f32, INTER_DIM / 32);
                let bh0 = std::slice::from_raw_parts(s.bh0_ptr.load(Ordering::Relaxed) as *const f32, INTER_DIM / 32);
                let qh1 = std::slice::from_raw_parts(s.qh1_ptr.load(Ordering::Relaxed) as *const i8, INTER_DIM);
                let sh1 = std::slice::from_raw_parts(s.sh1_ptr.load(Ordering::Relaxed) as *const f32, INTER_DIM / 32);
                let bh1 = std::slice::from_raw_parts(s.bh1_ptr.load(Ordering::Relaxed) as *const f32, INTER_DIM / 32);
                avx512_vnni_q2_gemv_rows(wp0, ws0, qh0, sh0, bh0, y0, rs, re, INTER_DIM, false);
                avx512_vnni_q2_gemv_rows(wp1, ws1, qh1, sh1, bh1, y1, rs, re, INTER_DIM, false);
            }
            ColdFormat::Mxfp4 => {}
        }
    } else if phase == 3 {
        let rows = LATENT_DIM;
        let chunk = (rows + n_threads - 1) / n_threads;
        let rs = (tid * chunk).min(rows);
        let re = (rs + chunk).min(rows);
        if rs >= re {
            return;
        }
        let wp = &bank.w2_packed[eid0 * bank.w2_p_stride..(eid0 + 1) * bank.w2_p_stride];
        let ws = &bank.w2_scale[eid0 * bank.w2_s_stride..(eid0 + 1) * bank.w2_s_stride];
        let y_slice = std::slice::from_raw_parts_mut(s.y0_ptr.load(Ordering::Relaxed) as *mut f32, LATENT_DIM);
        let xe = std::slice::from_raw_parts(s.x_even_ptr.load(Ordering::Relaxed) as *const f32, INTER_DIM / 2);
        let xo = std::slice::from_raw_parts(s.x_odd_ptr.load(Ordering::Relaxed) as *const f32, INTER_DIM / 2);
        avx512_mxfp4_gemv_rows_presplit(wp, ws, xe, xo, y_slice, rs, re, INTER_DIM, false);
    } else if phase == 4 {
        let bank = &*(s.bank_ptr.load(Ordering::Relaxed) as *const ColTiledW2Bank);
        let rows = INTER_DIM;
        let chunk = (rows + n_threads - 1) / n_threads;
        let rs = (tid * chunk).min(rows);
        let re = (rs + chunk).min(rows);
        if rs >= re {
            return;
        }
        let h0 = std::slice::from_raw_parts_mut(s.h0_ptr.load(Ordering::Relaxed) as *mut f32, INTER_DIM);
        let h1 = std::slice::from_raw_parts_mut(s.h1_ptr.load(Ordering::Relaxed) as *mut f32, INTER_DIM);
        let qx = std::slice::from_raw_parts(s.qx_ptr.load(Ordering::Relaxed) as *const i8, LATENT_DIM);
        let sx = std::slice::from_raw_parts(s.sx_ptr.load(Ordering::Relaxed) as *const f32, LATENT_DIM / 32);
        let bs = std::slice::from_raw_parts(s.bsum_ptr.load(Ordering::Relaxed) as *const f32, LATENT_DIM / 32);
        let wp0 = &bank.w1_packed[eid0 * bank.w1_p_stride..(eid0 + 1) * bank.w1_p_stride];
        let ws0 = &bank.w1_scale[eid0 * bank.w1_s_stride..(eid0 + 1) * bank.w1_s_stride];
        let wp1 = &bank.w1_packed[eid1 * bank.w1_p_stride..(eid1 + 1) * bank.w1_p_stride];
        let ws1 = &bank.w1_scale[eid1 * bank.w1_s_stride..(eid1 + 1) * bank.w1_s_stride];
        avx512_vnni_q2_gemv_rows(wp0, ws0, qx, sx, bs, h0, rs, re, LATENT_DIM, true);
        avx512_vnni_q2_gemv_rows(wp1, ws1, qx, sx, bs, h1, rs, re, LATENT_DIM, true);
    } else if phase == 5 {
        let bank = &*(s.bank_ptr.load(Ordering::Relaxed) as *const ColTiledW2Bank);
        let n_tiles32 = LATENT_DIM / 32;
        let tiles_per_t = (n_tiles32 + n_threads - 1) / n_threads;
        let out_start = (tid * tiles_per_t * 32).min(LATENT_DIM);
        let out_end = ((tid + 1) * tiles_per_t * 32).min(LATENT_DIM);
        if out_start >= out_end {
            return;
        }
        let h0 = std::slice::from_raw_parts(s.h0_ptr.load(Ordering::Relaxed) as *const f32, INTER_DIM);
        let h1 = std::slice::from_raw_parts(s.h1_ptr.load(Ordering::Relaxed) as *const f32, INTER_DIM);
        let nz0_len = s.sh0_ptr.load(Ordering::Relaxed);
        let nz1_len = s.sh1_ptr.load(Ordering::Relaxed);
        let nz0 = std::slice::from_raw_parts(s.qh0_ptr.load(Ordering::Relaxed) as *const u16, nz0_len);
        let nz1 = std::slice::from_raw_parts(s.qh1_ptr.load(Ordering::Relaxed) as *const u16, nz1_len);
        let y0 = std::slice::from_raw_parts_mut(s.y0_ptr.load(Ordering::Relaxed) as *mut f32, LATENT_DIM);
        let y1 = std::slice::from_raw_parts_mut(s.y1_ptr.load(Ordering::Relaxed) as *mut f32, LATENT_DIM);
        let wp0 = &bank.w2_col_packed[eid0 * bank.w2_col_p_stride..(eid0 + 1) * bank.w2_col_p_stride];
        let ws0 = &bank.w2_col_scale[eid0 * bank.w2_col_s_stride..(eid0 + 1) * bank.w2_col_s_stride];
        let wp1 = &bank.w2_col_packed[eid1 * bank.w2_col_p_stride..(eid1 + 1) * bank.w2_col_p_stride];
        let ws1 = &bank.w2_col_scale[eid1 * bank.w2_col_s_stride..(eid1 + 1) * bank.w2_col_s_stride];
        avx512_col_tiled_w2_zeroskip_tile(wp0, ws0, h0, nz0, y0, out_start, out_end);
        avx512_col_tiled_w2_zeroskip_tile(wp1, ws1, h1, nz1, y1, out_start, out_end);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{scalar_mxfp4_gemv, scalar_q2_gemv, Xorshift64};

    #[test]
    fn avx512_mxfp4_matches_scalar() {
        assert!(is_x86_feature_detected!("avx512f"));
        let cols = LATENT_DIM;
        let rows = 64;
        let mut wp = vec![0u8; rows * cols / 2];
        let mut ws = vec![0u8; rows * cols / 32];
        crate::quant::fill_random_mxfp4(&mut wp, &mut ws, 42);
        let mut rng = Xorshift64(1337);
        let x: Vec<f32> = (0..cols).map(|_| rng.next_f32_signed()).collect();
        let mut y_ref = vec![0.0f32; rows];
        let mut y_simd = vec![0.0f32; rows];
        scalar_mxfp4_gemv(&wp, &ws, &x, &mut y_ref, rows, cols);
        let mut xe = vec![0.0f32; cols / 2];
        let mut xo = vec![0.0f32; cols / 2];
        unsafe {
            prepare_x_split_mxfp4(&x, &mut xe, &mut xo);
            avx512_mxfp4_gemv_rows_presplit(&wp, &ws, &xe, &xo, &mut y_simd, 0, rows, cols, false);
        }
        let max_err = y_ref.iter().zip(&y_simd).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "max_err={max_err}");
    }

    #[test]
    fn avx512_q2_matches_scalar() {
        assert!(is_x86_feature_detected!("avx512f"));
        let cols = LATENT_DIM;
        let rows = 64;
        let mut wp = vec![0u8; rows * cols / 4];
        let mut ws = vec![0u8; rows * cols / 32];
        crate::quant::fill_random_q2(&mut wp, &mut ws, 99);
        let mut rng = Xorshift64(777);
        let x: Vec<f32> = (0..cols).map(|_| rng.next_f32_signed()).collect();
        let mut y_ref = vec![0.0f32; rows];
        let mut y_simd = vec![0.0f32; rows];
        scalar_q2_gemv(&wp, &ws, &x, &mut y_ref, rows, cols);
        unsafe {
            avx512_q2_gemv_rows_fast(&wp, &ws, &x, &mut y_simd, 0, rows, cols, false);
        }
        let max_err = y_ref.iter().zip(&y_simd).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "max_err={max_err}");
    }

    #[test]
    fn avx512_vnni_q2_matches_scalar() {
        assert!(is_x86_feature_detected!("avx512vnni"));
        let cols = LATENT_DIM;
        let rows = 64;
        let mut rng = Xorshift64(0xBEEF_1234);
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
        let max_err = y_ref.iter().zip(&y_vnni).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "vnni max_err={max_err}");
    }
}
