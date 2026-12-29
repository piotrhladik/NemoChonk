#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use crate::ffi::{INTER_DIM, LATENT_DIM, TOPK_EXPERTS};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

pub const COLD_W1_P_BYTES: usize = INTER_DIM * (LATENT_DIM / 4); // 786,432
pub const COLD_W1_S_BYTES: usize = INTER_DIM * (LATENT_DIM / 64) * 2; // group-64 FP16
pub const COLD_W2_P_BYTES: usize = LATENT_DIM * (INTER_DIM / 4); // 786,432
pub const COLD_W2_S_BYTES: usize = LATENT_DIM * (INTER_DIM / 64) * 2; // group-64 FP16
pub const LM_LEVELS: [f32; 4] = [-1.5104176, -0.45278004, 0.45278004, 1.5104176];
const LM_VNNI_UNIT: f32 = 1.5104176 / 10.0; // {0,7,13,20} - 10 = {-10,-3,+3,+10}

#[inline]
pub fn fwht64_inplace(x: &mut [f32]) {
    debug_assert_eq!(x.len(), 64);
    let mut h = 1usize;
    while h < 64 {
        let mut i = 0usize;
        while i < 64 {
            for j in 0..h {
                let a = x[i + j];
                let b = x[i + j + h];
                x[i + j] = a + b;
                x[i + j + h] = a - b;
            }
            i += h << 1;
        }
        h <<= 1;
    }
    for v in x.iter_mut() {
        *v *= 0.125;
    }
}

#[inline]
pub fn e8m0_to_f32(s: u8) -> f32 {
    if s == 255 {
        // Engine guard: map OCP NaN sentinel to 0.0 to prevent NaN propagation in GEMV.
        return 0.0;
    }
    if s == 0 {
        // OCP MX v1.0 UE8M0: e=0 represents 2^-127 (IEEE-754 f32 subnormal 0x0040_0000).
        return f32::from_bits(0x0040_0000);
    }
    f32::from_bits((s as u32) << 23)
}

#[inline]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return (sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 }) as u16;
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        return (sign | 0x7C00) as u16;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign as u16;
        }
        let m = (mant | 0x0080_0000) >> (1 - half_exp);
        let rounded = (m + 0x0000_1000) >> 13;
        return (sign | rounded) as u16;
    }
    let rounded = (mant + 0x0000_1000) >> 13;
    if rounded == 0x0400 {
        return (sign | (((half_exp + 1) as u32) << 10)) as u16;
    }
    (sign | ((half_exp as u32) << 10) | rounded) as u16
}

#[inline]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("f16c") {
            return unsafe { f16_to_f32_f16c(h) };
        }
    }
    f16_bits_to_f32_soft(h)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c")]
#[inline]
unsafe fn f16_to_f32_f16c(h: u16) -> f32 {
    let v = _mm_cvtsi32_si128(h as i32);
    _mm_cvtss_f32(_mm_cvtph_ps(v))
}

#[inline]
fn f16_bits_to_f32_soft(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
}

#[inline]
pub fn sqrelu_tanh_clamp(z: f32) -> f32 {
    if z <= 0.0 {
        return 0.0;
    }
    let t = 16.0 * (z * 0.0625).tanh();
    t * t
}

#[cfg(windows)]
mod win_affinity {
    const THREAD_PRIORITY_ABOVE_NORMAL: i32 = 1;
    extern "system" {
        fn GetCurrentThread() -> isize;
        fn SetThreadAffinityMask(h_thread: isize, mask: usize) -> usize;
        fn SetThreadPriority(h_thread: isize, priority: i32) -> i32;
    }
    pub fn pin(cpu: usize) -> bool {
        if cpu >= usize::BITS as usize {
            return false;
        }
        unsafe { SetThreadAffinityMask(GetCurrentThread(), 1usize << cpu) != 0 }
    }
    pub fn elevate() -> bool {
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) != 0 }
    }
}

#[cfg(target_os = "linux")]
mod linux_affinity {
    extern "C" {
        fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u8) -> i32;
    }
    pub fn pin(cpu: usize) -> bool {
        if cpu >= 1024 {
            return false;
        }
        let mut set = [0u8; 128];
        set[cpu / 8] |= 1u8 << (cpu % 8);
        unsafe { sched_setaffinity(0, set.len(), set.as_ptr()) == 0 }
    }
}

pub fn pin_current_thread_to_cpu(cpu: usize) -> bool {
    #[cfg(windows)]
    {
        win_affinity::pin(cpu)
    }
    #[cfg(target_os = "linux")]
    {
        linux_affinity::pin(cpu)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = cpu;
        false
    }
}

pub fn elevate_current_thread_priority() -> bool {
    #[cfg(windows)]
    {
        win_affinity::elevate()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Detect physical cores and reserve core 0 for GPU submit/sync.
/// Returns 1 logical CPU index per remaining physical core across 6C/8C/12C/16C CPUs.
pub fn detect_worker_cpus() -> Vec<usize> {
    if let Ok(env_val) = std::env::var("NCE_WORKER_CPUS") {
        let parsed: Vec<usize> = env_val
            .split(',')
            .filter_map(|s| s.trim().parse::<usize>().ok())
            .filter(|&c| c > 0 && c < usize::BITS as usize)
            .collect();
        if !parsed.is_empty() {
            return parsed;
        }
    }
    #[cfg(windows)]
    {
        const RELATION_PROCESSOR_CORE: u32 = 0;
        #[link(name = "kernel32")]
        extern "system" {
            fn GetLogicalProcessorInformationEx(
                relation: u32,
                buf: *mut u8,
                ret_len: *mut u32,
            ) -> i32;
        }
        unsafe {
            let mut len = 0u32;
            GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, std::ptr::null_mut(), &mut len);
            if len > 0 {
                let mut buf = vec![0u8; len as usize];
                if GetLogicalProcessorInformationEx(
                    RELATION_PROCESSOR_CORE,
                    buf.as_mut_ptr(),
                    &mut len,
                ) != 0
                {
                    let mut workers = Vec::new();
                    let mut off = 0usize;
                    while off + 48 <= len as usize {
                        let rel = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
                        let size = u32::from_le_bytes(buf[off + 4..off + 8].try_into().unwrap()) as usize;
                        if size == 0 || off + size > len as usize {
                            break;
                        }
                        if rel == RELATION_PROCESSOR_CORE {
                            // GROUP_AFFINITY starts at offset 32 (mask: usize, group: u16)
                            let mask = usize::from_le_bytes(
                                buf[off + 32..off + 32 + std::mem::size_of::<usize>()]
                                    .try_into()
                                    .unwrap(),
                            );
                            let first_lp = mask.trailing_zeros() as usize;
                            if mask != 0 && first_lp != 0 && (mask & 1) == 0 {
                                workers.push(first_lp);
                            }
                        }
                        off += size;
                    }
                    if !workers.is_empty() {
                        workers.sort_unstable();
                        return workers;
                    }
                }
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu") {
            let mut by_core: std::collections::BTreeMap<u32, usize> =
                std::collections::BTreeMap::new();
            for entry in entries.flatten() {
                let name = entry.file_name();
                let s = name.to_string_lossy();
                let Some(id_str) = s.strip_prefix("cpu") else {
                    continue;
                };
                let Ok(lp) = id_str.parse::<usize>() else {
                    continue;
                };
                let core_path = entry.path().join("topology/core_id");
                if let Ok(cid_str) = std::fs::read_to_string(core_path) {
                    if let Ok(cid) = cid_str.trim().parse::<u32>() {
                        by_core.entry(cid).or_insert(lp);
                    }
                }
            }
            let mut workers: Vec<usize> = by_core.into_values().filter(|&lp| lp != 0).collect();
            if !workers.is_empty() {
                workers.sort_unstable();
                return workers;
            }
        }
    }
    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(6);
    if avail >= 4 && avail % 2 == 0 {
        (1..(avail / 2)).map(|c| c * 2).collect()
    } else {
        (1..avail).collect()
    }
}

#[inline]
fn quantize_act_i8_block32(x: &[f32], q_out: &mut [i8], s_out: &mut [f32], bsum_out: &mut [f32]) {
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
        s_out[b] = scale;
        bsum_out[b] = sum_i32 as f32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vnni",
    enable = "f16c"
)]
unsafe fn avx512_vnni_q2_gemv_rows(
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
    fwht64_lm: bool,
) {
    let n_blocks = cols / 32;
    let n_groups = cols / 64;
    let p_row = cols / 4;
    let shift = usize::from(w_scale.len() == w_packed.len() / 8);
    let mask_03 = _mm512_set1_epi32(0x0303_0303u32 as i32);
    let shifts = _mm512_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2, 4, 4, 4, 4, 6, 6, 6, 6);
    let lm_u8_lut = _mm512_setr_epi32(
        0x140D_0700u32 as i32,
        0,
        0,
        0,
        0x140D_0700u32 as i32,
        0,
        0,
        0,
        0x140D_0700u32 as i32,
        0,
        0,
        0,
        0x140D_0700u32 as i32,
        0,
        0,
        0,
    );
    let scale_unit = if fwht64_lm { LM_VNNI_UNIT } else { 1.0 };
    let bias_mul = if fwht64_lm { 10.0 } else { 1.0 };
    let zero_i = _mm512_setzero_si512();
    let wp_base = w_packed.as_ptr();
    let qx_base = q_x.as_ptr();
    let sx_base = s_x.as_ptr();
    let bx_base = x_bsum.as_ptr();

    for r in row_start..row_end {
        let wp = wp_base.add(r * p_row);
        if r + 2 < row_end {
            let pf = wp_base.add((r + 2) * p_row) as *const i8;
            _mm_prefetch(pf, _MM_HINT_T0);
            _mm_prefetch(pf.add(64), _MM_HINT_T0);
            _mm_prefetch(pf.add(128), _MM_HINT_T0);
        }
        let ws = w_scale.as_ptr().add((r * n_blocks * 2) >> shift) as *const u16;
        let mut tot0 = _mm512_setzero_ps();
        let mut tot1 = _mm512_setzero_ps();
        let mut tot2 = _mm512_setzero_ps();
        let mut tot3 = _mm512_setzero_ps();
        let mut bias_acc = 0.0f32;
        let mut g = 0usize;
        if shift == 1 {
            while g + 3 < n_groups {
                let s4 = _mm_cvtph_ps(_mm_loadl_epi64(ws.add(g) as *const __m128i));
                let mut sw = [0.0f32; 4];
                _mm_storeu_ps(sw.as_mut_ptr(), s4);
                let b0 = g * 2;
                macro_rules! step_g64 {
                    ($k:expr, $tot:ident) => {{
                        let swk = sw[$k] * scale_unit;
                        let bk = b0 + $k * 2;
                        let effa = swk * (*sx_base.add(bk));
                        let effb = swk * (*sx_base.add(bk + 1));
                        let qx = _mm512_loadu_si512(qx_base.add((g + $k) * 64) as *const __m512i);
                        let z = _mm512_broadcast_i32x4(_mm_loadu_si128(
                            wp.add((g + $k) * 16) as *const __m128i
                        ));
                        let raw_c = _mm512_and_si512(_mm512_srlv_epi32(z, shifts), mask_03);
                        let c = if fwht64_lm {
                            _mm512_shuffle_epi8(lm_u8_lut, raw_c)
                        } else {
                            raw_c
                        };
                        let a = _mm512_dpbusd_epi32(zero_i, c, qx);
                        let sv = _mm512_mask_blend_ps(
                            0xFF00u16,
                            _mm512_set1_ps(effa),
                            _mm512_set1_ps(effb),
                        );
                        $tot = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a), sv, $tot);
                        bias_acc += effa * (*bx_base.add(bk)) + effb * (*bx_base.add(bk + 1));
                    }};
                }
                step_g64!(0, tot0);
                step_g64!(1, tot1);
                step_g64!(2, tot2);
                step_g64!(3, tot3);
                g += 4;
            }
        }
        while g + 1 < n_groups {
            let b0 = g * 2;
            let eff0a = f16_to_f32_f16c(*ws.add(b0 >> shift)) * scale_unit * (*sx_base.add(b0));
            let eff0b =
                f16_to_f32_f16c(*ws.add((b0 + 1) >> shift)) * scale_unit * (*sx_base.add(b0 + 1));
            let eff1a =
                f16_to_f32_f16c(*ws.add((b0 + 2) >> shift)) * scale_unit * (*sx_base.add(b0 + 2));
            let eff1b =
                f16_to_f32_f16c(*ws.add((b0 + 3) >> shift)) * scale_unit * (*sx_base.add(b0 + 3));

            let qx0 = _mm512_loadu_si512(qx_base.add(g * 64) as *const __m512i);
            let z0 = _mm512_broadcast_i32x4(_mm_loadu_si128(wp.add(g * 16) as *const __m128i));
            let raw0 = _mm512_and_si512(_mm512_srlv_epi32(z0, shifts), mask_03);
            let c0 = if fwht64_lm {
                _mm512_shuffle_epi8(lm_u8_lut, raw0)
            } else {
                raw0
            };
            let a0 = _mm512_dpbusd_epi32(zero_i, c0, qx0);
            let sv0 = _mm512_mask_blend_ps(0xFF00u16, _mm512_set1_ps(eff0a), _mm512_set1_ps(eff0b));
            tot0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0), sv0, tot0);

            let qx1 = _mm512_loadu_si512(qx_base.add((g + 1) * 64) as *const __m512i);
            let z1 =
                _mm512_broadcast_i32x4(_mm_loadu_si128(wp.add((g + 1) * 16) as *const __m128i));
            let raw1 = _mm512_and_si512(_mm512_srlv_epi32(z1, shifts), mask_03);
            let c1 = if fwht64_lm {
                _mm512_shuffle_epi8(lm_u8_lut, raw1)
            } else {
                raw1
            };
            let a1 = _mm512_dpbusd_epi32(zero_i, c1, qx1);
            let sv1 = _mm512_mask_blend_ps(0xFF00u16, _mm512_set1_ps(eff1a), _mm512_set1_ps(eff1b));
            tot1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1), sv1, tot1);

            bias_acc += eff0a * (*bx_base.add(b0))
                + eff0b * (*bx_base.add(b0 + 1))
                + eff1a * (*bx_base.add(b0 + 2))
                + eff1b * (*bx_base.add(b0 + 3));
            g += 2;
        }
        while g < n_groups {
            let b0 = g * 2;
            let eff0a = f16_to_f32_f16c(*ws.add(b0 >> shift)) * scale_unit * (*sx_base.add(b0));
            let eff0b =
                f16_to_f32_f16c(*ws.add((b0 + 1) >> shift)) * scale_unit * (*sx_base.add(b0 + 1));
            let qx0 = _mm512_loadu_si512(qx_base.add(g * 64) as *const __m512i);
            let z0 = _mm512_broadcast_i32x4(_mm_loadu_si128(wp.add(g * 16) as *const __m128i));
            let raw0 = _mm512_and_si512(_mm512_srlv_epi32(z0, shifts), mask_03);
            let c0 = if fwht64_lm {
                _mm512_shuffle_epi8(lm_u8_lut, raw0)
            } else {
                raw0
            };
            let a0 = _mm512_dpbusd_epi32(zero_i, c0, qx0);
            let sv0 = _mm512_mask_blend_ps(0xFF00u16, _mm512_set1_ps(eff0a), _mm512_set1_ps(eff0b));
            tot0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0), sv0, tot0);
            bias_acc += eff0a * (*bx_base.add(b0)) + eff0b * (*bx_base.add(b0 + 1));
            g += 1;
        }
        let s01 = _mm512_add_ps(tot0, tot1);
        let s23 = _mm512_add_ps(tot2, tot3);
        let sum = _mm512_reduce_add_ps(_mm512_add_ps(s01, s23)) - bias_acc * bias_mul;
        *y.get_unchecked_mut(r - row_start) = if apply_sqrelu {
            sqrelu_tanh_clamp(sum)
        } else {
            sum
        };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw", enable = "f16c")]
unsafe fn avx512_col_tiled_w2_zeroskip_tile(
    w2_col_packed: &[u8],
    w2_col_scale: &[u8],
    h: &[f32],
    nz_idx: &[u16],
    y_out: &mut [f32],
    out_start: usize,
    out_end: usize,
    rw: f32,
    fwht64_lm: bool,
) {
    let p_slice = LATENT_DIM / 4;
    let group = if w2_col_scale.len() == COLD_W2_S_BYTES {
        64
    } else {
        32
    };
    let s_slice = LATENT_DIM / group;
    let shift_idx = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    let mask_3 = _mm512_set1_epi32(3);
    let q2_lut = if fwht64_lm {
        _mm512_setr_ps(
            LM_LEVELS[0],
            LM_LEVELS[1],
            LM_LEVELS[2],
            LM_LEVELS[3],
            LM_LEVELS[0],
            LM_LEVELS[1],
            LM_LEVELS[2],
            LM_LEVELS[3],
            LM_LEVELS[0],
            LM_LEVELS[1],
            LM_LEVELS[2],
            LM_LEVELS[3],
            LM_LEVELS[0],
            LM_LEVELS[1],
            LM_LEVELS[2],
            LM_LEVELS[3],
        )
    } else {
        _mm512_setr_ps(
            -1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0,
        )
    };
    let ws_u16 = w2_col_scale.as_ptr() as *const u16;
    let wp_base = w2_col_packed.as_ptr();
    let n_tiles = (out_end - out_start) / 64;
    if group == 64 && (n_tiles == 2 || n_tiles == 3) {
        let base0 = out_start;
        let b0_p = base0 / 4;
        let b0_s = base0 / 64;
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut acc2 = _mm512_setzero_ps();
        let mut acc3 = _mm512_setzero_ps();
        let mut acc4 = _mm512_setzero_ps();
        let mut acc5 = _mm512_setzero_ps();
        let mut acc6 = _mm512_setzero_ps();
        let mut acc7 = _mm512_setzero_ps();
        let mut acc8 = _mm512_setzero_ps();
        let mut acc9 = _mm512_setzero_ps();
        let mut acc10 = _mm512_setzero_ps();
        let mut acc11 = _mm512_setzero_ps();
        let nz_len = nz_idx.len();
        for i in 0..nz_len {
            let k = *nz_idx.get_unchecked(i) as usize;
            if i + 2 < nz_len {
                let kf = *nz_idx.get_unchecked(i + 2) as usize;
                _mm_prefetch(wp_base.add(kf * p_slice + b0_p) as *const i8, _MM_HINT_T0);
            }
            let hk = *h.get_unchecked(k);
            let s_ptr = ws_u16.add(k * 12 + b0_s);
            let ptr = wp_base.add(k * p_slice + b0_p).cast::<i32>();

            let lut0 = _mm512_mul_ps(q2_lut, _mm512_set1_ps(hk * f16_to_f32_f16c(*s_ptr)));
            let c0 = _mm512_and_si512(
                _mm512_srlv_epi32(_mm512_set1_epi32(ptr.add(0).read_unaligned()), shift_idx),
                mask_3,
            );
            let c1 = _mm512_and_si512(
                _mm512_srlv_epi32(_mm512_set1_epi32(ptr.add(1).read_unaligned()), shift_idx),
                mask_3,
            );
            let c2 = _mm512_and_si512(
                _mm512_srlv_epi32(_mm512_set1_epi32(ptr.add(2).read_unaligned()), shift_idx),
                mask_3,
            );
            let c3 = _mm512_and_si512(
                _mm512_srlv_epi32(_mm512_set1_epi32(ptr.add(3).read_unaligned()), shift_idx),
                mask_3,
            );
            acc0 = _mm512_add_ps(acc0, _mm512_permutexvar_ps(c0, lut0));
            acc1 = _mm512_add_ps(acc1, _mm512_permutexvar_ps(c1, lut0));
            acc2 = _mm512_add_ps(acc2, _mm512_permutexvar_ps(c2, lut0));
            acc3 = _mm512_add_ps(acc3, _mm512_permutexvar_ps(c3, lut0));

            let lut1 = _mm512_mul_ps(q2_lut, _mm512_set1_ps(hk * f16_to_f32_f16c(*s_ptr.add(1))));
            let c4 = _mm512_and_si512(
                _mm512_srlv_epi32(_mm512_set1_epi32(ptr.add(4).read_unaligned()), shift_idx),
                mask_3,
            );
            let c5 = _mm512_and_si512(
                _mm512_srlv_epi32(_mm512_set1_epi32(ptr.add(5).read_unaligned()), shift_idx),
                mask_3,
            );
            let c6 = _mm512_and_si512(
                _mm512_srlv_epi32(_mm512_set1_epi32(ptr.add(6).read_unaligned()), shift_idx),
                mask_3,
            );
            let c7 = _mm512_and_si512(
                _mm512_srlv_epi32(_mm512_set1_epi32(ptr.add(7).read_unaligned()), shift_idx),
                mask_3,
            );
            acc4 = _mm512_add_ps(acc4, _mm512_permutexvar_ps(c4, lut1));
            acc5 = _mm512_add_ps(acc5, _mm512_permutexvar_ps(c5, lut1));
            acc6 = _mm512_add_ps(acc6, _mm512_permutexvar_ps(c6, lut1));
            acc7 = _mm512_add_ps(acc7, _mm512_permutexvar_ps(c7, lut1));

            if n_tiles == 3 {
                let lut2 =
                    _mm512_mul_ps(q2_lut, _mm512_set1_ps(hk * f16_to_f32_f16c(*s_ptr.add(2))));
                let c8 = _mm512_and_si512(
                    _mm512_srlv_epi32(_mm512_set1_epi32(ptr.add(8).read_unaligned()), shift_idx),
                    mask_3,
                );
                let c9 = _mm512_and_si512(
                    _mm512_srlv_epi32(_mm512_set1_epi32(ptr.add(9).read_unaligned()), shift_idx),
                    mask_3,
                );
                let c10 = _mm512_and_si512(
                    _mm512_srlv_epi32(_mm512_set1_epi32(ptr.add(10).read_unaligned()), shift_idx),
                    mask_3,
                );
                let c11 = _mm512_and_si512(
                    _mm512_srlv_epi32(_mm512_set1_epi32(ptr.add(11).read_unaligned()), shift_idx),
                    mask_3,
                );
                acc8 = _mm512_add_ps(acc8, _mm512_permutexvar_ps(c8, lut2));
                acc9 = _mm512_add_ps(acc9, _mm512_permutexvar_ps(c9, lut2));
                acc10 = _mm512_add_ps(acc10, _mm512_permutexvar_ps(c10, lut2));
                acc11 = _mm512_add_ps(acc11, _mm512_permutexvar_ps(c11, lut2));
            }
        }
        let rw_v = _mm512_set1_ps(rw);
        let yp = y_out.as_mut_ptr();
        macro_rules! fma_store {
            ($idx:expr, $acc:ident) => {{
                let p = yp.add($idx * 16);
                _mm512_storeu_ps(p, _mm512_fmadd_ps(rw_v, $acc, _mm512_loadu_ps(p)));
            }};
        }
        fma_store!(0, acc0);
        fma_store!(1, acc1);
        fma_store!(2, acc2);
        fma_store!(3, acc3);
        fma_store!(4, acc4);
        fma_store!(5, acc5);
        fma_store!(6, acc6);
        fma_store!(7, acc7);
        if n_tiles == 3 {
            fma_store!(8, acc8);
            fma_store!(9, acc9);
            fma_store!(10, acc10);
            fma_store!(11, acc11);
        }
        return;
    }
    if group == 64 {
        for base in (out_start..out_end).step_by(64) {
            let mut acc = [_mm512_setzero_ps(); 4];
            for &idx in nz_idx {
                let k = idx as usize;
                let scale = f16_to_f32_f16c(*ws_u16.add(k * 12 + base / 64));
                let lut = _mm512_mul_ps(q2_lut, _mm512_set1_ps(*h.get_unchecked(k) * scale));
                let ptr = wp_base.add(k * p_slice + base / 4).cast::<i32>();
                for (j, a) in acc.iter_mut().enumerate() {
                    let bits = _mm512_set1_epi32(ptr.add(j).read_unaligned());
                    let codes = _mm512_and_si512(_mm512_srlv_epi32(bits, shift_idx), mask_3);
                    *a = _mm512_add_ps(*a, _mm512_permutexvar_ps(codes, lut));
                }
            }
            let rw_v = _mm512_set1_ps(rw);
            for (j, a) in acc.into_iter().enumerate() {
                let p = y_out.as_mut_ptr().add(base - out_start + j * 16);
                _mm512_storeu_ps(p, _mm512_fmadd_ps(rw_v, a, _mm512_loadu_ps(p)));
            }
        }
        return;
    }
    for base in (out_start..out_end).step_by(32) {
        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let bp_off = base / 4;
        let bs_off = base / group;
        for &k_u16 in nz_idx {
            let k = k_u16 as usize;
            let hk = *h.get_unchecked(k);
            let bp = wp_base.add(k * p_slice + bp_off);
            let bs = *ws_u16.add(k * s_slice + bs_off);
            let e = _mm512_mul_ps(q2_lut, _mm512_set1_ps(hk * f16_to_f32_f16c(bs)));
            let u0 = (bp as *const u32).read_unaligned() as i32;
            let u1 = (bp.add(4) as *const u32).read_unaligned() as i32;
            let c0 = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32(u0), shift_idx), mask_3);
            let c1 = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32(u1), shift_idx), mask_3);
            a0 = _mm512_add_ps(a0, _mm512_permutexvar_ps(c0, e));
            a1 = _mm512_add_ps(a1, _mm512_permutexvar_ps(c1, e));
        }
        let rw_v = _mm512_set1_ps(rw);
        let p0 = y_out.as_mut_ptr().add(base - out_start);
        let p1 = p0.add(16);
        _mm512_storeu_ps(p0, _mm512_fmadd_ps(rw_v, a0, _mm512_loadu_ps(p0)));
        _mm512_storeu_ps(p1, _mm512_fmadd_ps(rw_v, a1, _mm512_loadu_ps(p1)));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn compact_nonzero_avx512(h: &[f32], out: &mut Vec<u16>) {
    out.clear();
    out.reserve(h.len());
    let zero = _mm512_setzero_ps();
    let dst = out.as_mut_ptr();
    let mut count = 0usize;
    let mut base = 0usize;
    while base + 16 <= h.len() {
        let v = _mm512_loadu_ps(h.as_ptr().add(base));
        let mut mask = _mm512_cmp_ps_mask(v, zero, _CMP_GT_OQ);
        while mask != 0 {
            let tz = mask.trailing_zeros() as usize;
            *dst.add(count) = (base + tz) as u16;
            count += 1;
            mask &= mask - 1;
        }
        base += 16;
    }
    while base < h.len() {
        if *h.get_unchecked(base) > 0.0 {
            *dst.add(count) = base as u16;
            count += 1;
        }
        base += 1;
    }
    out.set_len(count);
}

#[repr(align(64))]
struct SharedColdWork {
    epoch: AtomicUsize,
    done: AtomicUsize,
    stop: AtomicBool,
    n_threads: usize,
    group64: bool,
    fwht64_lm: bool,
    phase: AtomicUsize, // 1=w1, 2=w2 rowmajor, 3=w2 coltiled zeroskip
    w1p_ptr: AtomicUsize,
    w1s_ptr: AtomicUsize,
    w2p_ptr: AtomicUsize,
    w2s_ptr: AtomicUsize,
    qx_ptr: AtomicUsize,
    sx_ptr: AtomicUsize,
    bx_ptr: AtomicUsize,
    h_ptr: AtomicUsize,
    nz_ptr: AtomicUsize,
    nz_len: AtomicUsize,
    y_ptr: AtomicUsize,
    rw_bits: AtomicUsize,
}

pub struct EngineCpuPool {
    shared: Arc<SharedColdWork>,
    workers: Vec<JoinHandle<()>>,
    local_epoch: usize,
    qx: Vec<i8>,
    sx: Vec<f32>,
    bx: Vec<f32>,
    qh: Vec<i8>,
    sh: Vec<f32>,
    bh: Vec<f32>,
    h: Vec<f32>,
    nz: Vec<u16>,
    y_tmp: Vec<f32>,
    chunk_scratch: Option<ChunkScratch>,
    /// Host time inside prefill worker barriers. Overlaps GPU execution.
    pub prefill_workers: std::time::Duration,
    pub record: bool,
    pub playback: bool,
    pub samples: Vec<[u16; LATENT_DIM]>,
    pub cursor: usize,
    pub total_neurons: AtomicU64,
    pub zero_neurons: AtomicU64,
}

impl EngineCpuPool {
    pub fn new_pinned(cpus: &[usize], group64: bool) -> Self {
        Self::new_pinned_with_mode(cpus, group64, false)
    }

    pub fn new_pinned_with_mode(cpus: &[usize], group64: bool, fwht64_lm: bool) -> Self {
        let n_threads = cpus.len();
        let shared = Arc::new(SharedColdWork {
            epoch: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            n_threads,
            group64,
            fwht64_lm,
            phase: AtomicUsize::new(0),
            w1p_ptr: AtomicUsize::new(0),
            w1s_ptr: AtomicUsize::new(0),
            w2p_ptr: AtomicUsize::new(0),
            w2s_ptr: AtomicUsize::new(0),
            qx_ptr: AtomicUsize::new(0),
            sx_ptr: AtomicUsize::new(0),
            bx_ptr: AtomicUsize::new(0),
            h_ptr: AtomicUsize::new(0),
            nz_ptr: AtomicUsize::new(0),
            nz_len: AtomicUsize::new(0),
            y_ptr: AtomicUsize::new(0),
            rw_bits: AtomicUsize::new(0),
        });
        let mut workers = Vec::with_capacity(n_threads);
        for tid in 0..n_threads {
            let s = Arc::clone(&shared);
            let cpu = cpus[tid];
            workers.push(thread::spawn(move || {
                let _ = pin_current_thread_to_cpu(cpu);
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
                    unsafe { run_worker(&s, tid) };
                    s.done.fetch_add(1, Ordering::Release);
                }
            }));
        }
        Self {
            shared,
            workers,
            local_epoch: 0,
            qx: vec![0i8; LATENT_DIM],
            sx: vec![0.0; LATENT_DIM / 32],
            bx: vec![0.0; LATENT_DIM / 32],
            qh: vec![0i8; INTER_DIM],
            sh: vec![0.0; INTER_DIM / 32],
            bh: vec![0.0; INTER_DIM / 32],
            h: vec![0.0; INTER_DIM],
            nz: Vec::with_capacity(INTER_DIM),
            y_tmp: vec![0.0; LATENT_DIM],
            chunk_scratch: None,
            prefill_workers: std::time::Duration::ZERO,
            record: false,
            playback: false,
            samples: Vec::new(),
            cursor: 0,
            total_neurons: AtomicU64::new(0),
            zero_neurons: AtomicU64::new(0),
        }
    }

    #[inline]
    fn sync_epoch(&mut self, phase: usize) {
        self.shared.phase.store(phase, Ordering::Relaxed);
        self.shared.done.store(0, Ordering::Release);
        self.local_epoch += 1;
        self.shared.epoch.store(self.local_epoch, Ordering::Release);
        let expected = self.shared.n_threads;
        while self.shared.done.load(Ordering::Acquire) < expected {
            std::hint::spin_loop();
        }
    }

    /// Runs `0..=TOPK_EXPERTS` cold experts for one layer and accumulates weighted outputs into `y_out`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_cold_experts(
        &mut self,
        cold_count: usize,
        w_slices: &[(*const u8, *const u8, *const u8, *const u8); TOPK_EXPERTS],
        weights: &[f32; TOPK_EXPERTS],
        x_latent: &[f32; LATENT_DIM],
        y_out: &mut [f32; LATENT_DIM],
        col_tiled_w2: bool,
        track_sparsity: bool,
    ) {
        y_out.fill(0.0);
        if cold_count == 0 {
            return;
        }
        if self.shared.fwht64_lm {
            let mut x_rot = *x_latent;
            for chunk in x_rot.chunks_exact_mut(64) {
                fwht64_inplace(chunk);
            }
            quantize_act_i8_block32(&x_rot, &mut self.qx, &mut self.sx, &mut self.bx);
        } else {
            quantize_act_i8_block32(x_latent, &mut self.qx, &mut self.sx, &mut self.bx);
        }
        for c in 0..cold_count {
            let (w1p, w1s, w2p, w2s) = w_slices[c];
            let s = &self.shared;
            s.w1p_ptr.store(w1p as usize, Ordering::Relaxed);
            s.w1s_ptr.store(w1s as usize, Ordering::Relaxed);
            s.w2p_ptr.store(w2p as usize, Ordering::Relaxed);
            s.w2s_ptr.store(w2s as usize, Ordering::Relaxed);
            s.qx_ptr.store(self.qx.as_ptr() as usize, Ordering::Relaxed);
            s.sx_ptr.store(self.sx.as_ptr() as usize, Ordering::Relaxed);
            s.bx_ptr.store(self.bx.as_ptr() as usize, Ordering::Relaxed);
            s.h_ptr
                .store(self.h.as_mut_ptr() as usize, Ordering::Relaxed);
            s.y_ptr
                .store(self.y_tmp.as_mut_ptr() as usize, Ordering::Relaxed);
            self.sync_epoch(1);

            if track_sparsity || col_tiled_w2 {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    compact_nonzero_avx512(&self.h, &mut self.nz);
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    self.nz.clear();
                    for (k, &v) in self.h.iter().enumerate() {
                        if v > 0.0 {
                            self.nz.push(k as u16);
                        }
                    }
                }
                if track_sparsity {
                    self.total_neurons
                        .fetch_add(INTER_DIM as u64, Ordering::Relaxed);
                    self.zero_neurons
                        .fetch_add((INTER_DIM - self.nz.len()) as u64, Ordering::Relaxed);
                }
            }

            if col_tiled_w2 {
                let s = &self.shared;
                s.nz_ptr.store(self.nz.as_ptr() as usize, Ordering::Relaxed);
                s.nz_len.store(self.nz.len(), Ordering::Relaxed);
                s.y_ptr
                    .store(y_out.as_mut_ptr() as usize, Ordering::Relaxed);
                s.rw_bits
                    .store(weights[c].to_bits() as usize, Ordering::Relaxed);
                self.sync_epoch(3);
            } else {
                quantize_act_i8_block32(&self.h, &mut self.qh, &mut self.sh, &mut self.bh);
                let s = &self.shared;
                s.qx_ptr.store(self.qh.as_ptr() as usize, Ordering::Relaxed);
                s.sx_ptr.store(self.sh.as_ptr() as usize, Ordering::Relaxed);
                s.bx_ptr.store(self.bh.as_ptr() as usize, Ordering::Relaxed);
                self.sync_epoch(2);
                let rw = weights[c];
                for j in 0..LATENT_DIM {
                    y_out[j] += rw * self.y_tmp[j];
                }
            }
        }
        if self.shared.fwht64_lm {
            for chunk in y_out.chunks_exact_mut(64) {
                fwht64_inplace(chunk);
            }
        }
    }

    /// Concurrently serves GPU mailbox requests `start_seq..=end_seq` on the unified pinned
    /// 5-core pool while the GPU executes GDP/MQA mixers, shared experts, and hot experts.
    #[allow(clippy::too_many_arguments)]
    pub fn serve_mailbox_range(
        &mut self,
        mb: &crate::ffi::MappedMailbox,
        start_seq: u32,
        end_seq: u32,
        cold_ptrs: &[Vec<crate::loader::ColdExpertPtrs>],
        col_tiled_w2: bool,
        track_stats: bool,
        counts_out: &mut [[u64; crate::ffi::NUM_EXPERTS]],
    ) -> (u64, u64, usize) {
        let mut hot_sum = 0u64;
        let mut cold_sum = 0u64;
        let mut tok_cold = 0usize;
        let mut x_lat = [0.0f32; LATENT_DIM];
        let mut y_cold = [0.0f32; LATENT_DIM];
        let mut w_ptrs = [(
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
        ); TOPK_EXPERTS];
        let mut c_weights = [0.0f32; TOPK_EXPERTS];

        for seq in start_seq..=end_seq {
            while mb.host_ref().req_seq.load(Ordering::Acquire) < seq {
                std::hint::spin_loop();
            }
            let mb_r = mb.host_ref();
            let mp = mb_r.layer_id as usize;
            let cc = mb_r.cold_count as usize;
            let hc = mb_r.hot_count as usize;
            if track_stats {
                hot_sum += hc as u64;
                cold_sum += cc as u64;
                tok_cold += cc;
                for k in 0..TOPK_EXPERTS {
                    let eid = mb_r.topk_ids[k] as usize;
                    if eid < crate::ffi::NUM_EXPERTS && mp < counts_out.len() {
                        counts_out[mp][eid] += 1;
                    }
                }
            }
            if self.playback {
                mb.host_mut().y_cold = self.samples[self.cursor];
                self.cursor += 1;
            } else if cc > 0 {
                for i in 0..LATENT_DIM {
                    x_lat[i] = f16_bits_to_f32(mb_r.x_latent[i]);
                }
                for c in 0..cc {
                    let eid = mb_r.cold_ids[c] as usize;
                    let cp = cold_ptrs[mp][eid];
                    w_ptrs[c] = (cp.w1p, cp.w1s, cp.w2p, cp.w2s);
                    c_weights[c] = mb_r.cold_weights[c];
                }
                self.run_cold_experts(
                    cc,
                    &w_ptrs,
                    &c_weights,
                    &x_lat,
                    &mut y_cold,
                    col_tiled_w2,
                    track_stats,
                );
                let mb_w = mb.host_mut();
                for i in 0..LATENT_DIM {
                    mb_w.y_cold[i] = f32_to_f16_bits(y_cold[i]);
                }
            } else {
                let mb_w = mb.host_mut();
                mb_w.y_cold.fill(0);
            }
            if self.record {
                self.samples.push(mb.host_ref().y_cold);
            }
            mb.host_ref().ack_seq.store(seq, Ordering::Release);
        }
        (hot_sum, cold_sum, tok_cold)
    }
}

impl Drop for EngineCpuPool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        self.local_epoch += 1;
        self.shared.epoch.store(self.local_epoch, Ordering::Release);
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

struct ChunkScratch {
    groups: Vec<Vec<usize>>,
    active: Vec<usize>,
    output: Vec<f32>,
}

// One worker owns all routes to an expert. The output rows are disjoint;
// reduce in original router order only after all experts have finished.
struct ColdChunk {
    q: [[i8; 768]; 32],
    scale: [[f32; 24]; 32],
    bias: [[f32; 24]; 32],
    groups: Vec<Vec<usize>>,
    active: Vec<usize>,
    jobs: AtomicUsize,
    weights: *const crate::loader::ColdExpertPtrs,
    out: *mut f32,
    fwht64_lm: bool,
}

#[target_feature(enable = "avx512f,avx512bw,avx512vnni,f16c")]
unsafe fn grouped_cold(work: &ColdChunk) {
    let shifts = _mm512_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2, 4, 4, 4, 4, 6, 6, 6, 6);
    let shift2 = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    let fwht64_lm = work.fwht64_lm;
    let lm_u8_lut = _mm512_setr_epi32(
        0x140D_0700u32 as i32,
        0,
        0,
        0,
        0x140D_0700u32 as i32,
        0,
        0,
        0,
        0x140D_0700u32 as i32,
        0,
        0,
        0,
        0x140D_0700u32 as i32,
        0,
        0,
        0,
    );
    let scale_unit = if fwht64_lm { LM_VNNI_UNIT } else { 1.0 };
    let bias_mul = if fwht64_lm { 10.0 } else { 1.0 };
    let lut = if fwht64_lm {
        _mm512_setr_ps(
            LM_LEVELS[0],
            LM_LEVELS[1],
            LM_LEVELS[2],
            LM_LEVELS[3],
            LM_LEVELS[0],
            LM_LEVELS[1],
            LM_LEVELS[2],
            LM_LEVELS[3],
            LM_LEVELS[0],
            LM_LEVELS[1],
            LM_LEVELS[2],
            LM_LEVELS[3],
            LM_LEVELS[0],
            LM_LEVELS[1],
            LM_LEVELS[2],
            LM_LEVELS[3],
        )
    } else {
        _mm512_setr_ps(
            -1., 0., 1., 0., -1., 0., 1., 0., -1., 0., 1., 0., -1., 0., 1., 0.,
        )
    };
    let mut nz = Vec::new();
    let mut h = [0f32; INTER_DIM];
    while let Some(&expert) = work.active.get(work.jobs.fetch_add(1, Ordering::Relaxed)) {
        let w = *work.weights.add(expert);
        let routes = &work.groups[expert];
        if routes.len() == 1 {
            let id = routes[0];
            let t = id / 10;
            avx512_vnni_q2_gemv_rows(
                std::slice::from_raw_parts(w.w1p, COLD_W1_P_BYTES),
                std::slice::from_raw_parts(w.w1s, COLD_W1_S_BYTES),
                &work.q[t],
                &work.scale[t],
                &work.bias[t],
                &mut h,
                0,
                4096,
                768,
                true,
                fwht64_lm,
            );
            nz.clear();
            nz.reserve(INTER_DIM);
            compact_nonzero_avx512(&h, &mut nz);
            for start in (0..768).step_by(192) {
                avx512_col_tiled_w2_zeroskip_tile(
                    std::slice::from_raw_parts(w.w2p, COLD_W2_P_BYTES),
                    std::slice::from_raw_parts(w.w2s, COLD_W2_S_BYTES),
                    &h,
                    &nz,
                    std::slice::from_raw_parts_mut(work.out.add(id * 768 + start), 192),
                    start,
                    start + 192,
                    1.,
                    fwht64_lm,
                );
            }
            continue;
        }
        // Stream a W1 row once, then its W2 column only if any route is active.
        for r in 0..4096 {
            let mut code = [_mm512_setzero_si512(); 12];
            let mut sw = [0f32; 12];
            for g in 0..12 {
                let v =
                    _mm512_broadcast_i32x4(_mm_loadu_si128(w.w1p.add((r * 12 + g) * 16).cast()));
                let raw_c =
                    _mm512_and_si512(_mm512_srlv_epi32(v, shifts), _mm512_set1_epi32(0x03030303));
                code[g] = if fwht64_lm {
                    _mm512_shuffle_epi8(lm_u8_lut, raw_c)
                } else {
                    raw_c
                };
                sw[g] = f16_to_f32_f16c(*w.w1s.cast::<u16>().add(r * 12 + g)) * scale_unit;
            }
            let mut live = 0u32;
            for (i, &id) in routes.iter().enumerate() {
                let t = id / 10;
                let mut sum = [_mm512_setzero_ps(); 4];
                let mut bias = 0f32;
                for g in 0..12 {
                    let a = sw[g] * work.scale[t][2 * g];
                    let b = sw[g] * work.scale[t][2 * g + 1];
                    let q = _mm512_loadu_si512(work.q[t].as_ptr().add(g * 64).cast());
                    let dot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), code[g], q);
                    let s = _mm512_mask_blend_ps(0xff00, _mm512_set1_ps(a), _mm512_set1_ps(b));
                    sum[g % 4] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot), s, sum[g % 4]);
                    bias += a * work.bias[t][2 * g] + b * work.bias[t][2 * g + 1];
                }
                let v = _mm512_add_ps(_mm512_add_ps(sum[0], sum[1]), _mm512_add_ps(sum[2], sum[3]));
                h[i] = sqrelu_tanh_clamp(_mm512_reduce_add_ps(v) - bias * bias_mul);
                if h[i] != 0. {
                    live |= 1 << i;
                }
            }
            if live == 0 {
                continue;
            }
            for g in 0..12 {
                let scale = f16_to_f32_f16c(*w.w2s.cast::<u16>().add(r * 12 + g));
                let mut codes = [_mm512_setzero_si512(); 4];
                for j in 0..4 {
                    let v = w
                        .w2p
                        .cast::<i32>()
                        .add((r * 12 + g) * 4 + j)
                        .read_unaligned();
                    codes[j] = _mm512_and_si512(
                        _mm512_srlv_epi32(_mm512_set1_epi32(v), shift2),
                        _mm512_set1_epi32(3),
                    );
                }
                let mut mask = live;
                while mask != 0 {
                    let i = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let table = _mm512_mul_ps(lut, _mm512_set1_ps(h[i] * scale));
                    let dst = work.out.add(routes[i] * 768 + g * 64);
                    for j in 0..4 {
                        let p = dst.add(j * 16);
                        _mm512_storeu_ps(
                            p,
                            _mm512_add_ps(
                                _mm512_loadu_ps(p),
                                _mm512_permutexvar_ps(codes[j], table),
                            ),
                        );
                    }
                }
            }
        }
    }
}

impl EngineCpuPool {
    pub(crate) fn serve_chunk(
        &mut self,
        mb: &crate::ffi::MappedMailbox,
        first: u32,
        last: u32,
        ptrs: &[Vec<crate::loader::ColdExpertPtrs>],
    ) {
        // Retain every expert's route capacity across segments and requests.
        // No weight pointer or mailbox reference survives a dispatch.
        let mut scratch = self.chunk_scratch.take().unwrap_or_else(|| ChunkScratch {
            groups: vec![Vec::new(); crate::ffi::NUM_EXPERTS],
            active: Vec::with_capacity(32 * TOPK_EXPERTS),
            output: vec![0.; 32 * TOPK_EXPERTS * LATENT_DIM],
        });
        let output = &mut scratch.output;
        let mut work = ColdChunk {
            q: [[0; 768]; 32],
            scale: [[0.; 24]; 32],
            bias: [[0.; 24]; 32],
            groups: scratch.groups,
            active: scratch.active,
            jobs: AtomicUsize::new(0),
            weights: std::ptr::null(),
            out: output.as_mut_ptr(),
            fwht64_lm: self.shared.fwht64_lm,
        };
        for seq in first..=last {
            for &id in &work.active {
                work.groups[id].clear();
            }
            work.active.clear();
            for t in 0..32 {
                let m = mb.row(t);
                while m.req_seq.load(Ordering::Acquire) < seq {
                    std::hint::spin_loop();
                }
                work.weights = ptrs[m.layer_id as usize].as_ptr();
                let mut x = m.x_latent.map(f16_bits_to_f32);
                if work.fwht64_lm {
                    for chunk in x.chunks_exact_mut(64) {
                        fwht64_inplace(chunk);
                    }
                }
                quantize_act_i8_block32(&x, &mut work.q[t], &mut work.scale[t], &mut work.bias[t]);
                let start = t * TOPK_EXPERTS * LATENT_DIM;
                output[start..start + m.cold_count as usize * LATENT_DIM].fill(0.);
                for j in 0..m.cold_count as usize {
                    let id = m.cold_ids[j] as usize;
                    if work.groups[id].is_empty() {
                        work.active.push(id);
                    }
                    work.groups[id].push(t * 10 + j);
                }
            }
            work.active
                .sort_unstable_by_key(|&id| std::cmp::Reverse(work.groups[id].len()));
            work.jobs.store(0, Ordering::Relaxed);
            work.out = output.as_mut_ptr();
            self.shared
                .w1p_ptr
                .store(&work as *const _ as usize, Ordering::Relaxed);
            let started = std::time::Instant::now();
            self.sync_epoch(4);
            self.prefill_workers += started.elapsed();
            for t in 0..32 {
                let m = mb.row(t);
                let mut y = [0f32; 768];
                for j in 0..m.cold_count as usize {
                    for (dst, &v) in y.iter_mut().zip(&output[(t * 10 + j) * 768..]) {
                        *dst = m.cold_weights[j].mul_add(v, *dst);
                    }
                }
                if work.fwht64_lm && m.cold_count > 0 {
                    for chunk in y.chunks_exact_mut(64) {
                        fwht64_inplace(chunk);
                    }
                }
                m.y_cold = y.map(f32_to_f16_bits);
                m.ack_seq.store(seq, Ordering::Release);
            }
        }
        scratch.groups = work.groups;
        scratch.active = work.active;
        self.chunk_scratch = Some(scratch);
    }

    /// Diagnostic replay of exact per-route raw FWHT64-LM cold outputs (before weighting/inverse FWHT).
    /// Each `(expert_id, count)` group runs on the existing pinned 5-core `grouped_cold` kernel.
    pub(crate) fn bench_raw_cold_groups(
        &mut self,
        groups: &[(usize, usize)],
        layer_ptrs: &[crate::loader::ColdExpertPtrs],
        q: &[[i8; 768]; 32],
        scale: &[[f32; 24]; 32],
        bias: &[[f32; 24]; 32],
        out_sink: &mut [f32],
    ) {
        if groups.is_empty() {
            return;
        }
        let mut scratch = self.chunk_scratch.take().unwrap_or_else(|| ChunkScratch {
            groups: vec![Vec::new(); crate::ffi::NUM_EXPERTS],
            active: Vec::with_capacity(32 * TOPK_EXPERTS),
            output: vec![0.; 32 * TOPK_EXPERTS * LATENT_DIM],
        });
        let mut work = ColdChunk {
            q: *q,
            scale: *scale,
            bias: *bias,
            groups: scratch.groups,
            active: scratch.active,
            jobs: AtomicUsize::new(0),
            weights: layer_ptrs.as_ptr(),
            out: scratch.output.as_mut_ptr(),
            fwht64_lm: self.shared.fwht64_lm,
        };
        let mut idx = 0usize;
        while idx < groups.len() {
            for &id in &work.active {
                work.groups[id].clear();
            }
            work.active.clear();
            let mut next_slot = 0usize;
            while idx < groups.len() {
                let (eid, cnt) = groups[idx];
                if cnt == 0 || cnt > 32 {
                    idx += 1;
                    continue;
                }
                if next_slot + cnt > 32 * TOPK_EXPERTS {
                    break;
                }
                work.active.push(eid);
                for j in 0..cnt {
                    work.groups[eid].push(next_slot + j);
                }
                next_slot += cnt;
                idx += 1;
            }
            if work.active.is_empty() {
                break;
            }
            scratch.output[..next_slot * LATENT_DIM].fill(0.0);
            work.out = scratch.output.as_mut_ptr();
            work.active
                .sort_unstable_by_key(|&id| std::cmp::Reverse(work.groups[id].len()));
            work.jobs.store(0, Ordering::Relaxed);
            self.shared
                .w1p_ptr
                .store(&work as *const _ as usize, Ordering::Relaxed);
            self.sync_epoch(4);
            let copy_n = (next_slot * LATENT_DIM).min(out_sink.len());
            out_sink[..copy_n].copy_from_slice(&scratch.output[..copy_n]);
        }
        scratch.groups = work.groups;
        scratch.active = work.active;
        self.chunk_scratch = Some(scratch);
    }

    /// Computes exact per-route raw FWHT64-LM cold outputs for rare routes (0 < count <= cutoff).
    /// `inputs_f16` MUST already be FWHT64-rotated (as written by `router_topk10_win_kernel`).
    /// Output order matches `route_eids` 1:1, before weighting and inverse FWHT64.
    pub(crate) fn run_rare_routes_exact(
        &mut self,
        route_eids: &[usize],
        inputs_f16: &[u16],
        layer_ptrs: &[crate::loader::ColdExpertPtrs],
        out_f32: &mut [f32],
    ) {
        let n_routes = route_eids.len();
        if n_routes == 0 {
            return;
        }
        debug_assert_eq!(inputs_f16.len(), n_routes * LATENT_DIM);
        debug_assert_eq!(out_f32.len(), n_routes * LATENT_DIM);
        // Group indices by expert id so each expert's weights are read once per batch.
        let mut by_eid: Vec<(usize, Vec<usize>)> = Vec::new();
        let mut idx_map = vec![usize::MAX; crate::ffi::NUM_EXPERTS];
        for (ri, &eid) in route_eids.iter().enumerate() {
            let slot = idx_map[eid];
            if slot == usize::MAX {
                idx_map[eid] = by_eid.len();
                by_eid.push((eid, vec![ri]));
            } else {
                by_eid[slot].1.push(ri);
            }
        }
        let mut scratch = self.chunk_scratch.take().unwrap_or_else(|| ChunkScratch {
            groups: vec![Vec::new(); crate::ffi::NUM_EXPERTS],
            active: Vec::with_capacity(32 * TOPK_EXPERTS),
            output: vec![0.; 32 * TOPK_EXPERTS * LATENT_DIM],
        });
        let mut work = ColdChunk {
            q: [[0; 768]; 32],
            scale: [[0.; 24]; 32],
            bias: [[0.; 24]; 32],
            groups: scratch.groups,
            active: scratch.active,
            jobs: AtomicUsize::new(0),
            weights: layer_ptrs.as_ptr(),
            out: scratch.output.as_mut_ptr(),
            fwht64_lm: self.shared.fwht64_lm,
        };
        let mut x_rot = [0f32; LATENT_DIM];
        let mut g_idx = 0usize;
        let mut g_off = 0usize;
        let mut map_back = [(0usize, 0usize); 32]; // (t, original_route_index)
        while g_idx < by_eid.len() {
            for &id in &work.active {
                work.groups[id].clear();
            }
            work.active.clear();
            let mut next_t = 0usize;
            while g_idx < by_eid.len() && next_t < 32 {
                let (eid, ref members) = by_eid[g_idx];
                let avail = 32 - next_t;
                let take = (members.len() - g_off).min(avail);
                work.active.push(eid);
                for j in 0..take {
                    let ri = members[g_off + j];
                    let t = next_t + j;
                    let src = &inputs_f16[ri * LATENT_DIM..(ri + 1) * LATENT_DIM];
                    for k in 0..LATENT_DIM {
                        x_rot[k] = f16_bits_to_f32(src[k]);
                    }
                    quantize_act_i8_block32(
                        &x_rot,
                        &mut work.q[t],
                        &mut work.scale[t],
                        &mut work.bias[t],
                    );
                    work.groups[eid].push(t * 10);
                    scratch.output[t * 10 * LATENT_DIM..(t * 10 + 1) * LATENT_DIM].fill(0.0);
                    map_back[t] = (t, ri);
                }
                next_t += take;
                g_off += take;
                if g_off >= members.len() {
                    g_idx += 1;
                    g_off = 0;
                }
            }
            work.out = scratch.output.as_mut_ptr();
            work.active
                .sort_unstable_by_key(|&id| std::cmp::Reverse(work.groups[id].len()));
            work.jobs.store(0, Ordering::Relaxed);
            self.shared
                .w1p_ptr
                .store(&work as *const _ as usize, Ordering::Relaxed);
            self.sync_epoch(4);
            for &(t, ri) in &map_back[..next_t] {
                let src = &scratch.output[t * 10 * LATENT_DIM..(t * 10 + 1) * LATENT_DIM];
                out_f32[ri * LATENT_DIM..(ri + 1) * LATENT_DIM].copy_from_slice(src);
            }
        }
        scratch.groups = work.groups;
        scratch.active = work.active;
        self.chunk_scratch = Some(scratch);
    }
}

unsafe fn run_worker(s: &SharedColdWork, tid: usize) {
    let phase = s.phase.load(Ordering::Relaxed);
    let n_threads = s.n_threads;
    if phase == 4 {
        grouped_cold(&*(s.w1p_ptr.load(Ordering::Relaxed) as *const ColdChunk));
    } else if phase == 1 {
        let chunk = (INTER_DIM + n_threads - 1) / n_threads;
        let rs = (tid * chunk).min(INTER_DIM);
        let re = (rs + chunk).min(INTER_DIM);
        if rs >= re {
            return;
        }
        let w1p = std::slice::from_raw_parts(
            s.w1p_ptr.load(Ordering::Relaxed) as *const u8,
            COLD_W1_P_BYTES,
        );
        let w1s = std::slice::from_raw_parts(
            s.w1s_ptr.load(Ordering::Relaxed) as *const u8,
            COLD_W1_S_BYTES * if s.group64 { 1 } else { 2 },
        );
        let qx =
            std::slice::from_raw_parts(s.qx_ptr.load(Ordering::Relaxed) as *const i8, LATENT_DIM);
        let sx = std::slice::from_raw_parts(
            s.sx_ptr.load(Ordering::Relaxed) as *const f32,
            LATENT_DIM / 32,
        );
        let bx = std::slice::from_raw_parts(
            s.bx_ptr.load(Ordering::Relaxed) as *const f32,
            LATENT_DIM / 32,
        );
        let h = std::slice::from_raw_parts_mut(
            (s.h_ptr.load(Ordering::Relaxed) as *mut f32).add(rs),
            re - rs,
        );
        avx512_vnni_q2_gemv_rows(
            w1p,
            w1s,
            qx,
            sx,
            bx,
            h,
            rs,
            re,
            LATENT_DIM,
            true,
            s.fwht64_lm,
        );
    } else if phase == 2 {
        let chunk = (LATENT_DIM + n_threads - 1) / n_threads;
        let rs = (tid * chunk).min(LATENT_DIM);
        let re = (rs + chunk).min(LATENT_DIM);
        if rs >= re {
            return;
        }
        let w2p = std::slice::from_raw_parts(
            s.w2p_ptr.load(Ordering::Relaxed) as *const u8,
            COLD_W2_P_BYTES,
        );
        let w2s = std::slice::from_raw_parts(
            s.w2s_ptr.load(Ordering::Relaxed) as *const u8,
            COLD_W2_S_BYTES * if s.group64 { 1 } else { 2 },
        );
        let qh =
            std::slice::from_raw_parts(s.qx_ptr.load(Ordering::Relaxed) as *const i8, INTER_DIM);
        let sh = std::slice::from_raw_parts(
            s.sx_ptr.load(Ordering::Relaxed) as *const f32,
            INTER_DIM / 32,
        );
        let bh = std::slice::from_raw_parts(
            s.bx_ptr.load(Ordering::Relaxed) as *const f32,
            INTER_DIM / 32,
        );
        let y = std::slice::from_raw_parts_mut(
            (s.y_ptr.load(Ordering::Relaxed) as *mut f32).add(rs),
            re - rs,
        );
        avx512_vnni_q2_gemv_rows(
            w2p,
            w2s,
            qh,
            sh,
            bh,
            y,
            rs,
            re,
            INTER_DIM,
            false,
            s.fwht64_lm,
        );
    } else if phase == 3 {
        let tile = if s.group64 { 64 } else { 32 };
        let tiles = LATENT_DIM / tile;
        let os = tid * tiles / n_threads * tile;
        let oe = (tid + 1) * tiles / n_threads * tile;
        if os >= oe {
            return;
        }
        let w2p = std::slice::from_raw_parts(
            s.w2p_ptr.load(Ordering::Relaxed) as *const u8,
            COLD_W2_P_BYTES,
        );
        let w2s = std::slice::from_raw_parts(
            s.w2s_ptr.load(Ordering::Relaxed) as *const u8,
            COLD_W2_S_BYTES * if s.group64 { 1 } else { 2 },
        );
        let h =
            std::slice::from_raw_parts(s.h_ptr.load(Ordering::Relaxed) as *const f32, INTER_DIM);
        let nz = std::slice::from_raw_parts(
            s.nz_ptr.load(Ordering::Relaxed) as *const u16,
            s.nz_len.load(Ordering::Relaxed),
        );
        let y = std::slice::from_raw_parts_mut(
            (s.y_ptr.load(Ordering::Relaxed) as *mut f32).add(os),
            oe - os,
        );
        let rw = f32::from_bits(s.rw_bits.load(Ordering::Relaxed) as u32);
        avx512_col_tiled_w2_zeroskip_tile(w2p, w2s, h, nz, y, os, oe, rw, s.fwht64_lm);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vnni_q2_matches_scalar_ref() {
        check_vnni(32);
    }

    #[test]
    fn vnni_group64_matches_scalar_ref() {
        check_vnni(64);
    }

    fn check_vnni(group: usize) {
        let rows = 16;
        let cols = 128;
        let n_blocks = cols / 32;
        let n_groups = cols / 64;
        let p_row = cols / 4;
        let mut codes = vec![0u8; rows * cols];
        let mut scales_f16 = vec![0u16; rows * cols / group];
        let mut scales = vec![0u8; rows * cols / group * 2];
        for i in 0..codes.len() {
            codes[i] = ((i * 7 + 3) % 3) as u8; // ternary {0,1,2} -> {-1,0,+1}
        }
        for i in 0..scales_f16.len() {
            scales_f16[i] = 0x3C00u16 - ((i % 4) as u16 * 0x0400); // f16 scales near 1.0
            scales[i * 2..i * 2 + 2].copy_from_slice(&scales_f16[i].to_le_bytes());
        }
        let mut packed = vec![0u8; rows * p_row];
        for r in 0..rows {
            for g in 0..n_groups {
                for i in 0..16 {
                    let c = &codes[r * cols + g * 64..r * cols + (g + 1) * 64];
                    packed[r * p_row + g * 16 + i] = (c[i] & 3)
                        | ((c[i + 16] & 3) << 2)
                        | ((c[i + 32] & 3) << 4)
                        | ((c[i + 48] & 3) << 6);
                }
            }
        }
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32 * 0.37).sin()) * 2.5).collect();
        let mut qx = vec![0i8; cols];
        let mut sx = vec![0.0f32; n_blocks];
        let mut bx = vec![0.0f32; n_blocks];
        quantize_act_i8_block32(&x, &mut qx, &mut sx, &mut bx);
        let mut y_simd = vec![0.0f32; rows];
        unsafe {
            avx512_vnni_q2_gemv_rows(
                &packed,
                &scales,
                &qx,
                &sx,
                &bx,
                &mut y_simd,
                0,
                rows,
                cols,
                false,
                false,
            );
        }
        let mut max_err = 0.0f32;
        for r in 0..rows {
            let mut y_ref = 0.0f32;
            for b in 0..n_blocks {
                let sw = f16_bits_to_f32(scales_f16[(r * n_blocks + b) * 32 / group]);
                for i in 0..32 {
                    let w = (codes[r * cols + b * 32 + i] as f32 - 1.0) * sw;
                    y_ref += w * (qx[b * 32 + i] as f32 * sx[b]);
                }
            }
            max_err = max_err.max((y_simd[r] - y_ref).abs());
        }
        assert!(max_err < 1e-3, "vnni max_err={max_err}");
    }

    #[test]
    fn vnni_fwht64_lm_matches_scalar_ref() {
        let rows = 16;
        let cols = 128;
        let n_blocks = cols / 32;
        let n_groups = cols / 64;
        let p_row = cols / 4;
        let mut codes = vec![0u8; rows * cols];
        let mut scales_f16 = vec![0u16; rows * n_groups];
        let mut scales = vec![0u8; rows * n_groups * 2];
        for i in 0..codes.len() {
            codes[i] = ((i * 7 + 3) % 4) as u8;
        }
        for i in 0..scales_f16.len() {
            scales_f16[i] = 0x3C00u16 - ((i % 4) as u16 * 0x0400);
            scales[i * 2..i * 2 + 2].copy_from_slice(&scales_f16[i].to_le_bytes());
        }
        let mut packed = vec![0u8; rows * p_row];
        for r in 0..rows {
            for g in 0..n_groups {
                for i in 0..16 {
                    let c = &codes[r * cols + g * 64..r * cols + (g + 1) * 64];
                    packed[r * p_row + g * 16 + i] = (c[i] & 3)
                        | ((c[i + 16] & 3) << 2)
                        | ((c[i + 32] & 3) << 4)
                        | ((c[i + 48] & 3) << 6);
                }
            }
        }
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32 * 0.37).sin()) * 2.5).collect();
        let mut qx = vec![0i8; cols];
        let mut sx = vec![0.0f32; n_blocks];
        let mut bx = vec![0.0f32; n_blocks];
        quantize_act_i8_block32(&x, &mut qx, &mut sx, &mut bx);
        let mut y_simd = vec![0.0f32; rows];
        unsafe {
            avx512_vnni_q2_gemv_rows(
                &packed,
                &scales,
                &qx,
                &sx,
                &bx,
                &mut y_simd,
                0,
                rows,
                cols,
                false,
                true,
            );
        }
        let mut max_err = 0.0f32;
        for r in 0..rows {
            let mut y_ref = 0.0f32;
            for b in 0..n_blocks {
                let sw = f16_bits_to_f32(scales_f16[r * n_groups + b / 2]);
                for i in 0..32 {
                    let w = LM_LEVELS[codes[r * cols + b * 32 + i] as usize] * sw;
                    y_ref += w * (qx[b * 32 + i] as f32 * sx[b]);
                }
            }
            max_err = max_err.max((y_simd[r] - y_ref).abs());
        }
        assert!(max_err < 2e-2, "vnni fwht64_lm max_err={max_err}");
    }
}
