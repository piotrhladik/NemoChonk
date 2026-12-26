pub const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

pub const Q2_LUT: [f32; 4] = [-1.0, 0.0, 1.0, 0.0];
pub const LM_LEVELS: [f32; 4] = [-1.5104176, -0.45278004, 0.45278004, 1.5104176];
const LM_TH0: f32 = (-1.5104176 - 0.45278004) * 0.5;
const LM_TH2: f32 = (0.45278004 + 1.5104176) * 0.5;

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
fn quant_group64_lloyd_max_codes(blk: &[f32; 64], codes: &mut [u8; 64]) -> u16 {
    let mut ss = 0.0f32;
    for &v in blk {
        ss += v * v;
    }
    let rms = (ss * (1.0 / 64.0)).sqrt();
    if rms < 1e-12 || !rms.is_finite() {
        codes.fill(1);
        return 0;
    }
    let inv = 1.0 / rms;
    let mut num = 0.0f32;
    let mut den = 0.0f32;
    for i in 0..64 {
        let v = blk[i];
        let z = v * inv;
        let c = if z < LM_TH0 {
            0u8
        } else if z < 0.0 {
            1
        } else if z < LM_TH2 {
            2
        } else {
            3
        };
        codes[i] = c;
        let lv = LM_LEVELS[c as usize];
        num += v * lv;
        den += lv * lv;
    }
    let scale = if den > 1e-12 { num / den } else { rms };
    f32_to_f16_bits(scale)
}

pub fn quant_f32_to_fwht64_lm_vnni_rowmajor(
    src: &[f32],
    rows: usize,
    cols: usize,
    out_packed: &mut [u8],
    out_scales: &mut [u8],
) {
    debug_assert_eq!(cols % 64, 0);
    let n_groups = cols / 64;
    let p_row = cols / 4;
    debug_assert_eq!(out_scales.len(), rows * n_groups * 2);
    let mut blk = [0.0f32; 64];
    let mut codes = [0u8; 64];
    for r in 0..rows {
        let sr = &src[r * cols..(r + 1) * cols];
        let wp = &mut out_packed[r * p_row..(r + 1) * p_row];
        let ws = &mut out_scales[r * n_groups * 2..(r + 1) * n_groups * 2];
        for g in 0..n_groups {
            blk.copy_from_slice(&sr[g * 64..(g + 1) * 64]);
            fwht64_inplace(&mut blk);
            let sb = quant_group64_lloyd_max_codes(&blk, &mut codes);
            ws[g * 2..g * 2 + 2].copy_from_slice(&sb.to_le_bytes());
            let gp = &mut wp[g * 16..(g + 1) * 16];
            for i in 0..16 {
                gp[i] = (codes[i] & 3)
                    | ((codes[i + 16] & 3) << 2)
                    | ((codes[i + 32] & 3) << 4)
                    | ((codes[i + 48] & 3) << 6);
            }
        }
    }
}

pub fn dequant_fwht64_lm_vnni_to_f32(
    packed: &[u8],
    scales: &[u8],
    rows: usize,
    cols: usize,
    out: &mut [f32],
) {
    let n_groups = cols / 64;
    let p_row = cols / 4;
    for r in 0..rows {
        let wp = &packed[r * p_row..(r + 1) * p_row];
        let ws = &scales[r * n_groups * 2..(r + 1) * n_groups * 2];
        let dst = &mut out[r * cols..(r + 1) * cols];
        for g in 0..n_groups {
            let gp = &wp[g * 16..(g + 1) * 16];
            let s = f16_bits_to_f32(u16::from_le_bytes([ws[g * 2], ws[g * 2 + 1]]));
            let chunk = &mut dst[g * 64..(g + 1) * 64];
            for i in 0..16 {
                let b = gp[i];
                chunk[i] = LM_LEVELS[(b & 3) as usize] * s;
                chunk[i + 16] = LM_LEVELS[((b >> 2) & 3) as usize] * s;
                chunk[i + 32] = LM_LEVELS[((b >> 4) & 3) as usize] * s;
                chunk[i + 48] = LM_LEVELS[((b >> 6) & 3) as usize] * s;
            }
            fwht64_inplace(chunk);
        }
    }
}

pub fn quant_f32_to_fwht64_lm_coltiled_w2(
    src: &[f32],
    latent_dim: usize,
    inter_dim: usize,
    out_packed: &mut [u8],
    out_scales: &mut [u8],
) {
    debug_assert_eq!(latent_dim % 64, 0);
    let p_slice = latent_dim / 4;
    let s_slice = latent_dim / 64;
    debug_assert_eq!(out_scales.len(), inter_dim * s_slice * 2);
    let mut blk = [0.0f32; 64];
    let mut codes = [0u8; 64];
    for k in 0..inter_dim {
        let wp = &mut out_packed[k * p_slice..(k + 1) * p_slice];
        let ws = &mut out_scales[k * s_slice * 2..(k + 1) * s_slice * 2];
        for b in 0..s_slice {
            for i in 0..64 {
                blk[i] = src[(b * 64 + i) * inter_dim + k];
            }
            fwht64_inplace(&mut blk);
            let sb = quant_group64_lloyd_max_codes(&blk, &mut codes);
            ws[b * 2..b * 2 + 2].copy_from_slice(&sb.to_le_bytes());
            let bp = &mut wp[b * 16..(b + 1) * 16];
            for i in 0..16 {
                bp[i] = codes[i * 4]
                    | (codes[i * 4 + 1] << 2)
                    | (codes[i * 4 + 2] << 4)
                    | (codes[i * 4 + 3] << 6);
            }
        }
    }
}

pub fn dequant_fwht64_lm_coltiled_w2_to_f32(
    packed: &[u8],
    scales: &[u8],
    latent_dim: usize,
    inter_dim: usize,
    out: &mut [f32],
) {
    let p_slice = latent_dim / 4;
    let s_slice = latent_dim / 64;
    let mut blk = [0.0f32; 64];
    for k in 0..inter_dim {
        let wp = &packed[k * p_slice..(k + 1) * p_slice];
        let ws = &scales[k * s_slice * 2..(k + 1) * s_slice * 2];
        for b in 0..s_slice {
            let s = f16_bits_to_f32(u16::from_le_bytes([ws[b * 2], ws[b * 2 + 1]]));
            let bp = &wp[b * 16..(b + 1) * 16];
            for i in 0..16 {
                let byte = bp[i];
                for j in 0..4 {
                    blk[i * 4 + j] = LM_LEVELS[((byte >> (j * 2)) & 3) as usize] * s;
                }
            }
            fwht64_inplace(&mut blk);
            for i in 0..64 {
                out[(b * 64 + i) * inter_dim + k] = blk[i];
            }
        }
    }
}

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
pub fn e8m0_to_f32(s: u8) -> f32 {
    if s == 255 {
        // Engine guard: map OCP NaN sentinel to 0.0.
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
fn quant_e2m1_mag(v: f32) -> u8 {
    // Thresholds are midpoints of [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    if v < 0.25 {
        0
    } else if v < 0.75 {
        1
    } else if v < 1.25 {
        2
    } else if v < 1.75 {
        3
    } else if v < 2.5 {
        4
    } else if v < 3.5 {
        5
    } else if v < 5.0 {
        6
    } else {
        7
    }
}

#[inline]
fn quant_e2m1_signed(v: f32) -> u8 {
    let mag = quant_e2m1_mag(v.abs());
    if v < 0.0 {
        mag | 8
    } else {
        mag
    }
}

#[inline]
fn pick_e8m0_for_mxfp4(block: &[f32; 32]) -> (u8, f32) {
    let mut amax = 0.0f32;
    for &v in block {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    if amax == 0.0 || !amax.is_finite() {
        return (255, 0.0);
    }
    let raw_exp = (amax / 6.0).log2().ceil() as i32 + 127;
    let e0 = raw_exp.clamp(1, 254) as u8;
    let e1 = (raw_exp - 1).clamp(1, 254) as u8;

    let mut best_e = e0;
    let mut best_err = f32::INFINITY;
    for &cand in &[e0, e1] {
        let s = e8m0_to_f32(cand);
        let inv = 1.0 / s;
        let mut err = 0.0f32;
        for &v in block {
            let q = E2M1_LUT[quant_e2m1_signed(v * inv) as usize] * s;
            let d = v - q;
            err += d * d;
        }
        if err < best_err {
            best_err = err;
            best_e = cand;
        }
    }
    (best_e, e8m0_to_f32(best_e))
}

#[inline]
fn pick_f16_for_ternary(block: &[f32]) -> (u16, f32) {
    let mut amax = 0.0f32;
    for &v in block {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    if amax == 0.0 || !amax.is_finite() {
        return (0, 0.0);
    }
    let mut best_bits = 0u16;
    let mut best_s = 0.0f32;
    let mut best_err = f32::INFINITY;
    for &f_s in &[0.5f32, 0.65, 0.8, 1.0] {
        let s_bits = f32_to_f16_bits(amax * f_s);
        let s = f16_bits_to_f32(s_bits);
        if s <= 0.0 {
            continue;
        }
        let inv = 1.0 / s;
        let mut err = 0.0f32;
        for &v in block {
            let x = v * inv;
            let q = if x < -0.5 {
                -1.0
            } else if x > 0.5 {
                1.0
            } else {
                0.0
            };
            let d = v - q * s;
            err += d * d;
        }
        if err < best_err {
            best_err = err;
            best_bits = s_bits;
            best_s = s;
        }
    }
    (best_bits, best_s)
}

pub fn dequant_mxfp4_to_f32(packed: &[u8], scales: &[u8], out: &mut [f32]) {
    let n_blocks = scales.len();
    debug_assert_eq!(packed.len(), n_blocks * 16);
    debug_assert_eq!(out.len(), n_blocks * 32);
    for b in 0..n_blocks {
        let s = e8m0_to_f32(scales[b]);
        let bp = &packed[b * 16..(b + 1) * 16];
        let bo = &mut out[b * 32..(b + 1) * 32];
        for i in 0..16 {
            let byte = bp[i];
            bo[i * 2] = E2M1_LUT[(byte & 0x0F) as usize] * s;
            bo[i * 2 + 1] = E2M1_LUT[(byte >> 4) as usize] * s;
        }
    }
}

pub fn quant_f32_to_mxfp4(src: &[f32], out_packed: &mut [u8], out_scales: &mut [u8]) {
    let n_blocks = src.len() / 32;
    debug_assert_eq!(src.len() % 32, 0);
    debug_assert_eq!(out_packed.len(), n_blocks * 16);
    debug_assert_eq!(out_scales.len(), n_blocks);
    let mut blk = [0.0f32; 32];
    for b in 0..n_blocks {
        blk.copy_from_slice(&src[b * 32..(b + 1) * 32]);
        let (e, s) = pick_e8m0_for_mxfp4(&blk);
        out_scales[b] = e;
        let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
        let bp = &mut out_packed[b * 16..(b + 1) * 16];
        for i in 0..16 {
            let lo = quant_e2m1_signed(blk[i * 2] * inv);
            let hi = quant_e2m1_signed(blk[i * 2 + 1] * inv);
            bp[i] = lo | (hi << 4);
        }
    }
}

/// Q8_0: 34 bytes per 32 elements (2-byte f16 scale + 32 i8 values).
pub fn quant_f32_to_q8_0(src: &[f32], out: &mut [u8]) {
    let n_blocks = src.len() / 32;
    debug_assert_eq!(src.len() % 32, 0);
    debug_assert_eq!(out.len(), n_blocks * 34);
    for b in 0..n_blocks {
        let blk = &src[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        for &v in blk {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let scale = if amax > 1e-12 { amax / 127.0 } else { 0.0 };
        let s_bits = f32_to_f16_bits(scale);
        let s_q = f16_bits_to_f32(s_bits);
        let inv = if s_q > 0.0 { 1.0 / s_q } else { 0.0 };
        let dst = &mut out[b * 34..(b + 1) * 34];
        dst[0..2].copy_from_slice(&s_bits.to_le_bytes());
        for i in 0..32 {
            let q = (blk[i] * inv).round().clamp(-127.0, 127.0) as i8;
            dst[2 + i] = q as u8;
        }
    }
}

pub fn dequant_q8_0_to_f32(src: &[u8], out: &mut [f32]) {
    let n_blocks = src.len() / 34;
    debug_assert_eq!(out.len(), n_blocks * 32);
    for b in 0..n_blocks {
        let blk = &src[b * 34..(b + 1) * 34];
        let s = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dst = &mut out[b * 32..(b + 1) * 32];
        for i in 0..32 {
            dst[i] = (blk[2 + i] as i8) as f32 * s;
        }
    }
}

/// Converts FP32 matrix `[rows, cols]` (`cols % 64 == 0`) directly into VNNI planar 64-weight
/// 16-byte groups + FP16 block-32 or block-64 scales (2.5 or 2.25 bpw ternary `{-1, 0, +1}`) matching
/// `avx512_vnni_q2_gemv_rows`.
pub fn quant_f32_to_q2_vnni_rowmajor(
    src: &[f32],
    rows: usize,
    cols: usize,
    out_packed: &mut [u8],
    out_scales: &mut [u8],
) {
    debug_assert_eq!(cols % 64, 0);
    let group = rows * cols * 2 / out_scales.len();
    assert!(matches!(group, 32 | 64));
    let n_blocks = cols / group;
    let n_groups = cols / 64;
    let p_row = cols / 4;
    let mut codes = [0u8; 64];

    for r in 0..rows {
        let sr = &src[r * cols..(r + 1) * cols];
        let wp = &mut out_packed[r * p_row..(r + 1) * p_row];
        let ws = &mut out_scales[r * n_blocks * 2..(r + 1) * n_blocks * 2];
        for g in 0..n_groups {
            for half in 0..64 / group {
                let b = g * (64 / group) + half;
                let blk = &sr[b * group..(b + 1) * group];
                let (sb, s) = pick_f16_for_ternary(blk);
                ws[b * 2..b * 2 + 2].copy_from_slice(&sb.to_le_bytes());
                let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
                for i in 0..group {
                    let x = blk[i] * inv;
                    codes[half * group + i] = if x < -0.5 {
                        0
                    } else if x > 0.5 {
                        2
                    } else {
                        1
                    };
                }
            }
            let gp = &mut wp[g * 16..(g + 1) * 16];
            for i in 0..16 {
                gp[i] = (codes[i] & 3)
                    | ((codes[i + 16] & 3) << 2)
                    | ((codes[i + 32] & 3) << 4)
                    | ((codes[i + 48] & 3) << 6);
            }
        }
    }
}

pub fn dequant_q2_vnni_to_f32(
    packed: &[u8],
    scales: &[u8],
    rows: usize,
    cols: usize,
    out: &mut [f32],
) {
    let group = rows * cols * 2 / scales.len();
    assert!(matches!(group, 32 | 64));
    let n_blocks = cols / group;
    let n_groups = cols / 64;
    let p_row = cols / 4;
    for r in 0..rows {
        let wp = &packed[r * p_row..(r + 1) * p_row];
        let ws = &scales[r * n_blocks * 2..(r + 1) * n_blocks * 2];
        let dst = &mut out[r * cols..(r + 1) * cols];
        for g in 0..n_groups {
            let gp = &wp[g * 16..(g + 1) * 16];
            let a = g * (64 / group) * 2;
            let s0 = f16_bits_to_f32(u16::from_le_bytes([ws[a], ws[a + 1]]));
            let s1 = if group == 64 {
                s0
            } else {
                f16_bits_to_f32(u16::from_le_bytes([ws[a + 2], ws[a + 3]]))
            };
            let base = g * 64;
            for i in 0..16 {
                let b = gp[i];
                dst[base + i] = Q2_LUT[(b & 3) as usize] * s0;
                dst[base + i + 16] = Q2_LUT[((b >> 2) & 3) as usize] * s0;
                dst[base + i + 32] = Q2_LUT[((b >> 4) & 3) as usize] * s1;
                dst[base + i + 48] = Q2_LUT[((b >> 6) & 3) as usize] * s1;
            }
        }
    }
}

/// Converts `w2 [latent_dim=768, inter_dim=4096]` directly into transposed column-tiled
/// ternary layout matching `avx512_col_tiled_w2_zeroskip_tile` (`4096` slices of `768` outputs).
pub fn quant_f32_to_q2_coltiled_w2(
    src: &[f32],
    latent_dim: usize,
    inter_dim: usize,
    out_packed: &mut [u8],
    out_scales: &mut [u8],
) {
    let p_slice = latent_dim / 4;
    let group = latent_dim * inter_dim * 2 / out_scales.len();
    assert!(matches!(group, 32 | 64));
    let s_slice = latent_dim / group;
    let mut blk = [0.0f32; 64];
    for k in 0..inter_dim {
        let wp = &mut out_packed[k * p_slice..(k + 1) * p_slice];
        let ws = &mut out_scales[k * s_slice * 2..(k + 1) * s_slice * 2];
        for b in 0..s_slice {
            for i in 0..group {
                blk[i] = src[(b * group + i) * inter_dim + k];
            }
            let (sb, s) = pick_f16_for_ternary(&blk[..group]);
            ws[b * 2..b * 2 + 2].copy_from_slice(&sb.to_le_bytes());
            let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
            let bp = &mut wp[b * (group / 4)..(b + 1) * (group / 4)];
            for i in 0..group / 4 {
                let mut byte = 0u8;
                for j in 0..4 {
                    let x = blk[i * 4 + j] * inv;
                    let code = if x < -0.5 {
                        0u8
                    } else if x > 0.5 {
                        2
                    } else {
                        1
                    };
                    byte |= code << (j * 2);
                }
                bp[i] = byte;
            }
        }
    }
}

pub fn dequant_q2_coltiled_w2_to_f32(
    packed: &[u8],
    scales: &[u8],
    latent_dim: usize,
    inter_dim: usize,
    out: &mut [f32],
) {
    let p_slice = latent_dim / 4;
    let group = latent_dim * inter_dim * 2 / scales.len();
    assert!(matches!(group, 32 | 64));
    let s_slice = latent_dim / group;
    for k in 0..inter_dim {
        let wp = &packed[k * p_slice..(k + 1) * p_slice];
        let ws = &scales[k * s_slice * 2..(k + 1) * s_slice * 2];
        for b in 0..s_slice {
            let s = f16_bits_to_f32(u16::from_le_bytes([ws[b * 2], ws[b * 2 + 1]]));
            let bp = &wp[b * (group / 4)..(b + 1) * (group / 4)];
            for i in 0..group / 4 {
                let byte = bp[i];
                for j in 0..4 {
                    let row = b * group + i * 4 + j;
                    out[row * inter_dim + k] = Q2_LUT[((byte >> (j * 2)) & 3) as usize] * s;
                }
            }
        }
    }
}

/// Returns `(cosine_similarity, relative_l2_error, has_nan_or_inf)`.
pub fn fidelity_metrics(orig: &[f32], quant: &[f32]) -> (f64, f64, bool) {
    let mut dot = 0.0f64;
    let mut norm_o = 0.0f64;
    let mut norm_q = 0.0f64;
    let mut err2 = 0.0f64;
    let mut bad = false;
    for (&o, &q) in orig.iter().zip(quant.iter()) {
        if !o.is_finite() || !q.is_finite() {
            bad = true;
            continue;
        }
        let od = o as f64;
        let qd = q as f64;
        dot += od * qd;
        norm_o += od * od;
        norm_q += qd * qd;
        let d = od - qd;
        err2 += d * d;
    }
    let no = norm_o.sqrt();
    let nq = norm_q.sqrt();
    let cos = if no > 0.0 && nq > 0.0 {
        dot / (no * nq)
    } else {
        0.0
    };
    let rel_l2 = if no > 0.0 { err2.sqrt() / no } else { 0.0 };
    (cos, rel_l2, bad)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ue8m0_matches_ocp_mx_v1() {
        assert_eq!(e8m0_to_f32(0), 2.0f32.powi(-127));
        assert_eq!(e8m0_to_f32(127), 1.0);
        assert_eq!(e8m0_to_f32(128), 2.0);
        assert_eq!(e8m0_to_f32(254), 2.0f32.powi(127));
        assert_eq!(e8m0_to_f32(255), 0.0); // engine guard
    }

    #[test]
    fn mxfp4_roundtrip_sanity() {
        let vals: Vec<f32> = (0..128).map(|i| ((i as f32) - 64.0) * 0.03).collect();
        let mut p = vec![0u8; 64];
        let mut s = vec![0u8; 4];
        quant_f32_to_mxfp4(&vals, &mut p, &mut s);
        let mut rec = vec![0.0f32; 128];
        dequant_mxfp4_to_f32(&p, &s, &mut rec);
        let (cos, rel, bad) = fidelity_metrics(&vals, &rec);
        assert!(!bad);
        assert!(cos > 0.99, "cos={cos}");
        assert!(rel < 0.15, "rel={rel}");
    }

    #[test]
    fn q8_0_roundtrip_sanity() {
        let vals: Vec<f32> = (0..128).map(|i| ((i as f32) - 64.0) * 0.02).collect();
        let mut q = vec![0u8; 4 * 34];
        quant_f32_to_q8_0(&vals, &mut q);
        let mut rec = vec![0.0f32; 128];
        dequant_q8_0_to_f32(&q, &mut rec);
        let (cos, rel, bad) = fidelity_metrics(&vals, &rec);
        assert!(!bad);
        assert!(cos > 0.9999, "cos={cos}");
        assert!(rel < 0.01, "rel={rel}");
    }

    #[test]
    fn q2_vnni_and_coltiled_roundtrip_sanity() {
        let rows = 64;
        let cols = 128;
        let vals: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.02)
            .collect();
        let mut p = vec![0u8; rows * cols / 4];
        let mut s = vec![0u8; (rows * cols / 32) * 2];
        quant_f32_to_q2_vnni_rowmajor(&vals, rows, cols, &mut p, &mut s);
        let mut rec = vec![0.0f32; rows * cols];
        dequant_q2_vnni_to_f32(&p, &s, rows, cols, &mut rec);
        let (cos, _rel, bad) = fidelity_metrics(&vals, &rec);
        assert!(!bad);
        assert!(cos > 0.89, "vnni cos={cos}");

        let mut cp = vec![0u8; rows * cols / 4];
        let mut cs = vec![0u8; (rows * cols / 32) * 2];
        quant_f32_to_q2_coltiled_w2(&vals, rows, cols, &mut cp, &mut cs);
        let mut crec = vec![0.0f32; rows * cols];
        dequant_q2_coltiled_w2_to_f32(&cp, &cs, rows, cols, &mut crec);
        let (ccos, _crel, cbad) = fidelity_metrics(&vals, &crec);
        assert!(!cbad);
        assert!(ccos > 0.89, "coltiled cos={ccos}");
    }
}

/// Transpose pairs of input nibbles into aligned columns without changing
/// the exponent domain. This is a byte permutation, never a requantization.
pub fn hot_w2_columns(src: &[u8], scales: &[u8], inverse: bool) -> Vec<u8> {
    assert_eq!((src.len(), scales.len()), (768 * 2048, 768 * 128));
    let mut dst = vec![0; src.len() + scales.len()];
    let (p, s) = dst.split_at_mut(src.len());
    for r in 0..768 {
        for b in 0..128 {
            let i = r * 128 + b;
            let j = b * 768 + r;
            if inverse {
                s[i] = scales[j]
            } else {
                s[j] = scales[i]
            }
        }
    }
    for tile in (0..4096).step_by(32) {
        for r in (0..768).step_by(2) {
            for k in (tile..tile + 32).step_by(2) {
                let i = r * 2048 + k / 2;
                let j = k * 384 + r / 2;
                let (a, b) = if inverse {
                    (src[j], src[j + 384])
                } else {
                    (src[i], src[i + 2048])
                };
                let lo = (a & 15) | (b << 4);
                let hi = (a >> 4) | (b & 240);
                if inverse {
                    p[i] = lo;
                    p[i + 2048] = hi
                } else {
                    p[j] = lo;
                    p[j + 384] = hi
                }
            }
        }
    }
    dst
}

#[test]
fn hot_w2_zeroskip_layout_lossless() {
    let x: Vec<u8> = (0..768 * 2176usize)
        .map(|i| (i.wrapping_mul(173) ^ (i >> 11)) as u8)
        .collect();
    let n = 768 * 2048;
    let cols = hot_w2_columns(&x[..n], &x[n..], false);
    assert_eq!(hot_w2_columns(&cols[..n], &cols[n..], true), x);
}

#[test]
fn group64_ternary_exact_both_layouts() {
    let v: Vec<f32> = (0..128 * 128)
        .map(|i| ((i % 3) as f32 - 1.0) * (1 + (i / 64 % 2) + 2 * (i / 8192)) as f32)
        .collect();
    let mut p = vec![0; v.len() / 4];
    let mut s = vec![0; v.len() / 32];
    let mut y = vec![0.; v.len()];
    quant_f32_to_q2_vnni_rowmajor(&v, 128, 128, &mut p, &mut s);
    dequant_q2_vnni_to_f32(&p, &s, 128, 128, &mut y);
    assert_eq!(v, y);
    y.fill(0.);
    quant_f32_to_q2_coltiled_w2(&v, 128, 128, &mut p, &mut s);
    dequant_q2_coltiled_w2_to_f32(&p, &s, 128, 128, &mut y);
    assert_eq!(v, y);
}

#[test]
fn fwht64_lm_roundtrip_both_layouts() {
    let rows = 128;
    let cols = 128;
    // Pseudo-Gaussian multi-term sum (a pure single-tone sine collapses to a sparse spike in FWHT64)
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    let mut next_u = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 40) as f32) / (1u32 << 24) as f32 - 0.5
    };
    let vals: Vec<f32> = (0..rows * cols)
        .map(|_| next_u() + next_u() + next_u() + next_u())
        .collect();
    let mut p = vec![0u8; vals.len() / 4];
    let mut s = vec![0u8; (vals.len() / 64) * 2];
    let mut rec = vec![0.0f32; vals.len()];
    quant_f32_to_fwht64_lm_vnni_rowmajor(&vals, rows, cols, &mut p, &mut s);
    dequant_fwht64_lm_vnni_to_f32(&p, &s, rows, cols, &mut rec);
    let (cos, _, bad) = fidelity_metrics(&vals, &rec);
    assert!(!bad);
    assert!(cos > 0.93, "fwht64_lm vnni cos={cos}");

    rec.fill(0.0);
    quant_f32_to_fwht64_lm_coltiled_w2(&vals, rows, cols, &mut p, &mut s);
    dequant_fwht64_lm_coltiled_w2_to_f32(&p, &s, rows, cols, &mut rec);
    let (ccos, _, cbad) = fidelity_metrics(&vals, &rec);
    assert!(!cbad);
    assert!(ccos > 0.93, "fwht64_lm coltiled cos={ccos}");
}
