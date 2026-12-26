// OCP MXFP4 (4.25 bpw: 16B packed FP4 E2M1 + 1B E8M0 scale per 32 elems)
// and Cold 2.25-bit (2.25 bpw: 8B packed 2-bit codes + 1B E8M0 scale per 32 elems).

pub const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

pub const Q2_LUT: [f32; 4] = [-1.5, -0.5, 0.5, 1.5];

#[inline]
pub fn e8m0_to_f32(s: u8) -> f32 {
    if s == 255 {
        return 0.0;
    }
    if s == 0 {
        return f32::from_bits(1u32);
    }
    f32::from_bits((s as u32) << 23)
}

#[inline]
pub fn sqrelu_tanh_clamp(z: f32) -> f32 {
    if z <= 0.0 {
        return 0.0;
    }
    let sq = z * z;
    16.0 * (sq * (1.0 / 16.0)).tanh()
}

pub struct Xorshift64(pub u64);

impl Xorshift64 {
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    #[inline]
    pub fn next_f32_signed(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as u32; // 24 bits
        (u as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }
}

pub fn fill_random_mxfp4(packed: &mut [u8], scales: &mut [u8], seed: u64) {
    let mut rng = Xorshift64(seed);
    for chunk in packed.chunks_exact_mut(8) {
        chunk.copy_from_slice(&rng.next_u64().to_le_bytes());
    }
    let rem = packed.len() % 8;
    if rem > 0 {
        let bytes = rng.next_u64().to_le_bytes();
        let start = packed.len() - rem;
        packed[start..].copy_from_slice(&bytes[..rem]);
    }
    // Keep E8M0 scale exponents in realistic range 2^-8 .. 2^-4 (119..=123)
    for s in scales.iter_mut() {
        *s = 119 + (rng.next_u64() % 5) as u8;
    }
}

pub fn fill_random_q2(packed: &mut [u8], scales: &mut [u8], seed: u64) {
    let mut rng = Xorshift64(seed);
    for chunk in packed.chunks_exact_mut(8) {
        chunk.copy_from_slice(&rng.next_u64().to_le_bytes());
    }
    let rem = packed.len() % 8;
    if rem > 0 {
        let bytes = rng.next_u64().to_le_bytes();
        let start = packed.len() - rem;
        packed[start..].copy_from_slice(&bytes[..rem]);
    }
    for s in scales.iter_mut() {
        *s = 119 + (rng.next_u64() % 5) as u8;
    }
}

pub fn scalar_mxfp4_gemv(
    w_packed: &[u8],
    w_scale: &[u8],
    x: &[f32],
    y: &mut [f32],
    rows: usize,
    cols: usize,
) {
    let k_blocks = cols / 32;
    let p_row_stride = cols / 2;
    for r in 0..rows {
        let wp = &w_packed[r * p_row_stride..(r + 1) * p_row_stride];
        let ws = &w_scale[r * k_blocks..(r + 1) * k_blocks];
        let mut sum = 0.0f32;
        for b in 0..k_blocks {
            let scale = e8m0_to_f32(ws[b]);
            let mut acc = 0.0f32;
            let base_p = b * 16;
            let base_x = b * 32;
            for i in 0..16 {
                let byte = wp[base_p + i];
                let lo = (byte & 0x0F) as usize;
                let hi = (byte >> 4) as usize;
                acc += E2M1_LUT[lo] * x[base_x + i * 2];
                acc += E2M1_LUT[hi] * x[base_x + i * 2 + 1];
            }
            sum += acc * scale;
        }
        y[r] = sum;
    }
}

pub fn scalar_q2_gemv(
    w_packed: &[u8],
    w_scale: &[u8],
    x: &[f32],
    y: &mut [f32],
    rows: usize,
    cols: usize,
) {
    let k_blocks = cols / 32;
    let p_row_stride = cols / 4;
    for r in 0..rows {
        let wp = &w_packed[r * p_row_stride..(r + 1) * p_row_stride];
        let ws = &w_scale[r * k_blocks..(r + 1) * k_blocks];
        let mut sum = 0.0f32;
        for b in 0..k_blocks {
            let scale = e8m0_to_f32(ws[b]);
            let mut acc = 0.0f32;
            let base_p = b * 8;
            let base_x = b * 32;
            for i in 0..8 {
                let byte = wp[base_p + i];
                acc += Q2_LUT[(byte & 3) as usize] * x[base_x + i * 4];
                acc += Q2_LUT[((byte >> 2) & 3) as usize] * x[base_x + i * 4 + 1];
                acc += Q2_LUT[((byte >> 4) & 3) as usize] * x[base_x + i * 4 + 2];
                acc += Q2_LUT[((byte >> 6) & 3) as usize] * x[base_x + i * 4 + 3];
            }
            sum += acc * scale;
        }
        y[r] = sum;
    }
}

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
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    let f_exp = (exp + 127 - 15) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp16_roundtrip() {
        for &v in &[0.0f32, -0.0, 1.0, -1.5, 0.125, 3.16, 16.0, -42.25] {
            let b = f32_to_f16_bits(v);
            let r = f16_bits_to_f32(b);
            assert!((v - r).abs() <= 0.05, "v={v} r={r}");
        }
    }
}
