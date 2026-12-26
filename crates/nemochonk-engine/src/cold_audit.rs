//! Offline teacher-forced audit. Never used in graph capture.
use crate::{
    cpu_pool::{e8m0_to_f32, f16_bits_to_f32, f32_to_f16_bits, sqrelu_tanh_clamp},
    loader::{ColdExpertPtrs, NchonkWeights},
    EngineError,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColdMode {
    Mxfp4,
    TernaryFp32,
    LloydMax,
    Fwht64LloydMax,
    Fwht64LloydMaxOpt,
    Fwht64Ternary,
}

const LM_LEVELS: [f32; 4] = [-1.5104176, -0.45278004, 0.45278004, 1.5104176];
const LM_TH0: f32 = (-1.5104176 - 0.45278004) * 0.5; // -0.9815988
const LM_TH2: f32 = (0.45278004 + 1.5104176) * 0.5;   //  0.9815988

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
fn quant_group64_lloyd_max(g: &mut [f32], refit: bool) {
    let mut ss = 0.0f32;
    for &v in g.iter() {
        ss += v * v;
    }
    let rms = (ss * (1.0 / 64.0)).sqrt();
    if rms < 1e-12 {
        g.fill(0.0);
        return;
    }
    let inv = 1.0 / rms;
    let mut codes = [0u8; 64];
    for (i, &v) in g.iter().enumerate() {
        let z = v * inv;
        codes[i] = if z < LM_TH0 {
            0
        } else if z < 0.0 {
            1
        } else if z < LM_TH2 {
            2
        } else {
            3
        };
    }
    let scale = if refit {
        let mut num = 0.0f32;
        let mut den = 0.0f32;
        for (i, &v) in g.iter().enumerate() {
            let c = LM_LEVELS[codes[i] as usize];
            num += v * c;
            den += c * c;
        }
        if den > 1e-12 { num / den } else { rms }
    } else {
        rms
    };
    let s16 = f16_bits_to_f32(f32_to_f16_bits(scale));
    for (dst, &c) in g.iter_mut().zip(&codes) {
        *dst = LM_LEVELS[c as usize] * s16;
    }
}

#[inline]
fn quant_group64_ternary_opt(g: &mut [f32]) {
    let mut amax = 0.0f32;
    for &v in g.iter() {
        amax = amax.max(v.abs());
    }
    if amax < 1e-12 {
        g.fill(0.0);
        return;
    }
    // Zero-preserving MSE threshold ~0.35 * amax (or 0.7 * mean|g|)
    let mut abs_sum = 0.0f32;
    for &v in g.iter() {
        abs_sum += v.abs();
    }
    let th = 0.7 * (abs_sum * (1.0 / 64.0));
    let mut num = 0.0f32;
    let mut den = 0.0f32;
    let mut codes = [0i8; 64];
    for (i, &v) in g.iter().enumerate() {
        let c = if v > th { 1i8 } else if v < -th { -1i8 } else { 0i8 };
        codes[i] = c;
        num += v * (c as f32);
        den += (c as f32) * (c as f32);
    }
    let scale = if den > 0.0 { num / den } else { 0.0 };
    let s16 = f16_bits_to_f32(f32_to_f16_bits(scale));
    for (dst, &c) in g.iter_mut().zip(&codes) {
        *dst = (c as f32) * s16;
    }
}
use std::{
    collections::HashMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};
#[derive(serde::Deserialize)]
struct Entry {
    data_offsets: [u64; 2],
    shape: Vec<usize>,
    dtype: String,
}
pub struct Raw {
    files: Vec<File>,
    index: HashMap<String, (usize, u64, Entry)>,
    pub(crate) bytes: Vec<u8>,
    pub(crate) scales: Vec<u8>,
}
impl Raw {
    pub fn open(root: &Path) -> Result<Self, EngineError> {
        let mut files = vec![];
        let mut index = HashMap::new();
        for i in 1..=4 {
            let mut f = File::open(root.join(format!("consolidated-{i:05}-of-00004.safetensors")))?;
            let mut n = [0; 8];
            f.read_exact(&mut n)?;
            let size = u64::from_le_bytes(n);
            if size > 100_000_000 {
                return Err(EngineError::Invalid("oversize header".into()));
            }
            let mut buf = vec![0; size as usize];
            f.read_exact(&mut buf)?;
            let map: HashMap<String, serde_json::Value> = serde_json::from_slice(&buf)?;
            for (key, v) in map {
                if key.starts_with("layers.") && key.contains(".experts.") {
                    index.insert(key, (files.len(), size + 8, serde_json::from_value(v)?));
                }
            }
            files.push(f);
        }
        Ok(Self {
            files,
            index,
            bytes: vec![0; 4096 * 384],
            scales: vec![0; 4096 * 24],
        })
    }
    pub(crate) fn load(&mut self, key: &str, rows: usize, cols: usize) -> Result<(), EngineError> {
        for (name, dst, width) in [
            (key.to_owned(), &mut self.bytes, cols / 2),
            (format!("{key}_scale"), &mut self.scales, cols / 32),
        ] {
            let (i, base, e) = self
                .index
                .get(&name)
                .ok_or_else(|| EngineError::Invalid(name.clone()))?;
            let [lo, hi] = e.data_offsets;
            if e.dtype != "U8"
                || e.shape != [rows, width]
                || hi.checked_sub(lo) != Some(dst.len() as u64)
            {
                return Err(EngineError::Invalid(name));
            }
            let f = &mut self.files[*i];
            f.seek(SeekFrom::Start(base + lo))?;
            f.read_exact(dst)?;
        }
        Ok(())
    }
}

pub struct ColdAudit {
    pub raw: Option<Raw>,
    pub mode: ColdMode,
    matrix: Vec<f32>,
}
impl ColdAudit {
    pub fn new(raw: Option<Raw>) -> Self {
        let mode = if raw.is_some() {
            ColdMode::Mxfp4
        } else {
            ColdMode::TernaryFp32
        };
        Self {
            raw,
            mode,
            matrix: vec![0.; 4096 * 768],
        }
    }
    pub fn new_with_mode(raw: Raw, mode: ColdMode) -> Self {
        Self {
            raw: Some(raw),
            mode,
            matrix: vec![0.; 4096 * 768],
        }
    }
    fn project(
        &mut self,
        model: &NchonkWeights,
        cp: ColdExpertPtrs,
        key: &str,
        x: &[f32],
        y: &mut [f32],
    ) -> Result<(), EngineError> {
        let w = &mut self.matrix;
        let w1 = x.len() == 768;
        let mut x_rot_buf = [0.0f32; 768];
        let prod_fwht64_lm = self.raw.is_none() && model.header.cold_layout == 2;
        let x_use: &[f32] = if (matches!(
            self.mode,
            ColdMode::Fwht64LloydMax | ColdMode::Fwht64LloydMaxOpt | ColdMode::Fwht64Ternary
        ) || prod_fwht64_lm)
            && w1
        {
            x_rot_buf.copy_from_slice(x);
            for chunk in x_rot_buf.chunks_exact_mut(64) {
                fwht64_inplace(chunk);
            }
            &x_rot_buf
        } else {
            x
        };
        if let Some(raw) = self.raw.as_mut() {
            raw.load(key, y.len(), x.len())?;
            const LUT: [f32; 16] = [
                0., 0.5, 1., 1.5, 2., 3., 4., 6., -0., -0.5, -1., -1.5, -2., -3., -4., -6.,
            ];
            for ((dst, p), &s) in w
                .chunks_exact_mut(32)
                .zip(raw.bytes.chunks_exact(16))
                .zip(&raw.scales)
            {
                let scale = e8m0_to_f32(s);
                for (pair, &b) in dst.chunks_exact_mut(2).zip(p) {
                    pair[0] = LUT[(b & 15) as usize] * scale;
                    pair[1] = LUT[(b >> 4) as usize] * scale;
                }
            }
            match self.mode {
                ColdMode::Mxfp4 => {}
                ColdMode::TernaryFp32 => {}
                ColdMode::LloydMax | ColdMode::Fwht64LloydMax | ColdMode::Fwht64LloydMaxOpt | ColdMode::Fwht64Ternary => {
                    let use_fwht = self.mode != ColdMode::LloydMax;
                    let refit = self.mode == ColdMode::Fwht64LloydMaxOpt;
                    let use_tern = self.mode == ColdMode::Fwht64Ternary;
                    if w1 {
                        // Input-side group-64 quantization along rows of W1 [4096, 768]
                        for g in w.chunks_exact_mut(64) {
                            if use_fwht {
                                fwht64_inplace(g);
                            }
                            if use_tern {
                                quant_group64_ternary_opt(g);
                            } else {
                                quant_group64_lloyd_max(g, refit);
                            }
                        }
                    } else {
                        // Output-side group-64 quantization along columns of W2 [768, 4096]
                        // Preserves 100% of ReLU^2 zero-skip on input h!
                        let mut col = [0.0f32; 64];
                        for k in 0..4096 {
                            for gb in 0..12 {
                                let r0 = gb * 64;
                                for i in 0..64 {
                                    col[i] = w[(r0 + i) * 4096 + k];
                                }
                                if use_fwht {
                                    fwht64_inplace(&mut col);
                                }
                                if use_tern {
                                    quant_group64_ternary_opt(&mut col);
                                } else {
                                    quant_group64_lloyd_max(&mut col, refit);
                                }
                                for i in 0..64 {
                                    w[(r0 + i) * 4096 + k] = col[i];
                                }
                            }
                        }
                    }
                }
            }
        } else {
            let bank = &model.cold_bank;
            let offset = |p: *const u8| {
                (p as usize)
                    .checked_sub(bank.as_ptr() as usize)
                    .ok_or_else(|| EngineError::Invalid("invalid cold pointer".into()))
            };
            let (p, s) = if w1 {
                (offset(cp.w1p)?, offset(cp.w1s)?)
            } else {
                (offset(cp.w2p)?, offset(cp.w2s)?)
            };
            let codes = bank
                .get(p..p + 786432)
                .ok_or_else(|| EngineError::Invalid("weights out of bounds".into()))?;
            let scales = bank
                .get(s..s + 98304)
                .ok_or_else(|| EngineError::Invalid("scales out of bounds".into()))?;
            for (g, (bytes, sc)) in codes
                .chunks_exact(16)
                .zip(scales.chunks_exact(2))
                .enumerate()
            {
                let v = f16_bits_to_f32(u16::from_le_bytes([sc[0], sc[1]]));
                let lut = if prod_fwht64_lm {
                    [
                        LM_LEVELS[0] * v,
                        LM_LEVELS[1] * v,
                        LM_LEVELS[2] * v,
                        LM_LEVELS[3] * v,
                    ]
                } else {
                    [-v, 0., v, 0.]
                };
                if w1 {
                    let dst = &mut w[g * 64..][..64];
                    for j in 0..4 {
                        for i in 0..16 {
                            dst[j * 16 + i] = lut[((bytes[i] >> (2 * j)) & 3) as usize];
                        }
                    }
                } else {
                    let col = g / 12;
                    let row = (g % 12) * 64;
                    for i in 0..64 {
                        w[(row + i) * 4096 + col] =
                            lut[((bytes[i / 4] >> (2 * (i % 4))) & 3) as usize];
                    }
                }
            }
        }
        for (dst, row) in y.iter_mut().zip(w.chunks_exact(x_use.len())) {
            let mut acc = [0f32; 32];
            for (a, b) in row.chunks_exact(32).zip(x_use.chunks_exact(32)) {
                for i in 0..32 {
                    acc[i] += a[i] * b[i];
                }
            }
            *dst = acc.iter().sum();
        }
        if (matches!(
            self.mode,
            ColdMode::Fwht64LloydMax | ColdMode::Fwht64LloydMaxOpt | ColdMode::Fwht64Ternary
        ) || prod_fwht64_lm)
            && !w1
        {
            for chunk in y.chunks_exact_mut(64) {
                fwht64_inplace(chunk);
            }
        }
        Ok(())
    }
    pub(crate) fn evaluate(
        &mut self,
        model: &NchonkWeights,
        mp: usize,
        ids: &[u32],
        weights: &[f32],
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), EngineError> {
        let layer = crate::loader::MOE_LAYER_INDICES[mp];
        for (&id, &rw) in ids.iter().zip(weights) {
            let cp = model.cold_ptrs[mp][id as usize];
            let mut h = [0.; 4096];
            let mut y = [0.; 768];
            self.project(
                model,
                cp,
                &format!("layers.{layer}.experts.{id}.w1.weight"),
                x,
                &mut h,
            )?;
            for v in &mut h {
                *v = sqrelu_tanh_clamp(*v);
            }
            self.project(
                model,
                cp,
                &format!("layers.{layer}.experts.{id}.w2.weight"),
                &h,
                &mut y,
            )?;
            for (dst, v) in out.iter_mut().zip(y) {
                *dst = rw.mul_add(v, *dst);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fwht64_is_exact_involution() {
        let orig: Vec<f32> = (0..64).map(|i| ((i as f32 * 0.41).sin()) * 3.0).collect();
        let mut v = orig.clone();
        fwht64_inplace(&mut v);
        fwht64_inplace(&mut v);
        let max_err = orig
            .iter()
            .zip(&v)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "fwht64 max_err={max_err}");
    }
}
