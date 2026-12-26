use super::*;
use crate::{cold_audit::Raw, ffi::check, loader::HotExpertBankGpu};
use std::time::Instant;

extern "C" {
    fn nce_hy_pack(
        p: *const u8,
        s: *const u8,
        d: *mut u8,
        t: *mut u8,
        tab: *const u8,
        mode: i32,
        w2: i32,
        raw: i32,
        stream: *mut u8,
    ) -> i32;
    fn nce_hy_run(
        p: *const u8,
        s: *const u8,
        q: *const u8,
        t: *const u8,
        ids: *const u8,
        w: *const f32,
        c: *const u8,
        x: *const f32,
        h: *mut f32,
        y: *mut f32,
        full: i32,
        mode: i32,
        tab: *const u8,
        rot: *mut f32,
        stream: *mut u8,
    ) -> i32;
}
pub(super) struct Hybrid {
    full: i32,
    mode: i32,
    tab: DeviceBuf,
    rot: DeviceBuf,
}
fn table() -> [u8; 64] {
    let mut a = [0u8; 64];
    let mut x = -5f64;
    let mut cdf = 0.;
    for (i, v) in a.iter_mut().enumerate().take(63) {
        let p = (i as f64 + 0.5) / 128.;
        while cdf < p {
            cdf += (-x * x / 2.).exp() * 0.0003989422804014327;
            x += 0.001;
        }
        *v = ((36. * x).round().max(-127.) as i8) as u8;
    }
    a
}
const P: usize = 1572864;
const Q: usize = 1179648;
const S: usize = 98304;
#[cfg(test)]
pub(super) fn scalar_parity() -> Result<(), EngineError> {
    fn upload(src: &[u8]) -> Result<DeviceBuf, EngineError> {
        let mut b = DeviceBuf::alloc(src.len())?;
        b.copy_h2d(src)?;
        Ok(b)
    }
    let st = HipStream::new()?;
    let mut hy = Hybrid::cptc()?;
    let lut = table();
    let mut seed = 983u32;
    let mut bytes = || {
        (0..Q)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 24) as u8
            })
            .collect::<Vec<_>>()
    };
    let (a, b) = (bytes(), bytes());
    let (p, q) = (upload(&a)?, upload(&b)?);
    let s = upload(&[0, 0x24].repeat(S / 2))?;
    let id = upload(&0u32.to_le_bytes())?;
    let count = upload(&1u32.to_le_bytes())?;
    let weight = upload(&1f32.to_le_bytes())?;
    let mut input: Vec<_> = (0..768).map(|i| ((i % 13) as f32 - 6.) * 0.025).collect();
    let x = upload(
        &input
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    let mut h = DeviceBuf::alloc(4096 * 4)?;
    let mut y = DeviceBuf::alloc(768 * 4)?;
    check(unsafe {
        nce_hy_run(
            p.as_ptr(),
            s.as_ptr(),
            q.as_ptr(),
            s.as_ptr(),
            id.as_ptr(),
            weight.as_f32(),
            count.as_ptr(),
            x.as_f32(),
            h.as_mut_f32(),
            y.as_mut_f32(),
            0,
            2,
            hy.tab.as_ptr(),
            hy.rot.as_mut_f32(),
            st.raw(),
        )
    })?;
    st.sync()?;
    let decode = |arr: &[u8], k: usize, r: usize| {
        let g = (k * 12 + r / 64) * 24;
        let mut state = 0usize;
        for j in 0..8 {
            let bit = (3 * r + j) % 192;
            state |= (((arr[g + bit / 8] >> (bit % 8)) & 1) as usize) << j;
        }
        let z = 2 * ((state * 0x6100 >> 10) & 63);
        let level = if z < 64 {
            lut[z] as i8
        } else {
            -(lut[126 - z] as i8)
        };
        (level as f32 * (1.0f32 / 36.0)) / 64.
    };
    input
        .chunks_exact_mut(64)
        .for_each(crate::cold_audit::fwht64_inplace);
    let mut out = vec![0f32; 768];
    let mut zeros = 0;
    for k in 0..4096 {
        let v = input
            .iter()
            .enumerate()
            .map(|(r, t)| decode(&a, k, r) * t)
            .sum::<f32>();
        let u = 16. * (v.max(0.) / 16.).tanh();
        zeros += usize::from(u == 0.);
        for (r, t) in out.iter_mut().enumerate() {
            *t += decode(&b, k, r) * (u * u);
        }
    }
    out.chunks_exact_mut(64)
        .for_each(crate::cold_audit::fwht64_inplace);
    let mut got = [0u8; 3072];
    y.copy_d2h(&mut got)?;
    // Isolate W2 using GPU activations. Include every zero in the scalar FMA
    // and reproduce the HIP strip and merge order for an exact comparison.
    let mut hidden = vec![0u8; 4096 * 4];
    h.copy_d2h(&mut hidden)?;
    let mut dense = vec![0f32; 768];
    for (r, dst) in dense.iter_mut().enumerate() {
        let mut lanes = [0f32; 8];
        for part in 0..32 {
            let mut strip = 0f32;
            for k in part * 128..(part + 1) * 128 {
                let t = f32::from_le_bytes(hidden[4 * k..4 * k + 4].try_into().unwrap());
                strip = decode(&b, k, r).mul_add(t, strip);
            }
            lanes[part % 8] += strip;
        }
        *dst = lanes.into_iter().sum();
    }
    dense
        .chunks_exact_mut(64)
        .for_each(crate::cold_audit::fwht64_inplace);
    let differences = dense
        .iter()
        .zip(got.chunks_exact(4))
        .filter(|(v, bytes)| v.to_le_bytes() != *bytes)
        .count();
    println!("[measured] CPTC W2 dense vs skip differing_outputs={differences}/768");
    assert_eq!(differences, 0);
    let mut err = 0f32;
    for (t, v) in out.iter().zip(got.chunks_exact(4)) {
        let d = (t - f32::from_le_bytes(v.try_into().unwrap())).abs();
        assert!(d.is_finite());
        err = err.max(d);
    }
    println!("[measured] CPTC zeros={zeros}/4096 max_abs_err={err:e}");
    assert!(zeros > 0 && zeros < 4096 && err < 1e-4);
    Ok(())
}
impl Hybrid {
    pub(super) fn cptc() -> Result<Self, EngineError> {
        let mut tab = DeviceBuf::alloc(64)?;
        tab.copy_h2d(&table())?;
        Ok(Self {
            mode: 2,
            full: 0,
            tab,
            rot: DeviceBuf::alloc(3072 * 321)?,
        })
    }
}
impl LoadedModel {
    pub(crate) fn is_cptc(&self) -> bool {
        self.hybrid
            .as_ref()
            .is_some_and(|h| h.mode == 2 && h.full == 0)
            && self
                .weights
                .expert_to_slot_host
                .iter()
                .all(|r| r.iter().filter(|&&s| s >= 0).count() == 208)
    }
    pub(super) fn bench_screen(&mut self, mp: usize) -> Result<(), EngineError> {
        let n = 157;
        self.stream.sync()?;
        for mode in [0, 1, 2] {
            let mut other = None;
            if mode != 0 {
                let mut bank = HotExpertBankGpu {
                    w1p: DeviceBuf::alloc(n * Q)?,
                    w1s: DeviceBuf::alloc(n * S)?,
                    w2p: DeviceBuf::alloc(n * Q)?,
                    w2s: DeviceBuf::alloc(n * S)?,
                };
                let mut tab = DeviceBuf::alloc(64)?;
                tab.copy_h2d(&table())?;
                let b = &self.weights.hot_banks[mp];
                for (p, s, d, t, w2) in [
                    (&b.w1p, &b.w1s, &mut bank.w1p, &mut bank.w1s, 0),
                    (&b.w2p, &b.w2s, &mut bank.w2p, &mut bank.w2s, 1),
                ] {
                    for j in 0..n {
                        check(unsafe {
                            nce_hy_pack(
                                p.as_ptr().add(j * P),
                                s.as_ptr().add(j * S),
                                d.as_mut_ptr().add(j * Q),
                                t.as_mut_ptr().add(j * S),
                                tab.as_ptr(),
                                mode,
                                w2,
                                0,
                                self.stream.raw(),
                            )
                        })?;
                    }
                }
                self.stream.sync()?;
                self.hybrid = Some(Hybrid {
                    full: 0,
                    mode,
                    tab,
                    rot: DeviceBuf::alloc(3072 * 321)?,
                });
                other = Some(std::mem::replace(&mut self.weights.hot_banks[mp], bank));
            }
            self.hot(mp, 0, 0)?;
            self.stream.sync()?;
            let t = Instant::now();
            for _ in 0..64 {
                self.hot(mp, 0, 0)?;
            }
            self.stream.sync()?;
            println!(
                "[hot-probe] mode={mode} L05 count={} mean_us={:.4}",
                self.mb.host_ref().hot_count,
                t.elapsed().as_secs_f64() * 1e6 / 64.
            );
            if let Some(bank) = other {
                self.weights.hot_banks[mp] = bank;
                self.hybrid = None;
            }
        }
        self.hot(mp, 0, 0)
    }
    // Same-size placement control. Reuse the promoted expert's cold storage.
    fn swap_ranked(&mut self, root: &Path) -> Result<(), EngineError> {
        use nemochonk_pack::quant_pack::*;
        let domains: Vec<std::collections::BTreeMap<String, Vec<u64>>> =
            serde_json::from_slice(&std::fs::read("target/hybrid-domains.json")?)?;
        let mut raw = Raw::open(root)?;
        let mut values = vec![0f32; 4096 * 768];
        let w = &mut self.weights;
        self.stream.sync()?;
        let start = Instant::now();
        for (mp, &l) in MOE_LAYER_INDICES.iter().enumerate() {
            let mut ids: Vec<usize> = (0..512).collect();
            let map = &mut w.expert_to_slot_host[mp];
            ids.sort_by_cached_key(|&e| {
                (
                    map[e] < 0,
                    std::cmp::Reverse(domains.iter().map(|d| d[&l.to_string()][e]).sum::<u64>()),
                    map[e].unsigned_abs(),
                )
            });
            let hb = &mut w.hot_banks[mp];
            for j in 0..4 {
                let (down, up) = (ids[156 - j], ids[157 + j]);
                let slot = map[down] as usize;
                let cp = w.cold_ptrs[mp][up];
                for (part, r, c, ptr, dp, ds) in [
                    ("w1", 4096, 768, cp.w1p, &mut hb.w1p, &mut hb.w1s),
                    ("w2", 768, 4096, cp.w2p, &mut hb.w2p, &mut hb.w2s),
                ] {
                    raw.load(&format!("layers.{l}.experts.{down}.{part}.weight"), r, c)?;
                    dequant_mxfp4_to_f32(&raw.bytes, &raw.scales, &mut values);
                    let offset = ptr as usize - w.cold_bank.as_ptr() as usize;
                    let (p, s) = w.cold_bank[offset..offset + 786432 + S].split_at_mut(786432);
                    if part == "w1" {
                        quant_f32_to_fwht64_lm_vnni_rowmajor(&values, r, c, p, s)
                    } else {
                        quant_f32_to_fwht64_lm_coltiled_w2(&values, r, c, p, s)
                    }
                    raw.load(&format!("layers.{l}.experts.{up}.{part}.weight"), r, c)?;
                    let tmp;
                    let (a, b) = if part == "w2" {
                        tmp = hot_w2_columns(&raw.bytes, &raw.scales, false);
                        tmp.split_at(P)
                    } else {
                        (raw.bytes.as_slice(), raw.scales.as_slice())
                    };
                    dp.copy_h2d_at(slot * P, a, &self.stream)?;
                    ds.copy_h2d_at(slot * S, b, &self.stream)?;
                    self.stream.sync()?;
                }
                map.swap(up, down);
                w.cold_ptrs[mp].swap(up, down);
            }
            w.expert_to_slot_gpu[mp]
                .copy_h2d(unsafe { std::slice::from_raw_parts(map.as_ptr().cast(), 1024) })?;
            let rate = (mp + 1) as f64 / start.elapsed().as_secs_f64();
            println!(
                "[hybrid] arm=Zipf157 layers={}/28 rate={rate:.3} layers/s remaining_s={:.1}",
                mp + 1,
                (27 - mp) as f64 / rate
            );
        }
        Ok(())
    }
    pub fn start_hybrid_screen(&mut self, root: &Path, arm: &str) -> Result<(), EngineError> {
        let (mode, full, n) = match arm {
            "CPTC" => (2, 0usize, 208usize),
            "R2" => (1, 28, 200),
            "CPTC157" => (2, 0, 157),
            "MXControl" => (1, 157, 157),
            "Zipf157" => (0, 157, 157),
            _ => return Err(EngineError::Invalid("unknown hybrid".into())),
        };
        if self.weights.header.version != 2
            || self.hybrid.is_some()
            || self.weights.header.hot_per_layer != 157
            || self.weights.header.cold_layout != 2
            || !self.sparse
            || !self.graph_segs.is_empty()
        {
            return Err(EngineError::Invalid(
                "requires fresh FWHT64 debug model".into(),
            ));
        }
        if arm == "Zipf157" {
            return self.swap_ranked(root);
        }
        let domains: Vec<std::collections::BTreeMap<String, Vec<u64>>> =
            serde_json::from_slice(&std::fs::read("target/hybrid-domains.json")?)?;
        assert_eq!(domains.len(), 4);
        let mut raw = Raw::open(root)?;
        let mut tab = DeviceBuf::alloc(64)?;
        tab.copy_h2d(&table())?;
        let mut temp = DeviceBuf::alloc(P)?;
        let mut sc = DeviceBuf::alloc(S)?;
        self.stream.sync()?;
        let start = Instant::now();
        for (mp, &l) in MOE_LAYER_INDICES.iter().enumerate() {
            let old = self.weights.expert_to_slot_host[mp];
            let mut ids: Vec<usize> = (0..512).collect();
            ids.sort_by_key(|&e| {
                let hits: u64 = domains.iter().map(|d| d[&l.to_string()][e]).sum();
                (
                    old[e] < 0,
                    std::cmp::Reverse(hits),
                    old[e].unsigned_abs(),
                    e,
                )
            });
            let plen = full * P + (n - full) * Q;
            let mut bank = HotExpertBankGpu {
                w1p: DeviceBuf::alloc(plen)?,
                w1s: DeviceBuf::alloc(n * S)?,
                w2p: DeviceBuf::alloc(plen)?,
                w2s: DeviceBuf::alloc(n * S)?,
            };
            let src = &self.weights.hot_banks[mp];
            let mut routes = [-1i16; 512];
            for (slot, &eid) in ids[..n].iter().enumerate() {
                routes[eid] = slot as i16;
                for w2 in [false, true] {
                    let (p, s, dp, ds) = if w2 {
                        (&src.w2p, &src.w2s, &mut bank.w2p, &mut bank.w2s)
                    } else {
                        (&src.w1p, &src.w1s, &mut bank.w1p, &mut bank.w1s)
                    };
                    let from_raw = old[eid] < 0;
                    let (a, b) = if from_raw {
                        self.stream.sync()?;
                        let (part, rows, cols) = if w2 {
                            ("w2", 768, 4096)
                        } else {
                            ("w1", 4096, 768)
                        };
                        raw.load(
                            &format!("layers.{l}.experts.{eid}.{part}.weight"),
                            rows,
                            cols,
                        )?;
                        temp.copy_h2d(&raw.bytes)?;
                        sc.copy_h2d(&raw.scales)?;
                        (temp.as_ptr(), sc.as_ptr())
                    } else {
                        let j = old[eid] as usize;
                        assert!(j < 157);
                        unsafe { (p.as_ptr().add(j * P), s.as_ptr().add(j * S)) }
                    };
                    let offset = slot.min(full) * P + slot.saturating_sub(full) * Q;
                    assert!(slot >= full || !from_raw);
                    check(unsafe {
                        nce_hy_pack(
                            a,
                            b,
                            dp.as_mut_ptr().add(offset),
                            ds.as_mut_ptr().add(slot * S),
                            tab.as_ptr(),
                            if slot < full { 0 } else { mode },
                            w2 as i32,
                            from_raw as i32,
                            self.stream.raw(),
                        )
                    })?;
                }
            }
            self.stream.sync()?;
            self.weights.hot_banks[mp] = bank;
            self.weights.expert_to_slot_host[mp] = routes;
            self.weights.expert_to_slot_gpu[mp]
                .copy_h2d(unsafe { std::slice::from_raw_parts(routes.as_ptr().cast(), 1024) })?;
            let elapsed = start.elapsed().as_secs_f64();
            let rate = (mp + 1) as f64 / elapsed;
            println!("[hybrid] arm={arm} layers={}/28 elapsed={elapsed:.2}s rate={rate:.3} layers/s remaining_s={:.1}",mp+1,(27-mp) as f64/rate);
        }
        self.hybrid = Some(Hybrid {
            full: full as i32,
            mode,
            tab,
            rot: DeviceBuf::alloc(3072 * 321)?,
        });
        Ok(())
    }
    pub(super) fn hybrid_hot(&mut self, mp: usize) -> Result<(), EngineError> {
        let b = &self.weights.hot_banks[mp];
        let h = self.hybrid.as_mut().unwrap();
        check(unsafe {
            nce_hy_run(
                b.w1p.as_ptr(),
                b.w1s.as_ptr(),
                b.w2p.as_ptr(),
                b.w2s.as_ptr(),
                self.moe_hot_slots.as_ptr(),
                self.moe_hot_weights.as_f32(),
                self.moe_hot_count.as_ptr(),
                self.moe_z.as_f32(),
                self.moe_h_batch.as_mut_f32(),
                self.moe_y_hot.as_mut_f32(),
                h.full,
                h.mode,
                h.tab.as_ptr(),
                h.rot.as_mut_f32(),
                self.stream.raw(),
            )
        })
    }
}
