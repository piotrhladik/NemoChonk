//! Write a cold-preserving v3 copy from a verified FWHT64 source plus resident CPTC banks.
use crate::{loader::*, EngineError, LoadedModel};
use std::{
    fs::{File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
    time::Instant,
};
const P: usize = 1179648;
const S: usize = 98304;
fn invalid(s: &str) -> EngineError {
    EngineError::Invalid(s.into())
}
pub(crate) fn validate(
    h: &NchonkHeader,
    dir: &[TensorEntry],
    rt: &[u8],
    len: u64,
) -> Result<(), EngineError> {
    if h.total_bytes != len
        || h.dir_offset.checked_add(h.dir_bytes) != Some(len)
        || rt.len() != 28 * 1024
        || h.num_entries != dir.len() as u64
        || h.num_moe_layers != 28
        || h.num_experts != 512
        || h.hot_per_layer != 208
        || h.cold_per_layer != 304
        || h.routing_table_offset.checked_add(h.routing_table_bytes) != Some(h.dir_offset)
    {
        return Err(invalid("v3 sections"));
    }
    let mut seen = vec![0u8; 28 * 512];
    let mut slots = vec![false; 28 * 512];
    let mut end = 128u64;
    for e in dir {
        if e.offset < end || e.nbytes == 0 {
            return Err(invalid("v3 overlap"));
        }
        end = e
            .offset
            .checked_add(e.nbytes)
            .ok_or_else(|| invalid("v3 overflow"))?;
        if end > h.routing_table_offset {
            return Err(invalid("v3 range"));
        }
        if let Some((m, id, part)) = parse_layer_expert(&e.name) {
            if id >= 512 {
                return Err(invalid("expert id"));
            }
            let j = m * 512 + id;
            let code = i16::from_le_bytes([rt[j * 2], rt[j * 2 + 1]]) as i32;
            let (tier, slot, p, dtype) = if code >= 0 {
                if code >= 208 {
                    return Err(invalid("hot slot"));
                }
                (Tier::Vram, code as usize, P, NchonkDtype::Cptc3L8)
            } else {
                if code < -304 {
                    return Err(invalid("cold slot"));
                }
                (
                    Tier::RamCold,
                    (-code - 1) as usize,
                    786432,
                    if part == "w1" {
                        NchonkDtype::Fwht64LmVnni
                    } else {
                        NchonkDtype::Fwht64LmColTiled
                    },
                )
            };
            let mask = if part == "w1" { 1 } else { 2 };
            if seen[j] & mask != 0
                || e.slot != Some(slot as u16)
                || e.tier != tier
                || e.dtype != dtype
                || e.packed_bytes != p as u64
                || e.nbytes != (p + S) as u64
            {
                return Err(invalid(&format!(
                    "v3 layout {} {:?} expected {:?}",
                    e.name, e.dtype, dtype
                )));
            }
            if seen[j] == 0
                && std::mem::replace(
                    &mut slots[m * 512 + slot + if code < 0 { 208 } else { 0 }],
                    true,
                )
            {
                return Err(invalid("v3 duplicate slot"));
            }
            seen[j] |= mask;
        }
    }
    if seen.iter().any(|&v| v != 3) {
        return Err(invalid("v3 missing matrices"));
    }
    Ok(())
}
fn section(f: &mut File, off: u64, len: u64) -> Result<Vec<u8>, EngineError> {
    f.seek(SeekFrom::Start(off))?;
    let mut data = vec![0; len as usize];
    f.read_exact(&mut data)?;
    Ok(data)
}
fn checksum(b: &[u8]) -> u32 {
    let mut v = 0u64;
    let mut chunks = b.chunks_exact(8);
    for c in &mut chunks {
        v = unsafe {
            std::arch::x86_64::_mm_crc32_u64(v, u64::from_le_bytes(c.try_into().unwrap()))
        };
    }
    for &c in chunks.remainder() {
        v = unsafe { std::arch::x86_64::_mm_crc32_u8(v as u32, c) } as u64;
    }
    v as u32
}
fn tick(stage: &str, i: usize, total: usize, t: Instant, last: &mut Instant) {
    if last.elapsed().as_secs() >= 4 || i == total {
        let rate = i as f64 / t.elapsed().as_secs_f64();
        println!("[v3] {stage} tensors={i}/{total} elapsed={:.2}s rate={rate:.2} tensors/s remaining_s={:.1}",t.elapsed().as_secs_f64(),(total-i) as f64/rate);
        *last = Instant::now();
    }
}
pub fn write_verified(m: &LoadedModel, source: &Path, out: &Path) -> Result<(), EngineError> {
    if !m.is_cptc() || m.weights.header.version != 2 || m.weights.header.cold_layout != 2 {
        return Err(invalid("requires CPTC converted FWHT64"));
    }
    if !is_x86_feature_detected!("sse4.2") {
        return Err(invalid("CRC32C unavailable"));
    }
    let tmp = out.with_extension("nchonk.partial");
    if out.exists() {
        return Err(invalid("refusing to overwrite an existing pack"));
    }
    let mut src = File::open(source)?;
    let mut h = m.weights.header;
    let mut dir: Vec<TensorEntry> =
        serde_json::from_slice(&section(&mut src, h.dir_offset, h.dir_bytes)?)?;
    dir.sort_by_key(|e| e.offset);
    let mut cold = [0i16; 28];
    let mut rt = Vec::new();
    for (mp, row) in m.weights.expert_to_slot_host.iter().enumerate() {
        for &slot in row {
            let id = if slot < 0 {
                cold[mp] += 1;
                -cold[mp]
            } else {
                slot
            };
            rt.extend_from_slice(&id.to_le_bytes());
        }
    }
    let mut dst = OpenOptions::new()
        .create_new(true)
        .read(true)
        .write(true)
        .open(&tmp)?;
    dst.write_all(&[0; 128])?;
    let mut buf = Vec::new();
    let mut checks = vec![];
    let mut cursor = 128u64;
    h.version = 3;
    h.hot_per_layer = 208;
    h.cold_per_layer = 304;
    h.reserved[0] = 0x43330801;
    h.vram_weight_bytes = 0;
    h.ram_cold_bytes = 0;
    let count = dir.len();
    let t = Instant::now();
    let mut last = t;
    for (i, e) in dir.iter_mut().enumerate() {
        let mut copy = true;
        if let Some((mp, id, part)) = parse_layer_expert(&e.name) {
            let j = (mp * 512 + id) * 2;
            let slot = i16::from_le_bytes([rt[j], rt[j + 1]]);
            if slot >= 0 {
                let b = &m.weights.hot_banks[mp];
                let (p, s) = if part == "w1" {
                    (&b.w1p, &b.w1s)
                } else {
                    (&b.w2p, &b.w2s)
                };
                e.tier = Tier::Vram;
                e.slot = Some(slot as u16);
                e.dtype = NchonkDtype::Cptc3L8;
                e.nbytes = (P + S) as u64;
                e.packed_bytes = P as u64;
                buf.resize(P + S, 0);
                p.copy_d2h_from(slot as usize * P, &mut buf[..P])?;
                s.copy_d2h_from(slot as usize * S, &mut buf[P..])?;
                copy = false;
            } else {
                if e.tier != Tier::RamCold {
                    return Err(invalid("unexpected demotion"));
                }
                e.slot = Some((-slot - 1) as u16);
            }
        }
        if copy {
            buf.resize(e.nbytes as usize, 0);
            src.seek(SeekFrom::Start(e.offset))?;
            src.read_exact(&mut buf)?;
        }
        if parse_layer_expert(&e.name).is_some()
            && buf[e.packed_bytes as usize..]
                .chunks_exact(2)
                .any(|s| s[1] & 0x7c == 0x7c)
        {
            return Err(invalid("nonfinite FP16 expert scale"));
        }
        let pad = ((64 - cursor % 64) % 64) as usize;
        dst.write_all(&[0; 64][..pad])?;
        cursor += pad as u64;
        e.offset = cursor;
        checks.push(checksum(&buf));
        dst.write_all(&buf)?;
        cursor += e.nbytes;
        match e.tier {
            Tier::Vram => h.vram_weight_bytes += e.nbytes,
            Tier::RamCold => h.ram_cold_bytes += e.nbytes,
        }
        tick("write", i + 1, count, t, &mut last);
    }
    h.routing_table_offset = cursor;
    h.routing_table_bytes = rt.len() as u64;
    dst.write_all(&rt)?;
    let json = serde_json::to_vec(&dir)?;
    h.dir_offset = cursor + h.routing_table_bytes;
    h.dir_bytes = json.len() as u64;
    h.total_bytes = h.dir_offset + h.dir_bytes;
    dst.write_all(&json)?;
    validate(&h, &dir, &rt, h.total_bytes)?;
    dst.seek(SeekFrom::Start(0))?;
    // repr(C) header has no padding (8 + 6*4 + 9*8 + 6*4).
    let header =
        unsafe { std::slice::from_raw_parts((&h as *const NchonkHeader).cast::<u8>(), 128) };
    dst.write_all(header)?;
    dst.sync_all()?;
    if section(&mut dst, 0, 128)? != header
        || section(&mut dst, h.routing_table_offset, h.routing_table_bytes)? != rt
        || section(&mut dst, h.dir_offset, h.dir_bytes)? != json
        || dst.metadata()?.len() != h.total_bytes
    {
        return Err(invalid("metadata mismatch"));
    }
    let t2 = Instant::now();
    for (i, e) in dir.iter().enumerate() {
        buf.resize(e.nbytes as usize, 0);
        dst.seek(SeekFrom::Start(e.offset))?;
        dst.read_exact(&mut buf)?;
        if checksum(&buf) != checks[i] {
            return Err(invalid("v3 payload CRC mismatch"));
        }
        tick("verify", i + 1, count, t2, &mut last);
    }
    drop(dst);
    if out.exists() {
        return Err(invalid("destination already exists"));
    }
    std::fs::rename(tmp, out)?;
    println!(
        "[measured] v3 bytes={} cold={} tensors={count} CRC32C matched, write_verify_seconds={:.2}",
        h.total_bytes,
        h.cold_bank_bytes(),
        t.elapsed().as_secs_f64()
    );
    Ok(())
}
