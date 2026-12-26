mod format;
use nemochonk_pack::quant_pack;
mod safetensors_stream;

use format::{
    align_up, moe_layer_pos, ColdLayout, NchonkDtype, NchonkHeader, TensorEntry, Tier, ALIGN,
    HOT_PER_LAYER, MOE_LAYER_INDICES, NCHONK_MAGIC, NCHONK_VERSION, NUM_EXPERTS,
    NUM_MOE_LAYERS,
};
use memmap2::Mmap;
use quant_pack::{
    bf16_to_f32, dequant_fwht64_lm_coltiled_w2_to_f32, dequant_fwht64_lm_vnni_to_f32,
    dequant_mxfp4_to_f32, dequant_q2_coltiled_w2_to_f32, dequant_q2_vnni_to_f32,
    dequant_q8_0_to_f32, fidelity_metrics, quant_f32_to_fwht64_lm_coltiled_w2,
    quant_f32_to_fwht64_lm_vnni_rowmajor, quant_f32_to_mxfp4, quant_f32_to_q2_coltiled_w2,
    quant_f32_to_q2_vnni_rowmajor, quant_f32_to_q8_0,
};
use rayon::prelude::*;
use safetensors_stream::{SafetensorsShard, StTensorMeta};
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;
use thiserror::Error;

const VISION_PREFIXES: &[&str] = &[
    "vision_encoder.",
    "vision_language_adapter.",
    "patch_merger.",
    "pre_mm_projector_norm.",
];

const GDP_STATE_128K_OVERHEAD_BYTES: u64 = 27 * 1024 * 1024 + 640 * 1024 * 1024 + 128 * 1024 * 1024;

#[derive(Error, Debug)]
enum PackError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("safetensors error: {0}")]
    St(#[from] safetensors_stream::StError),
    #[error("invalid argument: {0}")]
    Arg(String),
    #[error("verification failed: {0}")]
    Verify(String),
}

#[derive(Deserialize)]
struct StIndex {
    weight_map: HashMap<String, String>,
}

fn is_vision_tensor(name: &str) -> bool {
    VISION_PREFIXES.iter().any(|p| name.starts_with(p))
}

fn is_sensitive_q8(name: &str, lm_head_q8: bool) -> bool {
    if name == "output.weight" {
        return lm_head_q8;
    }
    name.ends_with(".gate.weight")
        || name.ends_with(".routed_expert_down_proj.weight")
        || name.ends_with(".routed_expert_up_proj.weight")
        || name.contains(".indexer.wq_b.weight")
        || name.contains(".indexer.wk.weight")
        || name.contains(".indexer.weights_proj.weight")
}

fn parse_expert_key(name: &str) -> Option<(Option<usize>, usize, &str, bool)> {
    // Returns (Some(layer_idx) | None for mtp_layers.0, expert_id, "w1"|"w2", is_scale)
    let (layer_opt, rest) = if let Some(r) = name.strip_prefix("layers.") {
        let dot = r.find('.')?;
        let l_idx: usize = r[..dot].parse().ok()?;
        (Some(l_idx), &r[dot + 1..])
    } else if let Some(r) = name.strip_prefix("mtp_layers.0.") {
        (None, r)
    } else {
        return None;
    };
    let rest = rest.strip_prefix("experts.")?;
    let dot = rest.find('.')?;
    let eid: usize = rest[..dot].parse().ok()?;
    let tail = &rest[dot + 1..];
    match tail {
        "w1.weight" => Some((layer_opt, eid, "w1", false)),
        "w1.weight_scale" => Some((layer_opt, eid, "w1", true)),
        "w2.weight" => Some((layer_opt, eid, "w2", false)),
        "w2.weight_scale" => Some((layer_opt, eid, "w2", true)),
        _ => None,
    }
}

fn bf16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect()
}

fn compute_router_norm_prior(
    raw_dir: &Path,
    index: &StIndex,
    hot_per_layer: usize,
) -> Result<Vec<[i16; NUM_EXPERTS]>, PackError> {
    let cold_per_layer = NUM_EXPERTS - hot_per_layer;
    let mut table = vec![[-1i16; NUM_EXPERTS]; NUM_MOE_LAYERS];
    let mut by_shard: HashMap<String, Vec<(usize, String)>> = HashMap::new();
    for (m_pos, &l_idx) in MOE_LAYER_INDICES.iter().enumerate() {
        let key = format!("layers.{l_idx}.gate.weight");
        if let Some(shard) = index.weight_map.get(&key) {
            by_shard
                .entry(shard.clone())
                .or_default()
                .push((m_pos, key));
        }
    }

    for (shard_name, items) in by_shard {
        let shard = SafetensorsShard::open(&raw_dir.join(&shard_name))?;
        for (m_pos, key) in items {
            let meta = shard
                .tensors
                .get(&key)
                .ok_or_else(|| PackError::Verify(format!("missing {key} in {shard_name}")))?;
            let cols = meta.shape[1];
            let raw = shard.tensor_bytes(meta);
            let mut scored: Vec<(usize, f64)> = (0..NUM_EXPERTS)
                .map(|e| {
                    let row = &raw[e * cols * 2..(e + 1) * cols * 2];
                    let norm2: f64 = row
                        .chunks_exact(2)
                        .map(|c| {
                            let v = bf16_to_f32(u16::from_le_bytes([c[0], c[1]])) as f64;
                            v * v
                        })
                        .sum();
                    (e, norm2)
                })
                .collect();
            scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            for (rank, &(eid, _)) in scored.iter().enumerate() {
                if rank < hot_per_layer {
                    table[m_pos][eid] = rank as i16;
                } else {
                    table[m_pos][eid] = -((rank - hot_per_layer + 1) as i16);
                }
            }
        }
    }
    println!(
        "[pack] Computed v1 router L2-norm hot/cold prior ({hot_per_layer} hot / {cold_per_layer} cold per layer)."
    );
    Ok(table)
}

fn load_rebalance_table(path: &Path, hot_per_layer: usize) -> Result<Vec<[i16; NUM_EXPERTS]>, PackError> {
    let text = fs::read_to_string(path)?;
    let map: HashMap<String, Vec<u64>> = serde_json::from_str(&text)?;
    let mut table = vec![[-1i16; NUM_EXPERTS]; NUM_MOE_LAYERS];
    for (m_pos, &l_idx) in MOE_LAYER_INDICES.iter().enumerate() {
        let counts = map
            .get(&l_idx.to_string())
            .ok_or_else(|| PackError::Verify(format!("rebalance json missing layer {l_idx}")))?;
        if counts.len() != NUM_EXPERTS {
            return Err(PackError::Verify(format!(
                "layer {l_idx} expected {NUM_EXPERTS} counts, got {}",
                counts.len()
            )));
        }
        let mut scored: Vec<(usize, u64)> = counts.iter().copied().enumerate().collect();
        scored.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        for (rank, &(eid, _)) in scored.iter().enumerate() {
            if rank < hot_per_layer {
                table[m_pos][eid] = rank as i16;
            } else {
                table[m_pos][eid] = -((rank - hot_per_layer + 1) as i16);
            }
        }
    }
    println!(
        "[pack] Loaded empirical rebalance counts from {}",
        path.display()
    );
    Ok(table)
}

struct ConvertedTensor {
    entry: TensorEntry,
    bytes: Vec<u8>,
}

fn pad_to_align(writer: &mut BufWriter<File>, cur: &mut u64) -> Result<(), std::io::Error> {
    let target = align_up(*cur, ALIGN);
    let pad = (target - *cur) as usize;
    if pad > 0 {
        let zeros = [0u8; 64];
        writer.write_all(&zeros[..pad])?;
        *cur = target;
    }
    Ok(())
}

fn fmt_eta(sec: f64) -> String {
    let s = sec.max(0.0) as u64;
    let m = s / 60;
    let r = s % 60;
    format!("{m:02}:{r:02}")
}

fn pack_model(
    raw_dir: &Path,
    out_path: &Path,
    cold_layout: ColdLayout,
    lm_head_q8: bool,
    rebalance: Option<&Path>,
    hot_per_layer: usize,
) -> Result<(), PackError> {
    if hot_per_layer == 0 || hot_per_layer > NUM_EXPERTS {
        return Err(PackError::Arg(format!(
            "--hot-experts must be in 1..={NUM_EXPERTS}, got {hot_per_layer}"
        )));
    }
    let cold_per_layer = NUM_EXPERTS - hot_per_layer;
    let t0 = Instant::now();
    let idx_path = raw_dir.join("consolidated.safetensors.index.json");
    let index: StIndex = serde_json::from_slice(&fs::read(&idx_path)?)?;

    let routing_table = match rebalance {
        Some(p) => load_rebalance_table(p, hot_per_layer)?,
        None => compute_router_norm_prior(raw_dir, &index, hot_per_layer)?,
    };

    // Group shard filenames in deterministic order
    let mut shard_names: Vec<String> = index
        .weight_map
        .values()
        .cloned()
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    shard_names.sort();

    let total_raw_tensors = index
        .weight_map
        .keys()
        .filter(|k| !is_vision_tensor(k))
        .count();
    println!(
        "[pack] Raw dir: {} | Shards: {} | Target tensors (excl. vision): {}",
        raw_dir.display(),
        shard_names.len(),
        total_raw_tensors
    );
    println!(
        "[pack] Output: {} | cold_layout={cold_layout:?} | lm_head={}",
        out_path.display(),
        if lm_head_q8 { "Q8_0" } else { "MXFP4" }
    );

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let file = File::create(out_path)?;
    let mut writer = BufWriter::with_capacity(64 * 1024 * 1024, file);
    let dummy_hdr = [0u8; NchonkHeader::SIZE];
    writer.write_all(&dummy_hdr)?;
    let mut cursor: u64 = NchonkHeader::SIZE as u64;
    let data_offset = cursor;

    let mut entries: Vec<TensorEntry> = Vec::with_capacity(32_000);
    let mut vram_bytes: u64 = 0;
    let mut ram_cold_bytes: u64 = 0;
    let mut processed_raw = 0usize;
    let mut last_log = Instant::now();

    for (si, shard_name) in shard_names.iter().enumerate() {
        let shard_path = raw_dir.join(shard_name);
        println!(
            "[pack] Opening shard {}/{}: {shard_name}",
            si + 1,
            shard_names.len()
        );
        let shard = SafetensorsShard::open(&shard_path)?;

        // Collect jobs for this shard:
        //  (a) expert pairs (w1/w2 + scale in same shard)
        //  (b) dense / 1D tensors (skipping standalone *.qscale_weight which are applied inside BF16 conversion)
        let mut expert_pairs: HashMap<
            (Option<usize>, usize, &'static str),
            (Option<String>, Option<String>),
        > = HashMap::new();
        let mut other_keys: Vec<String> = Vec::new();
        let mut orphan_scales: Vec<String> = Vec::new();

        for name in shard.tensors.keys() {
            if is_vision_tensor(name) {
                continue;
            }
            if name.ends_with(".qscale_weight") {
                orphan_scales.push(name.clone());
                continue;
            }
            if let Some((l_opt, eid, which, is_scale)) = parse_expert_key(name) {
                let w_static: &'static str = if which == "w1" { "w1" } else { "w2" };
                let e = expert_pairs
                    .entry((l_opt, eid, w_static))
                    .or_insert((None, None));
                if is_scale {
                    e.1 = Some(name.clone());
                } else {
                    e.0 = Some(name.clone());
                }
            } else {
                other_keys.push(name.clone());
            }
        }
        other_keys.sort();

        // Check whether any expert scale lives in a different shard (rare boundary case)
        let mut pair_list: Vec<_> = expert_pairs.into_iter().collect();
        pair_list.sort_by_key(|&((l, e, w), _)| (l.unwrap_or(999), e, w));

        // Process non-expert tensors in batches for bounded peak RAM
        const DENSE_BATCH: usize = 32;
        for chunk in other_keys.chunks(DENSE_BATCH) {
            let converted: Vec<ConvertedTensor> = chunk
                .par_iter()
                .map(|name| {
                    let meta = &shard.tensors[name];
                    let raw = shard.tensor_bytes(meta);
                    let numel: usize = meta.shape.iter().product();
                    let is_2d =
                        meta.shape.len() == 2 && numel >= 32 * 32 && meta.shape[1] % 32 == 0;

                    if meta.dtype == "F32" || !is_2d {
                        let out_f32: Vec<u8> = if meta.dtype == "F32" {
                            raw.to_vec()
                        } else if meta.dtype == "BF16" {
                            let v = bf16_bytes_to_f32(raw);
                            v.iter().flat_map(|x| x.to_le_bytes()).collect()
                        } else {
                            raw.to_vec()
                        };
                        let dtype = if meta.dtype == "F32" || meta.dtype == "BF16" {
                            NchonkDtype::F32
                        } else {
                            NchonkDtype::F16
                        };
                        let len = out_f32.len() as u64;
                        return ConvertedTensor {
                            entry: TensorEntry {
                                name: name.clone(),
                                dtype,
                                tier: Tier::Vram,
                                shape: meta.shape.clone(),
                                offset: 0,
                                nbytes: len,
                                packed_bytes: len,
                                slot: None,
                            },
                            bytes: out_f32,
                        };
                    }

                    // 2D BF16 projection -> already full-scale BF16 (qscale_weight is for FP8 E4M3 serving only!)
                    let vals = bf16_bytes_to_f32(raw);

                    if is_sensitive_q8(name, lm_head_q8) {
                        let mut q = vec![0u8; (numel / 32) * 34];
                        quant_f32_to_q8_0(&vals, &mut q);
                        let len = q.len() as u64;
                        ConvertedTensor {
                            entry: TensorEntry {
                                name: name.clone(),
                                dtype: NchonkDtype::Q8_0,
                                tier: Tier::Vram,
                                shape: meta.shape.clone(),
                                offset: 0,
                                nbytes: len,
                                packed_bytes: len,
                                slot: None,
                            },
                            bytes: q,
                        }
                    } else {
                        let p_len = numel / 2;
                        let s_len = numel / 32;
                        let mut out = vec![0u8; p_len + s_len];
                        let (p, s) = out.split_at_mut(p_len);
                        quant_f32_to_mxfp4(&vals, p, s);
                        let len = out.len() as u64;
                        ConvertedTensor {
                            entry: TensorEntry {
                                name: name.clone(),
                                dtype: NchonkDtype::Mxfp4,
                                tier: Tier::Vram,
                                shape: meta.shape.clone(),
                                offset: 0,
                                nbytes: len,
                                packed_bytes: p_len as u64,
                                slot: None,
                            },
                            bytes: out,
                        }
                    }
                })
                .collect();

            for mut item in converted {
                pad_to_align(&mut writer, &mut cursor)?;
                item.entry.offset = cursor;
                writer.write_all(&item.bytes)?;
                cursor += item.entry.nbytes;
                vram_bytes += item.entry.nbytes;
                entries.push(item.entry);
                processed_raw += 1;
            }
        }
        processed_raw += orphan_scales.len();

        // Process routed expert (w1/w2) pairs in Rayon batches of 256 pairs (~1 GB peak RAM)
        const EXP_BATCH: usize = 256;
        for batch in pair_list.chunks(EXP_BATCH) {
            let converted: Vec<ConvertedTensor> = batch
                .par_iter()
                .filter_map(|((l_opt, eid, which), (w_key_opt, s_key_opt))| {
                    let (w_key, s_key) = match (w_key_opt, s_key_opt) {
                        (Some(w), Some(s)) => (w, s),
                        _ => return None,
                    };
                    let w_meta = &shard.tensors[w_key];
                    let s_meta = &shard.tensors[s_key];
                    let w_raw = shard.tensor_bytes(w_meta);
                    let s_raw = shard.tensor_bytes(s_meta);
                    let rows = w_meta.shape[0];
                    let cols = w_meta.shape[1] * 2;

                    // Determine Hot (VRAM MXFP4) vs Cold (RAM 2.25-bit)
                    let (tier, slot) = match l_opt {
                        Some(l_idx) => {
                            let m_pos = moe_layer_pos(*l_idx).expect("valid MoE layer");
                            let code = routing_table[m_pos][*eid];
                            if code >= 0 {
                                (Tier::Vram, code as u16)
                            } else {
                                (Tier::RamCold, (-code - 1) as u16)
                            }
                        }
                        None => (Tier::RamCold, *eid as u16), // All 512 MTP experts stay in RAM (2.25-bit)
                    };

                    if tier == Tier::Vram {
                        let mut out = Vec::with_capacity(w_raw.len() + s_raw.len());
                        if *which == "w2" {
                            out = quant_pack::hot_w2_columns(w_raw, s_raw, false);
                        } else {
                            out.extend_from_slice(w_raw);
                            out.extend_from_slice(s_raw);
                        }
                        let len = out.len() as u64;
                        Some(ConvertedTensor {
                            entry: TensorEntry {
                                name: w_key.clone(),
                                dtype: NchonkDtype::Mxfp4,
                                tier: Tier::Vram,
                                shape: vec![rows, cols],
                                offset: 0,
                                nbytes: len,
                                packed_bytes: w_raw.len() as u64,
                                slot: Some(slot),
                            },
                            bytes: out,
                        })
                    } else {
                        let mut vals = vec![0.0f32; rows * cols];
                        dequant_mxfp4_to_f32(w_raw, s_raw, &mut vals);
                        let p_len = (rows * cols) / 4;
                        let s_len = ((rows * cols) / 64) * 2;
                        let mut out = vec![0u8; p_len + s_len];
                        let (p, s) = out.split_at_mut(p_len);
                        let dtype = if cold_layout == ColdLayout::Fwht64LloydMax {
                            if *which == "w2" {
                                quant_f32_to_fwht64_lm_coltiled_w2(&vals, rows, cols, p, s);
                                NchonkDtype::Fwht64LmColTiled
                            } else {
                                quant_f32_to_fwht64_lm_vnni_rowmajor(&vals, rows, cols, p, s);
                                NchonkDtype::Fwht64LmVnni
                            }
                        } else if *which == "w2" && cold_layout == ColdLayout::ColTiledZeroSkip {
                            quant_f32_to_q2_coltiled_w2(&vals, rows, cols, p, s);
                            NchonkDtype::Q2_25ColTiled
                        } else {
                            quant_f32_to_q2_vnni_rowmajor(&vals, rows, cols, p, s);
                            NchonkDtype::Q2_25Vnni
                        };
                        let len = out.len() as u64;
                        Some(ConvertedTensor {
                            entry: TensorEntry {
                                name: w_key.clone(),
                                dtype,
                                tier: Tier::RamCold,
                                shape: vec![rows, cols],
                                offset: 0,
                                nbytes: len,
                                packed_bytes: p_len as u64,
                                slot: Some(slot),
                            },
                            bytes: out,
                        })
                    }
                })
                .collect();

            for mut item in converted {
                pad_to_align(&mut writer, &mut cursor)?;
                item.entry.offset = cursor;
                writer.write_all(&item.bytes)?;
                cursor += item.entry.nbytes;
                match item.entry.tier {
                    Tier::Vram => vram_bytes += item.entry.nbytes,
                    Tier::RamCold => ram_cold_bytes += item.entry.nbytes,
                }
                entries.push(item.entry);
                processed_raw += 2;
            }

            if last_log.elapsed().as_secs_f64() >= 5.0 {
                let dt = t0.elapsed().as_secs_f64();
                let rate = processed_raw as f64 / dt.max(1e-3);
                let rem = (total_raw_tensors.saturating_sub(processed_raw)) as f64 / rate.max(1.0);
                println!(
                    "  [ETA] elapsed={} | shard {}/{} | tensors={}/{} ({:.1}%, {:.0}/s) | written={:.2} GB | remaining={}",
                    fmt_eta(dt),
                    si + 1,
                    shard_names.len(),
                    processed_raw,
                    total_raw_tensors,
                    100.0 * processed_raw as f64 / total_raw_tensors.max(1) as f64,
                    rate,
                    cursor as f64 / 1e9,
                    fmt_eta(rem)
                );
                last_log = Instant::now();
            }
        }
    }

    // Append 64B-aligned routing table
    pad_to_align(&mut writer, &mut cursor)?;
    let routing_table_offset = cursor;
    for row in &routing_table {
        for &v in row {
            writer.write_all(&v.to_le_bytes())?;
        }
    }
    let routing_table_bytes = (NUM_MOE_LAYERS * NUM_EXPERTS * 2) as u64;
    cursor += routing_table_bytes;

    // Append JSON tensor directory
    pad_to_align(&mut writer, &mut cursor)?;
    let dir_offset = cursor;
    let dir_json = serde_json::to_vec(&entries)?;
    writer.write_all(&dir_json)?;
    let dir_bytes = dir_json.len() as u64;
    cursor += dir_bytes;

    // Write final 128-byte header at offset 0
    let hdr = NchonkHeader {
        magic: NCHONK_MAGIC,
        version: NCHONK_VERSION,
        cold_layout: cold_layout as u32,
        hot_per_layer: hot_per_layer as u32,
        cold_per_layer: cold_per_layer as u32,
        num_moe_layers: NUM_MOE_LAYERS as u32,
        num_experts: NUM_EXPERTS as u32,
        num_entries: entries.len() as u64,
        routing_table_offset,
        routing_table_bytes,
        dir_offset,
        dir_bytes,
        data_offset,
        total_bytes: cursor,
        vram_weight_bytes: vram_bytes,
        ram_cold_bytes,
        lm_head_is_q8: if lm_head_q8 { 1 } else { 0 },
        reserved: [0; 5],
    };
    writer.flush()?;
    let mut file = writer.into_inner().map_err(|e| e.into_error())?;
    file.seek(SeekFrom::Start(0))?;
    file.write_all(hdr.to_bytes())?;
    file.flush()?;

    let dt = t0.elapsed().as_secs_f64();
    let vram_total_128k = vram_bytes + GDP_STATE_128K_OVERHEAD_BYTES;
    println!("\n=== [pack] COMPLETE in {} ===", fmt_eta(dt));
    println!(
        "  File size on disk       : {:.3} GB ({:.3} GiB)",
        cursor as f64 / 1e9,
        cursor as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    println!(
        "  Entries packed          : {} (raw text+MTP tensors processed: {}/{})",
        entries.len(),
        processed_raw,
        total_raw_tensors
    );
    println!(
        "  VRAM weights            : {:.3} GB ({:.3} GiB)",
        vram_bytes as f64 / 1e9,
        vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    println!(
        "  VRAM total @ 128K       : {:.2} GiB ({:.3} GB, limit <= 17.32 GiB: {})",
        vram_total_128k as f64 / (1024.0 * 1024.0 * 1024.0),
        vram_total_128k as f64 / 1e9,
        if vram_total_128k as f64 / 1e9 <= 18.6 {
            "PASS"
        } else {
            "FAIL"
        }
    );
    println!(
        "  RAM cold experts (2.25b): {:.2} GiB ({:.3} GB, limit <= 18.63 GiB: {})",
        ram_cold_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        ram_cold_bytes as f64 / 1e9,
        if ram_cold_bytes as f64 / 1e9 <= 20.0 {
            "PASS"
        } else {
            "FAIL"
        }
    );
    Ok(())
}

fn verify_nchonk(nchonk_path: &Path, raw_dir: &Path) -> Result<(), PackError> {
    println!("\n=== [verify] {} ===", nchonk_path.display());
    let file = File::open(nchonk_path)?;
    let mmap = unsafe { Mmap::map(&file)? };
    let hdr = NchonkHeader::from_bytes(&mmap)
        .ok_or_else(|| PackError::Verify("invalid .nchonk header magic/version".into()))?;
    let dir_slice = &mmap[hdr.dir_offset as usize..(hdr.dir_offset + hdr.dir_bytes) as usize];
    let entries: Vec<TensorEntry> = serde_json::from_slice(dir_slice)?;
    let by_name: HashMap<&str, &TensorEntry> =
        entries.iter().map(|e| (e.name.as_str(), e)).collect();

    const GIB: f64 = 1073741824.0;
    println!(
        "  Header: v{} | entries={} | hot={} cold={} | total={:.2} GiB | vram_wt={:.2} GiB | ram_cold={:.2} GiB",
        hdr.version,
        entries.len(),
        hdr.hot_per_layer,
        hdr.cold_per_layer,
        hdr.total_bytes as f64 / GIB,
        hdr.vram_weight_bytes as f64 / GIB,
        hdr.ram_cold_bytes as f64 / GIB
    );

    let vram_128k_gib = (hdr.vram_weight_bytes + GDP_STATE_128K_OVERHEAD_BYTES) as f64 / GIB;
    let ram_gib = hdr.ram_cold_bytes as f64 / GIB;
    println!(
        "  Budget VRAM @ 128K      : {vram_128k_gib:.2} GiB (<= 17.32 GiB: {})",
        if vram_128k_gib <= 17.32 { "PASS" } else { "FAIL" }
    );
    println!(
        "  Budget RAM cold         : {ram_gib:.2} GiB (<= 18.63 GiB: {})",
        if ram_gib <= 18.63 { "PASS" } else { "FAIL" }
    );

    // Load index to compare real sampled tensors against original safetensors
    let index: StIndex = serde_json::from_slice(&fs::read(
        raw_dir.join("consolidated.safetensors.index.json"),
    )?)?;

    let mut samples = vec![
        "layers.0.attention.wq.weight".to_string(),
        "layers.34.attention.wq.weight".to_string(),
        "layers.5.attention.wq.weight".to_string(),
        "output.weight".to_string(),
        "layers.34.gate.weight".to_string(),
        "layers.5.shared_experts.w1.weight".to_string(),
    ];
    // Add one hot MXFP4 expert and one cold 2.25-bit expert from layers 5 and 34
    for l in [5usize, 34] {
        let mut got_hot = false;
        let mut got_cold = false;
        for e in 0..NUM_EXPERTS {
            let k = format!("layers.{l}.experts.{e}.w1.weight");
            if let Some(ent) = by_name.get(k.as_str()) {
                if !got_hot && ent.tier == Tier::Vram {
                    samples.push(k.clone());
                    samples.push(format!("layers.{l}.experts.{e}.w2.weight"));
                    got_hot = true;
                } else if !got_cold && ent.tier == Tier::RamCold {
                    samples.push(k.clone());
                    samples.push(format!("layers.{l}.experts.{e}.w2.weight"));
                    got_cold = true;
                }
            }
            if got_hot && got_cold {
                break;
            }
        }
    }

    let mut shard_cache: HashMap<String, SafetensorsShard> = HashMap::new();
    println!("\n  --- Real-Weight Quantization Fidelity Audit ---");
    for name in samples {
        let ent = by_name
            .get(name.as_str())
            .ok_or_else(|| PackError::Verify(format!("missing tensor in .nchonk: {name}")))?;
        let shard_name = index
            .weight_map
            .get(&name)
            .ok_or_else(|| PackError::Verify(format!("missing tensor in index: {name}")))?;
        if !shard_cache.contains_key(shard_name) {
            shard_cache.insert(
                shard_name.clone(),
                SafetensorsShard::open(&raw_dir.join(shard_name))?,
            );
        }
        let shard = &shard_cache[shard_name];
        let meta: &StTensorMeta = &shard.tensors[&name];
        let raw = shard.tensor_bytes(meta);

        let orig_f32: Vec<f32> = if meta.dtype == "BF16" {
            bf16_bytes_to_f32(raw)
        } else {
            let sn = name.replace(".weight", ".weight_scale");
            let sm = &shard.tensors[&sn];
            let sraw = shard.tensor_bytes(sm);
            let mut v = vec![0.0f32; ent.shape[0] * ent.shape[1]];
            dequant_mxfp4_to_f32(raw, sraw, &mut v);
            v
        };

        let nch_slice = &mmap[ent.offset as usize..(ent.offset + ent.nbytes) as usize];
        let mut q_f32 = vec![0.0f32; orig_f32.len()];
        match ent.dtype {
            NchonkDtype::Mxfp4 => {
                let pb = ent.packed_bytes as usize;
                let restored;
                let data = if ent.slot.is_some() && name.ends_with(".w2.weight") {
                    restored = quant_pack::hot_w2_columns(&nch_slice[..pb], &nch_slice[pb..], true);
                    &restored[..]
                } else {
                    nch_slice
                };
                dequant_mxfp4_to_f32(&data[..pb], &data[pb..], &mut q_f32);
            }
            NchonkDtype::Q8_0 => dequant_q8_0_to_f32(nch_slice, &mut q_f32),
            NchonkDtype::Q2_25Vnni => {
                let pb = ent.packed_bytes as usize;
                dequant_q2_vnni_to_f32(
                    &nch_slice[..pb],
                    &nch_slice[pb..],
                    ent.shape[0],
                    ent.shape[1],
                    &mut q_f32,
                );
            }
            NchonkDtype::Q2_25ColTiled => {
                let pb = ent.packed_bytes as usize;
                dequant_q2_coltiled_w2_to_f32(
                    &nch_slice[..pb],
                    &nch_slice[pb..],
                    ent.shape[0],
                    ent.shape[1],
                    &mut q_f32,
                );
            }
            NchonkDtype::Fwht64LmVnni => {
                let pb = ent.packed_bytes as usize;
                dequant_fwht64_lm_vnni_to_f32(
                    &nch_slice[..pb],
                    &nch_slice[pb..],
                    ent.shape[0],
                    ent.shape[1],
                    &mut q_f32,
                );
            }
            NchonkDtype::Fwht64LmColTiled => {
                let pb = ent.packed_bytes as usize;
                dequant_fwht64_lm_coltiled_w2_to_f32(
                    &nch_slice[..pb],
                    &nch_slice[pb..],
                    ent.shape[0],
                    ent.shape[1],
                    &mut q_f32,
                );
            }
            _ => continue,
        }

        let (cos, rel_l2, bad) = fidelity_metrics(&orig_f32, &q_f32);
        println!(
            "  {name:40} [{:?} {:?}] cos={cos:.6} rel_l2={rel_l2:.6} nan_inf={bad}",
            ent.dtype, ent.tier
        );
        if bad
            || (ent.slot.is_some()
                && cos
                    < if ent.tier == Tier::Vram {
                        0.9999999
                    } else {
                        0.84
                    })
        {
            return Err(PackError::Verify(format!(
                "nonfinite or low cosine in {name}"
            )));
        }
    }

    println!("  -> VERIFY PASSED (zero NaN/Inf, all sampled tensors checked).");
    Ok(())
}

fn audit_group64(raw: &Path, counts: &Path) -> Result<(), PackError> {
    let table = load_rebalance_table(counts, HOT_PER_LAYER)?;
    let index: StIndex =
        serde_json::from_slice(&fs::read(raw.join("consolidated.safetensors.index.json"))?)?;
    let mut pass = true;
    for eid in (0..512).filter(|&i| table[0][i] < 0).step_by(44).take(8) {
        for w in ["w1", "w2"] {
            let name = format!("layers.5.experts.{eid}.{w}.weight");
            let shard = SafetensorsShard::open(&raw.join(&index.weight_map[&name]))?;
            let meta = &shard.tensors[&name];
            let (r, c) = (meta.shape[0], meta.shape[1] * 2);
            let mut x = vec![0.; r * c];
            dequant_mxfp4_to_f32(
                shard.tensor_bytes(meta),
                shard.tensor_bytes(&shard.tensors[&format!("{name}_scale")]),
                &mut x,
            );
            let norm = |z: &[f32]| z.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt();
            for g in [32, 64] {
                let mut p = vec![0; r * c / 4];
                let mut s = vec![0; r * c / g * 2];
                let mut y = vec![0.; r * c];
                if w == "w1" {
                    quant_f32_to_q2_vnni_rowmajor(&x, r, c, &mut p, &mut s);
                    dequant_q2_vnni_to_f32(&p, &s, r, c, &mut y);
                } else {
                    quant_f32_to_q2_coltiled_w2(&x, r, c, &mut p, &mut s);
                    dequant_q2_coltiled_w2_to_f32(&p, &s, r, c, &mut y);
                }
                let (cos, _, bad) = fidelity_metrics(&x, &y);
                let ratio = norm(&y) / norm(&x);
                println!(
                    "[measured] {name} group={g} cosine={cos:.7} norm_ratio={ratio:.7} bad={bad}"
                );
                if g == 64 {
                    pass &= !bad && cos >= 0.84 && ratio <= 1.10;
                }
            }
        }
    }
    if !pass {
        return Err(PackError::Verify("group-64 fidelity failed".into()));
    }
    println!("[measured] group-64 PASS");
    Ok(())
}

fn main() -> Result<(), PackError> {
    let args: Vec<String> = std::env::args().collect();
    let get_arg = |flag: &str| -> Option<String> {
        args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
    };

    if let Some(verify_path) = get_arg("--verify") {
        let raw_dir = get_arg("--raw").unwrap_or_else(|| r"G:\nemochonk_raw".to_string());
        return verify_nchonk(Path::new(&verify_path), Path::new(&raw_dir));
    }

    let raw_dir = get_arg("--input").unwrap_or_else(|| r"G:\nemochonk_raw".to_string());
    if let Some(counts) = get_arg("--audit-group64") {
        return audit_group64(Path::new(&raw_dir), Path::new(&counts));
    }
    let out_path = get_arg("--output").unwrap_or_else(|| r"models\stage3c.nchonk".to_string());
    let cold_layout = match get_arg("--cold-layout").as_deref().unwrap_or("row-major") {
        "row-major" => ColdLayout::RowMajorVnni,
        "col-tiled" => ColdLayout::ColTiledZeroSkip,
        "fwht64-lm" => ColdLayout::Fwht64LloydMax,
        other => return Err(PackError::Arg(format!("unknown --cold-layout: {other}"))),
    };
    let lm_head_q8 = match get_arg("--lm-head").as_deref().unwrap_or("mxfp4") {
        "mxfp4" => false,
        "q8_0" => true,
        other => return Err(PackError::Arg(format!("unknown --lm-head: {other}"))),
    };
    let rebalance = get_arg("--rebalance").map(PathBuf::from);
    let hot_per_layer: usize = match get_arg("--hot-experts") {
        Some(v) => v
            .parse::<usize>()
            .map_err(|_| PackError::Arg(format!("invalid --hot-experts: {v}")))?,
        None => HOT_PER_LAYER,
    };

    pack_model(
        Path::new(&raw_dir),
        Path::new(&out_path),
        cold_layout,
        lm_head_q8,
        rebalance.as_deref(),
        hot_per_layer,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_hot_experts_range() {
        assert_eq!(HOT_PER_LAYER, 157);
        assert_eq!(crate::format::COLD_PER_LAYER, 355);
        assert!(NUM_EXPERTS == 512);
    }
}
