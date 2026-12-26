use crate::ffi::{DeviceBuf, EngineError, HipStream, NUM_EXPERTS, NUM_MOE_LAYERS};
use memmap2::MmapOptions;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::time::Instant;

pub const NCHONK_MAGIC: [u8; 8] = *b"NCHONK01";
pub const MOE_LAYER_INDICES: [usize; NUM_MOE_LAYERS] = [
    5, 7, 9, 12, 14, 16, 18, 21, 23, 25, 27, 30, 32, 34, 36, 39, 41, 43, 45, 48, 50, 52, 54, 57,
    59, 61, 64, 66,
];

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NchonkHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub cold_layout: u32,
    pub hot_per_layer: u32,
    pub cold_per_layer: u32,
    pub num_moe_layers: u32,
    pub num_experts: u32,
    pub num_entries: u64,
    pub routing_table_offset: u64,
    pub routing_table_bytes: u64,
    pub dir_offset: u64,
    pub dir_bytes: u64,
    pub data_offset: u64,
    pub total_bytes: u64,
    pub vram_weight_bytes: u64,
    pub ram_cold_bytes: u64,
    pub lm_head_is_q8: u32,
    pub reserved: [u32; 5],
}

impl NchonkHeader {
    pub fn cold_stride(&self) -> usize {
        786432 + if self.version == 1 { 196608 } else { 98304 }
    }
    pub fn cold_bank_bytes(&self) -> usize {
        NUM_MOE_LAYERS * self.cold_per_layer as usize * 2 * self.cold_stride()
    }
    pub const SIZE: usize = std::mem::size_of::<Self>();
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < Self::SIZE {
            return None;
        }
        let mut h = std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), h.as_mut_ptr() as *mut u8, Self::SIZE);
            let h = h.assume_init();
            if h.magic != NCHONK_MAGIC || !matches!(h.version, 1 | 2 | 3)
                || (h.version==3 && (h.hot_per_layer!=208 || h.cold_per_layer!=304 || h.cold_layout!=2 || h.reserved[0]!=0x43330801)) {
                return None;
            }
            Some(h)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, serde::Serialize)]
pub enum NchonkDtype {
    Cptc3L8,
    F32,
    F16,
    Q8_0,
    Mxfp4,
    Q2_25Vnni,
    Q2_25ColTiled,
    Fwht64LmVnni,
    Fwht64LmColTiled,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, serde::Serialize)]
pub enum Tier {
    Vram,
    RamCold,
}

#[derive(Clone, Debug, Deserialize, serde::Serialize)]
pub struct TensorEntry {
    pub name: String,
    pub dtype: NchonkDtype,
    pub tier: Tier,
    pub shape: Vec<usize>,
    pub offset: u64,
    pub nbytes: u64,
    pub packed_bytes: u64,
    pub slot: Option<u16>,
}

#[derive(Clone, Copy, Debug)]
pub struct GpuTensor {
    pub ptr: *const u8,
    pub packed_bytes: usize,
    pub dtype: NchonkDtype,
    pub rows: usize,
    pub cols: usize,
}
unsafe impl Send for GpuTensor {}
unsafe impl Sync for GpuTensor {}

impl GpuTensor {
    pub fn scale_ptr(&self) -> *const u8 {
        unsafe { self.ptr.add(self.packed_bytes) }
    }
    pub fn as_f32(&self) -> *const f32 {
        self.ptr as *const f32
    }
}

pub struct HotExpertBankGpu {
    pub w1p: DeviceBuf,
    pub w1s: DeviceBuf,
    pub w2p: DeviceBuf,
    pub w2s: DeviceBuf,
}

#[derive(Clone, Copy)]
pub struct ColdExpertPtrs {
    pub w1p: *const u8,
    pub w1s: *const u8,
    pub w2p: *const u8,
    pub w2s: *const u8,
}
unsafe impl Send for ColdExpertPtrs {}
unsafe impl Sync for ColdExpertPtrs {}

impl Default for ColdExpertPtrs {
    fn default() -> Self {
        Self {
            w1p: std::ptr::null(),
            w1s: std::ptr::null(),
            w2p: std::ptr::null(),
            w2s: std::ptr::null(),
        }
    }
}

// Own a single 64 B aligned, anonymous allocation. Allocate it before the
// WDDM weight uploads so Windows can grant the large commit in one request.
pub struct ColdBank {
    ptr: std::ptr::NonNull<u8>,
    layout: std::alloc::Layout,
}
impl ColdBank {
    fn new(size: usize) -> Result<Self, EngineError> {
        if size == 0 {
            return Err(EngineError::Invalid("empty cold bank".into()));
        }
        let layout = std::alloc::Layout::from_size_align(size, 4096)
            .map_err(|_| EngineError::Invalid("invalid cold bank size".into()))?;
        let ptr = std::ptr::NonNull::new(unsafe { std::alloc::alloc_zeroed(layout) }).ok_or_else(
            || EngineError::Invalid(format!("failed to commit {size} bytes for cold bank")),
        )?;
        Ok(Self { ptr, layout })
    }
}
impl std::ops::Deref for ColdBank {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.layout.size()) }
    }
}
impl std::ops::DerefMut for ColdBank {
    fn deref_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.layout.size()) }
    }
}
impl Drop for ColdBank {
    fn drop(&mut self) {
        unsafe {
            std::alloc::dealloc(self.ptr.as_ptr(), self.layout);
        }
    }
}

#[cfg(windows)]
fn try_lock_bank(bank: &mut ColdBank) -> std::io::Result<()> {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn SetProcessWorkingSetSizeEx(h: isize, min: usize, max: usize, flags: u32) -> i32;
        fn VirtualLock(ptr: *mut u8, len: usize) -> i32;
    }
    // No hard minimum or persistent system settings. Windows drops the lock
    // when the private mapping is released.
    let min = bank.len() + 256 * 1024 * 1024;
    unsafe {
        if SetProcessWorkingSetSizeEx(GetCurrentProcess(), min, min + 1024 * 1024 * 1024, 0) == 0
            || VirtualLock(bank.as_mut_ptr(), bank.len()) == 0
        {
            return Err(std::io::Error::last_os_error());
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn try_lock_bank(bank: &mut ColdBank) -> std::io::Result<()> {
    extern "C" {
        fn mlock(addr: *const u8, len: usize) -> i32;
    }
    let rc = unsafe { mlock(bank.as_mut_ptr(), bank.len()) };
    if rc != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

pub struct NchonkWeights {
    pub header: NchonkHeader,
    pub cold_bank: ColdBank,
    pub _dense_vram: Vec<DeviceBuf>,
    pub dense: HashMap<String, GpuTensor>,
    pub hot_banks: Vec<HotExpertBankGpu>,
    pub expert_to_slot_gpu: Vec<DeviceBuf>,
    pub expert_to_slot_host: Vec<[i16; NUM_EXPERTS]>,
    pub cold_ptrs: Vec<Vec<ColdExpertPtrs>>,
    pub load_secs: f64,
}

pub(crate) fn parse_layer_expert(name: &str) -> Option<(usize, usize, &str)> {
    let r = name.strip_prefix("layers.")?;
    let dot = r.find('.')?;
    let l_idx: usize = r[..dot].parse().ok()?;
    let m_pos = MOE_LAYER_INDICES.iter().position(|&x| x == l_idx)?;
    let r = r[dot + 1..].strip_prefix("experts.")?;
    let dot2 = r.find('.')?;
    let eid: usize = r[..dot2].parse().ok()?;
    let tail = &r[dot2 + 1..];
    match tail {
        "w1.weight" => Some((m_pos, eid, "w1")),
        "w2.weight" => Some((m_pos, eid, "w2")),
        _ => None,
    }
}

impl NchonkWeights {
    pub fn load(path: &Path, stream: &HipStream) -> Result<Self, EngineError> {
        let t0 = Instant::now();
        let mut file = File::open(path)?;
        let mut hdr = [0; NchonkHeader::SIZE];
        file.read_exact(&mut hdr)?;
        let header = NchonkHeader::from_bytes(&hdr)
            .ok_or_else(|| EngineError::Invalid("bad .nchonk magic/version".into()))?;
        let hot_per_layer = header.hot_per_layer as usize;
        let col_tiled = matches!(header.cold_layout, 1 | 2);
        let cold_layout_name = match header.cold_layout {
            1 => "col-tiled",
            2 => "fwht64-lm",
            _ => "row-major",
        };
        const GIB: f64 = 1073741824.0;
        println!(
            "[load] Opening {} ({:.2} GiB, hot={hot_per_layer}/L, cold={}/L, cold_layout={cold_layout_name}, lm_head={})",
            path.display(),
            header.total_bytes as f64 / GIB,
            header.cold_per_layer,
            if header.lm_head_is_q8 != 0 { "Q8_0" } else { "MXFP4" },
        );
        let _ = col_tiled;

        if header.num_moe_layers as usize != NUM_MOE_LAYERS
            || header.num_experts as usize != NUM_EXPERTS
            || header.hot_per_layer as usize + header.cold_per_layer as usize != NUM_EXPERTS
        {
            return Err(EngineError::Invalid("unexpected expert counts".into()));
        }
        if let Ok((free_vram, total_vram)) = crate::ffi::mem_get_info() {
            let needed = header.vram_weight_bytes.saturating_add(700_000_000);
            println!(
                "[load] VRAM free={:.2} GiB / total={:.2} GiB (budget~{:.2} GiB{})",
                free_vram as f64 / GIB,
                total_vram as f64 / GIB,
                needed as f64 / GIB,
                if total_vram >= 60_000_000_000 {
                    ", unified/high-VRAM class detected"
                } else {
                    ""
                }
            );
            if free_vram < header.vram_weight_bytes {
                return Err(EngineError::Invalid(format!(
                    "insufficient free VRAM: need {:.2} GiB for weights, only {:.2} GiB free",
                    header.vram_weight_bytes as f64 / GIB,
                    free_vram as f64 / GIB
                )));
            }
        }
        let stride = header.cold_stride();
        let bank_size = header.cold_bank_bytes();
        let mut cold_bank = ColdBank::new(bank_size)?;
        println!("[load] committed {bank_size} bytes for cold weights");
        let mut read_section = |off: u64, size: u64| -> Result<Vec<u8>, EngineError> {
            file.seek(SeekFrom::Start(off))?;
            let mut data = vec![0; size as usize];
            file.read_exact(&mut data)?;
            Ok(data)
        };
        let mut entries: Vec<TensorEntry> =
            serde_json::from_slice(&read_section(header.dir_offset, header.dir_bytes)?)?;
        entries.sort_by_key(|e| e.offset);
        let rt_slice = read_section(header.routing_table_offset, header.routing_table_bytes)?;
        if header.version==3 {
            crate::pack3::validate(&header,&entries,&rt_slice,file.metadata()?.len())?;
        }
        let mut expert_to_slot_host = vec![[0i16; NUM_EXPERTS]; NUM_MOE_LAYERS];
        let mut expert_to_slot_gpu = Vec::with_capacity(NUM_MOE_LAYERS);
        for m in 0..NUM_MOE_LAYERS {
            for e in 0..NUM_EXPERTS {
                let off = (m * NUM_EXPERTS + e) * 2;
                expert_to_slot_host[m][e] = i16::from_le_bytes([rt_slice[off], rt_slice[off + 1]]);
            }
            let mut db = DeviceBuf::alloc(NUM_EXPERTS * 2)?;
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    expert_to_slot_host[m].as_ptr() as *const u8,
                    NUM_EXPERTS * 2,
                )
            };
            db.copy_h2d(bytes)?;
            expert_to_slot_gpu.push(db);
        }

        // Isolate the large, rarely read embedding table. Keep the remaining
        // device allocations small enough to page independently under WDDM.
        let mut dense: Vec<_> = entries
            .iter()
            .filter(|e| e.tier == Tier::Vram && e.slot.is_none() && !e.name.starts_with("mtp_"))
            .collect();
        dense.sort_by_key(|e| e.name != "tok_embeddings.weight");
        let mut dense_vram = Vec::new();
        let mut dense_map: HashMap<String, GpuTensor> = HashMap::new();
        let mut dense_total = 0usize;
        let mut start = 0;
        while start < dense.len() {
            let mut end = start;
            let mut size = 0usize;
            while end < dense.len() {
                let next = ((size + 63) & !63) + dense[end].nbytes as usize;
                if end != start && next > 128 * 1024 * 1024 {
                    break;
                }
                size = next;
                end += 1;
            }
            let mut slab = DeviceBuf::alloc(size)?;
            dense_total += size;
            let mut off = 0usize;
            for e in &dense[start..end] {
                off = (off + 63) & !63;
                let src = unsafe {
                    MmapOptions::new()
                        .offset(e.offset)
                        .len(e.nbytes as usize)
                        .map(&file)?
                };
                slab.copy_h2d_at(off, &src, stream)?;
                stream.sync()?;
                dense_map.insert(
                    e.name.clone(),
                    GpuTensor {
                        ptr: unsafe { slab.as_ptr().add(off) },
                        packed_bytes: e.packed_bytes as usize,
                        dtype: e.dtype,
                        rows: *e.shape.first().unwrap_or(&1),
                        cols: *e.shape.get(1).unwrap_or(&1),
                    },
                );
                off += e.nbytes as usize;
            }
            dense_vram.push(slab);
            start = end;
        }
        println!(
            "[load] dense slabs={} bytes={dense_total}",
            dense_vram.len()
        );

        // Allocate hot expert VRAM banks per MoE layer
        let w1p_stride = if header.version==3 {1179648} else {4096usize * (768 / 2)};
        let w1s_stride = 4096usize * (768 / 32);
        let w2p_stride = w1p_stride;
        let w2s_stride = 768usize * (4096 / 32);
        println!(
            "[load] Allocating 28 hot-expert VRAM banks ({} hot/L = {:.2} GiB)",
            hot_per_layer,
            (NUM_MOE_LAYERS * hot_per_layer * (w1p_stride + w1s_stride + w2p_stride + w2s_stride))
                as f64
                / GIB
        );
        let mut hot_banks = Vec::with_capacity(NUM_MOE_LAYERS);
        for _ in 0..NUM_MOE_LAYERS {
            hot_banks.push(HotExpertBankGpu {
                w1p: DeviceBuf::alloc(hot_per_layer * w1p_stride)?,
                w1s: DeviceBuf::alloc(hot_per_layer * w1s_stride)?,
                w2p: DeviceBuf::alloc(hot_per_layer * w2p_stride)?,
                w2s: DeviceBuf::alloc(hot_per_layer * w2s_stride)?,
            });
        }

        let mut cold_ptrs = vec![vec![ColdExpertPtrs::default(); NUM_EXPERTS]; NUM_MOE_LAYERS];
        let mut last_log = Instant::now();
        let mut uploaded_bytes = dense_total as u64;
        let mut hot_count_done = 0usize;
        let total_hot_tensors = NUM_MOE_LAYERS * hot_per_layer * 2;

        let mut staging = vec![0u8; 64 * 1024 * 1024];
        let mut filled = 0;
        for e in &entries {
            let Some((m_pos, _, which)) = parse_layer_expert(&e.name) else {
                continue;
            };
            if e.tier == Tier::Vram {
                let len = e.nbytes as usize;
                if filled + len > staging.len() {
                    stream.sync()?;
                    filled = 0;
                }
                let src = &mut staging[filled..filled + len];
                file.seek(SeekFrom::Start(e.offset))?;
                file.read_exact(src)?;
                filled += len;
                let slot = e.slot.unwrap_or(0) as usize;
                let pb = e.packed_bytes as usize;
                let hb = &mut hot_banks[m_pos];
                if which == "w1" {
                    hb.w1p.copy_h2d_at(slot * w1p_stride, &src[..pb], stream)?;
                    hb.w1s.copy_h2d_at(slot * w1s_stride, &src[pb..], stream)?;
                } else {
                    hb.w2p.copy_h2d_at(slot * w2p_stride, &src[..pb], stream)?;
                    hb.w2s.copy_h2d_at(slot * w2s_stride, &src[pb..], stream)?;
                }
                uploaded_bytes += e.nbytes;
                hot_count_done += 1;
                if last_log.elapsed().as_secs_f64() >= 3.0 {
                    stream.sync()?;
                    let dt = t0.elapsed().as_secs_f64();
                    let gbs = uploaded_bytes as f64 / GIB / dt.max(1e-3);
                    let pct = 100.0 * hot_count_done as f64 / total_hot_tensors.max(1) as f64;
                    println!(
                        "  [load ETA] elapsed={dt:5.1}s | hot={hot_count_done}/{total_hot_tensors} ({pct:5.1}%) | {gbs:.2} GiB/s"
                    );
                    last_log = Instant::now();
                }
            }
        }
        stream.sync()?;
        drop(staging);
        // Anonymous virtual memory has page alignment on Windows. Sequential
        // read_exact writes every page, including the final partial page.
        let mut offset = 0;
        let cold_start = Instant::now();
        for e in &entries {
            if e.tier != Tier::RamCold {
                continue;
            }
            if let Some((m_pos, eid, which)) = parse_layer_expert(&e.name) {
                if e.packed_bytes != 786432
                    || e.nbytes != stride as u64
                    || offset + stride > bank_size
                {
                    return Err(EngineError::Invalid(format!(
                        "invalid cold layout {}",
                        e.name
                    )));
                }
                let pb = e.packed_bytes as usize;
                file.seek(SeekFrom::Start(e.offset))?;
                let dest = &mut cold_bank[offset..offset + stride];
                file.read_exact(dest)?;
                let base = dest.as_ptr();
                offset += stride;
                if last_log.elapsed().as_secs() >= 3 {
                    println!(
                        "[cold] {offset}/{bank_size} bytes, {:.2} GiB/s",
                        offset as f64 / GIB / cold_start.elapsed().as_secs_f64()
                    );
                    last_log = Instant::now();
                }
                let s_ptr = unsafe { base.add(pb) };
                if which == "w1" {
                    cold_ptrs[m_pos][eid].w1p = base;
                    cold_ptrs[m_pos][eid].w1s = s_ptr;
                } else {
                    cold_ptrs[m_pos][eid].w2p = base;
                    cold_ptrs[m_pos][eid].w2s = s_ptr;
                }
            }
        }
        stream.sync()?;
        if offset != bank_size {
            return Err(EngineError::Invalid("incomplete cold bank".into()));
        }
        for (row, ptrs) in expert_to_slot_host.iter().zip(&cold_ptrs) {
            for (&slot, p) in row.iter().zip(ptrs) {
                if slot < 0 && (p.w1p.is_null() || p.w2p.is_null()) {
                    return Err(EngineError::Invalid("missing cold matrix".into()));
                }
            }
        }
        #[cfg(any(windows, target_os = "linux"))]
        if header.version >= 2 {
            match try_lock_bank(&mut cold_bank) {
                Ok(()) => println!("[measured] MemoryLock PASS bytes={offset}"),
                Err(err) => println!("[measured] MemoryLock unavailable: {err}"),
            }
        }
        println!(
            "[cold] anonymous={offset} bytes load={:.3}s",
            cold_start.elapsed().as_secs_f64()
        );
        let load_secs = t0.elapsed().as_secs_f64();
        println!(
            "[load] COMPLETE in {load_secs:.2}s ({:.2} GiB/s VRAM upload, {:.2} GiB anonymous cold ready)",
            uploaded_bytes as f64 / GIB / load_secs.max(1e-3),
            offset as f64 / GIB
        );

        Ok(Self {
            header,
            cold_bank,
            _dense_vram: dense_vram,
            dense: dense_map,
            hot_banks,
            expert_to_slot_gpu,
            expert_to_slot_host,
            cold_ptrs,
            load_secs,
        })
    }

    pub fn get(&self, name: &str) -> Result<GpuTensor, EngineError> {
        self.dense
            .get(name)
            .copied()
            .ok_or_else(|| EngineError::Invalid(format!("missing tensor in .nchonk: {name}")))
    }
}
