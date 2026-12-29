use crate::cpu_pool::{f16_bits_to_f32, EngineCpuPool};
use crate::ffi::{
    add_inplace, argmax_f32, dsa_indexer_score_fp8, dsa_topk_2048_multiblock, embed_lookup_mxfp4,
    embed_lookup_mxfp4_dev, gdp_decode_step_fp32, hot_experts_mxfp4_run, kv_append_fp8,
    kv_append_fp8_dev, layernorm, mxfp4_gemv, q8_0_gemv, rmsnorm_inplace,
    router_topk10_cpu_dispatch, scale_inplace, sparse_mqa_fused16_fp8, sparse_mqa_fused16_fp8_dev,
    stream_query, wait_mailbox_and_add_cold, wide_read_only, wide_read_rmsnorm, wide_write,
    write_seq_indices, write_seq_indices_dev, DeviceBuf, EngineError, HipGraph, HipStream,
    MappedMailbox, MappedStepParams, INTER_DIM, LATENT_DIM, MQA_Q_HEADS, MQA_SPLIT_K, NUM_EXPERTS,
    NUM_MOE_LAYERS, TOPK_EXPERTS,
};
use crate::loader::{GpuTensor, NchonkDtype, NchonkWeights, MOE_LAYER_INDICES};
use std::path::Path;
use std::sync::atomic::Ordering;
#[path="hybrid.rs"]
mod hybrid;
#[path = "stream_prefill.rs"]
mod stream_prefill;
#[path = "pair_prefill.rs"]
mod pair_prefill;

const DIM: i32 = 3072;
const DENSE_INTER: i32 = 12288;
const VOCAB_SIZE: usize = 262_144;
const NORM_EPS: f32 = 1e-5;
const DSA_EPS: f32 = 1e-6;
const MAX_FORGET: f32 = 0.1;

const DENSE_FFN_LAYERS: [usize; 4] = [1, 3, 69, 71];
const GDP_ONLY_LAYERS: [usize; 12] = [0, 2, 4, 11, 20, 29, 38, 47, 56, 63, 68, 70];
const GDP_MOE_LAYERS: [usize; 20] = [
    7, 9, 14, 16, 18, 23, 25, 27, 32, 34, 36, 41, 43, 45, 50, 52, 54, 59, 61, 66,
];
const MQA_MOE_LAYERS: [usize; 8] = [5, 12, 21, 30, 39, 48, 57, 64];

const N_GDP: usize = 32;
const N_MQA: usize = 8;

pub struct ZipfStats {
    pub counts: Vec<[u64; NUM_EXPERTS]>,
    pub total_hot: u64,
    pub total_cold: u64,
    pub cold_per_token: Vec<usize>,
}

impl ZipfStats {
    pub fn new() -> Self {
        Self {
            counts: vec![[0u64; NUM_EXPERTS]; NUM_MOE_LAYERS],
            total_hot: 0,
            total_cold: 0,
            cold_per_token: Vec::new(),
        }
    }
    pub fn hit_rate_pct(&self) -> f64 {
        let tot = self.total_hot + self.total_cold;
        if tot == 0 {
            0.0
        } else {
            100.0 * self.total_hot as f64 / tot as f64
        }
    }
    pub fn to_json_map(&self) -> std::collections::BTreeMap<String, Vec<u64>> {
        let mut m = std::collections::BTreeMap::new();
        for (mp, &l_idx) in MOE_LAYER_INDICES.iter().enumerate() {
            m.insert(l_idx.to_string(), self.counts[mp].to_vec());
        }
        m
    }
}

impl Default for ZipfStats {
    fn default() -> Self {
        Self::new()
    }
}

fn gdp_slot(layer_idx: usize) -> Option<usize> {
    let mut i = 0;
    for l in 0..72 {
        if GDP_ONLY_LAYERS.contains(&l) || GDP_MOE_LAYERS.contains(&l) {
            if l == layer_idx {
                return Some(i);
            }
            i += 1;
        }
    }
    None
}

fn mqa_slot(layer_idx: usize) -> Option<usize> {
    MQA_MOE_LAYERS.iter().position(|&x| x == layer_idx)
}

fn moe_slot(layer_idx: usize) -> Option<usize> {
    MOE_LAYER_INDICES.iter().position(|&x| x == layer_idx)
}

fn run_linear(
    t: GpuTensor,
    x: *const f32,
    y: *mut f32,
    sqrelu: bool,
    accum: bool,
    s: &HipStream,
) -> Result<(), EngineError> {
    match t.dtype {
        NchonkDtype::Mxfp4 => mxfp4_gemv(
            t.ptr,
            t.scale_ptr(),
            x,
            y,
            t.rows as i32,
            t.cols as i32,
            sqrelu,
            accum,
            s,
        ),
        NchonkDtype::Q8_0 => {
            if sqrelu {
                return Err(EngineError::Invalid("sqrelu not supported on Q8_0".into()));
            }
            q8_0_gemv(t.ptr, x, y, t.rows as i32, t.cols as i32, accum, s)
        }
        other => Err(EngineError::Invalid(format!(
            "unsupported linear dtype: {other:?}"
        ))),
    }
}

struct HotInputs {
    h: DeviceBuf,
    nz: DeviceBuf,
    slots: DeviceBuf,
    weights: DeviceBuf,
    count: DeviceBuf,
}
impl HotInputs {
    fn new() -> Result<Self, EngineError> {
        Ok(Self {
            h: DeviceBuf::alloc(10 * 4096 * 4)?,
            nz: DeviceBuf::alloc(1400000)?,
            slots: DeviceBuf::alloc(40)?,
            weights: DeviceBuf::alloc(40)?,
            count: DeviceBuf::alloc(4)?,
        })
    }
}

pub struct GdpCheckpoint {
    pub pos: usize,
    pub bytes: Vec<u8>,
}

pub struct LoadedModel {
    pub weights: NchonkWeights,
    pub stream: HipStream,
    pub cpu_pool: EngineCpuPool,
    pub mb: MappedMailbox,
    pub step_params: MappedStepParams,
    chunk_graphs: Vec<(HipGraph, u32, u32)>,
    window: Option<stream_prefill::Window>,
    chunk_enabled: bool,
    long_graphs: Vec<(HipGraph, u32, u32)>,
    context: DeviceBuf,
    pub graph_segs: Vec<(HipGraph, u32, u32)>,
    pub max_ctx: usize,
    pub decode_faults: u32,
    pub col_tiled_cold: bool,
    pub zipf: ZipfStats,
    seq_counter: u32,
    fast: bool,
    sparse: bool,
    hybrid: Option<hybrid::Hybrid>,
    wide_loads: bool,
    nz: DeviceBuf,
    reference: DeviceBuf,
    pub profiling: bool,
    snapshot: Vec<HotInputs>,
    w2_graph: Option<HipGraph>,
    pub components: [f64; 8],
    pub hot_total: usize,
    pub hot_zeros: usize,
    pub max_err: f32,
    pub bit_diff: usize,
    pub compared: usize,
    pub replay: bool,
    pub replay_boxes: Vec<MappedMailbox>,
    pub bisect_buf: Option<DeviceBuf>,

    // 3-stream wide residual bus
    r0: DeviceBuf,
    r1: DeviceBuf,
    r2: DeviceBuf,
    x_buf: DeviceBuf,
    u_buf: DeviceBuf,
    h_dense: DeviceBuf,

    // GDP scratch + 32L persistent states
    gdp_q: DeviceBuf,
    gdp_k: DeviceBuf,
    gdp_v: DeviceBuf,
    gdp_beta: DeviceBuf,
    gdp_dec: DeviceBuf,
    gdp_og: DeviceBuf,
    gdp_y: DeviceBuf,
    gdp_states: Vec<DeviceBuf>,
    gdp_cq: Vec<DeviceBuf>,
    gdp_ck: Vec<DeviceBuf>,
    gdp_cv: Vec<DeviceBuf>,

    // Sparse MQA + DSA scratch + 8L persistent FP8 caches
    mqa_q: DeviceBuf,
    mqa_k: DeviceBuf,
    mqa_v: DeviceBuf,
    mqa_qi_norm: DeviceBuf,
    mqa_qi: DeviceBuf,
    mqa_ki: DeviceBuf,
    mqa_wi: DeviceBuf,
    mqa_scores: DeviceBuf,
    mqa_topk: DeviceBuf,
    mqa_scratch: DeviceBuf,
    mqa_partials: DeviceBuf,
    mqa_out: DeviceBuf,
    kv_k_fp8: Vec<DeviceBuf>,
    kv_ks: Vec<DeviceBuf>,
    kv_v_fp8: Vec<DeviceBuf>,
    kv_vs: Vec<DeviceBuf>,
    idx_k_fp8: Vec<DeviceBuf>,
    idx_ks: Vec<DeviceBuf>,

    // MoE scratch
    moe_gate_logits: DeviceBuf,
    moe_z: DeviceBuf,
    moe_h_batch: DeviceBuf,
    moe_y_hot: DeviceBuf,
    moe_y_cold: DeviceBuf,
    moe_u_shared: DeviceBuf,
    moe_hot_slots: DeviceBuf,
    moe_hot_weights: DeviceBuf,
    moe_hot_count: DeviceBuf,

    // Output logits
    logits: DeviceBuf,
    argmax_idx: DeviceBuf,
    argmax_val: DeviceBuf,
}

impl LoadedModel {
    pub fn load(path: &Path, max_ctx: usize) -> Result<Self, EngineError> {
        Self::load_prefill(path, max_ctx, false)
    }

    pub fn load_prefill(path: &Path, max_ctx: usize, chunk: bool) -> Result<Self, EngineError> {
        let stream = HipStream::new()?;
        let weights = NchonkWeights::load(path, &stream)?;
        let col_tiled_cold = matches!(weights.header.cold_layout, 1 | 2);
        let fwht64_lm = weights.header.cold_layout == 2;
        let worker_cpus = crate::cpu_pool::detect_worker_cpus();
        println!(
            "[load] CPU worker pool pinned to physical cores {:?} (core 0 reserved for GPU)",
            worker_cpus
        );
        let cpu_pool = EngineCpuPool::new_pinned_with_mode(
            &worker_cpus,
            weights.header.version >= 2,
            fwht64_lm,
        );
        let chunk_enabled = chunk
            && weights.header.version == 2
            && weights.header.hot_per_layer == 157
            && col_tiled_cold;
        let window = if chunk_enabled { stream_prefill::Window::new(&weights,max_ctx)? } else {None};
        let width = if chunk_enabled { 32 } else { 1 };
        let mb = MappedMailbox::many(width)?;
        let step_params = MappedStepParams::alloc()?;

        let mut gdp_states = Vec::with_capacity(N_GDP);
        let mut gdp_cq = Vec::with_capacity(N_GDP);
        let mut gdp_ck = Vec::with_capacity(N_GDP);
        let mut gdp_cv = Vec::with_capacity(N_GDP);
        for _ in 0..N_GDP {
            let mut s = DeviceBuf::alloc(24 * 128 * 64 * 4)?;
            let mut cq = DeviceBuf::alloc(3072 * 3 * 4)?;
            let mut ck = DeviceBuf::alloc(9216 * 3 * 4)?;
            let mut cv = DeviceBuf::alloc(4608 * 3 * 4)?;
            s.zero(&stream)?;
            cq.zero(&stream)?;
            ck.zero(&stream)?;
            cv.zero(&stream)?;
            gdp_states.push(s);
            gdp_cq.push(cq);
            gdp_ck.push(ck);
            gdp_cv.push(cv);
        }

        let mut kv_k_fp8 = Vec::with_capacity(N_MQA);
        let mut kv_ks = Vec::with_capacity(N_MQA);
        let mut kv_v_fp8 = Vec::with_capacity(N_MQA);
        let mut kv_vs = Vec::with_capacity(N_MQA);
        let mut idx_k_fp8 = Vec::with_capacity(N_MQA);
        let mut idx_ks = Vec::with_capacity(N_MQA);
        for _ in 0..N_MQA {
            kv_k_fp8.push(DeviceBuf::alloc(max_ctx * 256)?);
            kv_ks.push(DeviceBuf::alloc(max_ctx * 4)?);
            kv_v_fp8.push(DeviceBuf::alloc(max_ctx * 256)?);
            kv_vs.push(DeviceBuf::alloc(max_ctx * 4)?);
            idx_k_fp8.push(DeviceBuf::alloc(max_ctx * 128)?);
            idx_ks.push(DeviceBuf::alloc(max_ctx * 4)?);
        }
        stream.sync()?;

        let sparse = weights.header.version >= 2;
        let hybrid = if weights.header.version==3 {Some(hybrid::Hybrid::cptc()?)}else{None};
        Ok(Self {
            fast: true,
            sparse,
            hybrid,
            wide_loads: std::env::var_os("NCE_W2_UINT4").is_some(),
            nz: DeviceBuf::alloc(if chunk_enabled { 32000000 } else { 1400000 })?,
            reference: DeviceBuf::alloc(768 * 4)?,
            profiling: false,
            snapshot: vec![],
            w2_graph: None,
            components: [0.; 8],
            hot_total: 0,
            hot_zeros: 0,
            max_err: 0.,
            bit_diff: 0,
            compared: 0,
            replay: false,
            bisect_buf: None,
            replay_boxes: (0..28)
                .map(|_| MappedMailbox::alloc())
                .collect::<Result<_, _>>()?,
            weights,
            stream,
            cpu_pool,
            mb,
            step_params,
            chunk_graphs: Vec::new(),
            window,
            chunk_enabled,
            long_graphs: Vec::new(),
            context: DeviceBuf::alloc(if chunk_enabled { 136 } else { 8 })?,
            graph_segs: Vec::new(),
            max_ctx,
            decode_faults: 0,
            col_tiled_cold,
            zipf: ZipfStats::new(),
            seq_counter: 0,
            r0: DeviceBuf::alloc(width * (DIM as usize * 4))?,
            r1: DeviceBuf::alloc(width * (DIM as usize * 4))?,
            r2: DeviceBuf::alloc(width * (DIM as usize * 4))?,
            x_buf: DeviceBuf::alloc(width * (DIM as usize * 4))?,
            u_buf: DeviceBuf::alloc(width * (DIM as usize * 4))?,
            h_dense: DeviceBuf::alloc(width * (DENSE_INTER as usize * 4))?,
            gdp_q: DeviceBuf::alloc(width * (3072 * 4))?,
            gdp_k: DeviceBuf::alloc(width * (9216 * 4))?,
            gdp_v: DeviceBuf::alloc(width * (4608 * 4))?,
            gdp_beta: DeviceBuf::alloc(width * (72 * 4))?,
            gdp_dec: DeviceBuf::alloc(width * (24 * 4))?,
            gdp_og: DeviceBuf::alloc(width * (1536 * 4))?,
            gdp_y: DeviceBuf::alloc(width * (1536 * 4))?,
            gdp_states,
            gdp_cq,
            gdp_ck,
            gdp_cv,
            mqa_q: DeviceBuf::alloc(width * (4096 * 4))?,
            mqa_k: DeviceBuf::alloc(width * (256 * 4))?,
            mqa_v: DeviceBuf::alloc(width * (256 * 4))?,
            mqa_qi_norm: DeviceBuf::alloc(width * (DIM as usize * 4))?,
            mqa_qi: DeviceBuf::alloc(width * (512 * 4))?,
            mqa_ki: DeviceBuf::alloc(width * (128 * 4))?,
            mqa_wi: DeviceBuf::alloc(width * (4 * 4))?,
            mqa_scores: DeviceBuf::alloc(width * (max_ctx * 4))?,
            mqa_topk: DeviceBuf::alloc(width * (2048 * 4))?,
            mqa_scratch: DeviceBuf::alloc(width * (264 * 4))?,
            mqa_partials: DeviceBuf::alloc(width * (MQA_SPLIT_K * MQA_Q_HEADS * 260 * 4))?,
            mqa_out: DeviceBuf::alloc(width * (4096 * 4))?,
            kv_k_fp8,
            kv_ks,
            kv_v_fp8,
            kv_vs,
            idx_k_fp8,
            idx_ks,
            moe_gate_logits: DeviceBuf::alloc(width * (NUM_EXPERTS * 4))?,
            moe_z: DeviceBuf::alloc(width * (LATENT_DIM * 4))?,
            moe_h_batch: DeviceBuf::alloc(width * (TOPK_EXPERTS * INTER_DIM * 4))?,
            moe_y_hot: DeviceBuf::alloc(width * (LATENT_DIM * 4))?,
            moe_y_cold: DeviceBuf::alloc(width * (LATENT_DIM * 4))?,
            moe_u_shared: DeviceBuf::alloc(width * (DIM as usize * 4))?,
            moe_hot_slots: DeviceBuf::alloc(width * (TOPK_EXPERTS * 4))?,
            moe_hot_weights: DeviceBuf::alloc(width * (TOPK_EXPERTS * 4))?,
            moe_hot_count: DeviceBuf::alloc(width * 4)?,
            logits: DeviceBuf::alloc(VOCAB_SIZE * 4)?,
            argmax_idx: DeviceBuf::alloc(4)?,
            argmax_val: DeviceBuf::alloc(4)?,
        })
    }

    pub fn set_fast_path(&mut self, fast: bool, sparse: bool) -> Result<(), EngineError> {
        if self.hybrid.is_some() && !sparse {return Err(EngineError::Invalid("CPTC requires sparse W2".into()));}
        self.stream.sync()?;
        self.graph_segs.clear();
        self.long_graphs.clear();
        self.chunk_graphs.clear();
        if let Some(win) = &mut self.window {win.graphs.clear(); win.mqa_graphs.clear();}
        self.w2_graph = None;
        self.snapshot.clear();
        if self.sparse != sparse {
            let mut p = DeviceBuf::alloc(10 * 1572864)?;
            let mut s = DeviceBuf::alloc(10 * 98304)?;
            for bank in &mut self.weights.hot_banks {
                crate::ffi::transpose_w2(
                    &mut bank.w2p,
                    &mut bank.w2s,
                    &mut p,
                    &mut s,
                    !sparse,
                    &self.stream,
                )?;
            }
            self.stream.sync()?;
            self.sparse = sparse;
        }
        self.fast = fast;
        Ok(())
    }

    fn hot(&mut self, mp: usize, phase: i32, seq: u32) -> Result<(), EngineError> {
        if self.hybrid.is_some() {
            if phase != 0 {
                return Err(EngineError::Invalid("hybrid diagnostic requires synchronous B1".into()));
            }
            self.hybrid_hot(mp)?;
            if seq != 0 {
                let mailbox = if self.replay {&self.replay_boxes[mp]}else{&self.mb};
                wait_mailbox_and_add_cold(mailbox,seq,self.moe_y_hot.as_mut_f32(),&self.stream)?;
            }
            return Ok(());
        }
        let hb = &self.weights.hot_banks[mp];
        let mb = if seq == 0 || !self.fast {
            std::ptr::null_mut()
        } else if self.replay {
            self.replay_boxes[mp].dev_ptr()
        } else {
            self.mb.dev_ptr()
        };
        hot_experts_mxfp4_run(
            hb.w1p.as_ptr(),
            hb.w1s.as_ptr(),
            hb.w2p.as_ptr(),
            hb.w2s.as_ptr(),
            self.moe_hot_slots.as_ptr().cast(),
            self.moe_hot_weights.as_f32(),
            self.moe_hot_count.as_ptr().cast(),
            self.moe_z.as_f32(),
            self.moe_h_batch.as_mut_f32(),
            self.moe_y_hot.as_mut_f32(),
            if self.sparse {
                self.nz.as_mut_ptr()
            } else {
                std::ptr::null_mut()
            },
            mb,
            seq,
            phase | if self.wide_loads { 4 } else { 0 },
            &self.stream,
        )?;
        if seq != 0 && !self.fast {
            let mailbox = if self.replay {
                &self.replay_boxes[mp]
            } else {
                &self.mb
            };
            wait_mailbox_and_add_cold(mailbox, seq, self.moe_y_hot.as_mut_f32(), &self.stream)?;
        }
        Ok(())
    }

    fn swap_hot(&mut self, j: usize) {
        use std::mem::swap;
        let v = &mut self.snapshot[j];
        swap(&mut self.moe_h_batch, &mut v.h);
        swap(&mut self.nz, &mut v.nz);
        swap(&mut self.moe_hot_slots, &mut v.slots);
        swap(&mut self.moe_hot_weights, &mut v.weights);
        swap(&mut self.moe_hot_count, &mut v.count);
    }

    fn measure_w2(&mut self) -> Result<f64, EngineError> {
        // Restore the original addresses after each layer rotated its
        // buffers out. The graph must be captured against stable pointers.
        for j in (0..28).rev() {
            self.swap_hot(j);
        }
        if self.w2_graph.is_none() {
            HipGraph::begin_capture(&self.stream)?;
            for j in 0..28 {
                self.hot(j, 2, 0)?;
                self.swap_hot(j);
            }
            for j in (0..28).rev() {
                self.swap_hot(j);
            }
            self.w2_graph = Some(HipGraph::end_and_instantiate(&self.stream)?);
        }
        self.stream.sync()?;
        let t = std::time::Instant::now();
        self.w2_graph.as_ref().unwrap().launch(&self.stream)?;
        self.stream.sync()?;
        Ok(t.elapsed().as_secs_f64() * 1000.)
    }

    pub fn compare_hot(&mut self, mp: usize) -> Result<(), EngineError> {
        if self.hybrid.is_some() {
            return Err(EngineError::Invalid("MXFP4 comparison requires MXFP4 banks".into()));
        }
        self.stream.sync()?;
        let n = self.mb.host_ref().hot_count as usize;
        let mut h = vec![0u8; n * 4096 * 4];
        self.moe_h_batch.copy_d2h(&mut h)?;
        self.hot_total += n * 4096;
        self.hot_zeros += h
            .chunks_exact(4)
            .filter(|v| f32::from_ne_bytes((*v).try_into().unwrap()) == 0.)
            .count();
        if mp != 0 || n == 0 || !self.sparse {
            return Ok(());
        }
        let hb = &self.weights.hot_banks[mp];
        let mut p = DeviceBuf::alloc(n * 1572864)?;
        let mut s = DeviceBuf::alloc(n * 98304)?;
        let mut slots = vec![0u8; n * 4];
        self.moe_hot_slots.copy_d2h(&mut slots)?;
        let active: Vec<i32> = slots
            .chunks_exact(4)
            .map(|v| i32::from_ne_bytes(v.try_into().unwrap()))
            .collect();
        let mut local = DeviceBuf::alloc(n * 4)?;
        local.copy_h2d(&(0..n as i32).flat_map(i32::to_ne_bytes).collect::<Vec<_>>())?;
        crate::ffi::restore_routed_w2(&hb.w2p, &hb.w2s, &mut p, &mut s, &active, &self.stream)?;
        hot_experts_mxfp4_run(
            hb.w1p.as_ptr(),
            hb.w1s.as_ptr(),
            p.as_ptr(),
            s.as_ptr(),
            local.as_ptr().cast(),
            self.moe_hot_weights.as_f32(),
            self.moe_hot_count.as_ptr().cast(),
            self.moe_z.as_f32(),
            self.moe_h_batch.as_mut_f32(),
            self.reference.as_mut_f32(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            0,
            2,
            &self.stream,
        )?;
        self.stream.sync()?;
        let mut a = [0u8; 768 * 4];
        let mut b = a;
        self.moe_y_hot.copy_d2h(&mut a)?;
        self.reference.copy_d2h(&mut b)?;
        for (u, v) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
            let err = (f32::from_ne_bytes(u.try_into().unwrap())
                - f32::from_ne_bytes(v.try_into().unwrap()))
            .abs();
            if !err.is_finite() {
                return Err(EngineError::Invalid("non-finite hot w2".into()));
            }
            self.max_err = self.max_err.max(err);
            self.bit_diff += usize::from(u != v);
        }
        self.compared += 1;
        Ok(())
    }

    pub fn gdp_checkpoint_bytes(&self) -> usize {
        (0..N_GDP)
            .map(|g| {
                self.gdp_states[g].len
                    + self.gdp_cq[g].len
                    + self.gdp_ck[g].len
                    + self.gdp_cv[g].len
            })
            .sum()
    }

    pub fn snapshot_gdp(&self, pos: usize) -> Result<GdpCheckpoint, EngineError> {
        self.stream.sync()?;
        let mut bytes = vec![0u8; self.gdp_checkpoint_bytes()];
        let mut off = 0usize;
        for g in 0..N_GDP {
            for buf in [
                &self.gdp_states[g],
                &self.gdp_cq[g],
                &self.gdp_ck[g],
                &self.gdp_cv[g],
            ] {
                let n = buf.len;
                buf.copy_d2h(&mut bytes[off..off + n])?;
                off += n;
            }
        }
        Ok(GdpCheckpoint { pos, bytes })
    }

    pub fn restore_gdp(&mut self, ckpt: &GdpCheckpoint) -> Result<(), EngineError> {
        if ckpt.bytes.len() != self.gdp_checkpoint_bytes() {
            return Err(EngineError::Invalid("GDP checkpoint size mismatch".into()));
        }
        self.stream.sync()?;
        let mut off = 0usize;
        for g in 0..N_GDP {
            for buf in [
                &mut self.gdp_states[g],
                &mut self.gdp_cq[g],
                &mut self.gdp_ck[g],
                &mut self.gdp_cv[g],
            ] {
                let n = buf.len;
                buf.copy_h2d(&ckpt.bytes[off..off + n])?;
                off += n;
            }
        }
        self.stream.sync()
    }

    pub fn gpu_zero_skip_pct(&self) -> f64 {
        if self.hot_total == 0 {
            0.0
        } else {
            100.0 * self.hot_zeros as f64 / self.hot_total as f64
        }
    }

    pub fn reset_state(&mut self) -> Result<(), EngineError> {
        for g in 0..N_GDP {
            self.gdp_states[g].zero(&self.stream)?;
            self.gdp_cq[g].zero(&self.stream)?;
            self.gdp_ck[g].zero(&self.stream)?;
            self.gdp_cv[g].zero(&self.stream)?;
        }
        self.stream.sync()
    }

    pub fn cpu_sparsity_pct(&self) -> f64 {
        let tot = self.cpu_pool.total_neurons.load(Ordering::Relaxed);
        let z = self.cpu_pool.zero_neurons.load(Ordering::Relaxed);
        if tot == 0 {
            0.0
        } else {
            100.0 * z as f64 / tot as f64
        }
    }

    /// Runs the full exact 44-layer forward pass for a single token at `pos`.
    /// Returns the greedy argmax token ID.
    pub fn step_token(
        &mut self,
        token_id: u32,
        pos: usize,
        track_stats: bool,
    ) -> Result<u32, EngineError> {
        self.step_audit(token_id, pos, track_stats, None)
    }

    pub fn step_audit(
        &mut self,
        token_id: u32,
        pos: usize,
        track_stats: bool,
        mut audit: Option<&mut crate::cold_audit::ColdAudit>,
    ) -> Result<u32, EngineError> {
        if pos >= self.max_ctx {
            return Err(EngineError::Invalid(format!(
                "pos {pos} >= max_ctx {}",
                self.max_ctx
            )));
        }
        let emb = self.weights.get("tok_embeddings.weight")?;
        let trace = pos == 0 && std::env::var("NCE_TRACE").is_ok();
        embed_lookup_mxfp4(
            emb.ptr,
            emb.scale_ptr(),
            token_id,
            DIM,
            self.r0.as_mut_f32(),
            self.r1.as_mut_f32(),
            self.r2.as_mut_f32(),
            &self.stream,
        )?;
        if trace {
            self.stream.sync()?;
            let mut h0 = vec![0.0f32; DIM as usize];
            let dst = unsafe {
                std::slice::from_raw_parts_mut(h0.as_mut_ptr() as *mut u8, DIM as usize * 4)
            };
            self.r0.copy_d2h(dst)?;
            let n0 = h0.iter().map(|v| v * v).sum::<f32>().sqrt();
            println!(
                "  [TRACE] tok={token_id} INIT r0_norm={n0:.4} first3={:?}",
                &h0[..3]
            );
        }

        let mut stamp = std::time::Instant::now();
        macro_rules! mark {
            (skip) => {
                if self.profiling {
                    self.stream.sync()?;
                    stamp = std::time::Instant::now();
                }
            };
            ($slot:expr) => {
                if self.profiling {
                    self.stream.sync()?;
                    self.components[$slot] += stamp.elapsed().as_secs_f64() * 1000.;
                    stamp = std::time::Instant::now();
                }
            };
        }
        mark!(skip);
        let mut token_cold_sum = 0usize;

        for l in 0..72usize {
            let is_dense = DENSE_FFN_LAYERS.contains(&l);
            let is_gdp_only = GDP_ONLY_LAYERS.contains(&l);
            let is_gdp_moe = GDP_MOE_LAYERS.contains(&l);
            let is_mqa_moe = MQA_MOE_LAYERS.contains(&l);
            if !is_dense && !is_gdp_only && !is_gdp_moe && !is_mqa_moe {
                continue;
            }
            let bslot = if self.bisect_buf.is_some() {
                (0..l)
                    .filter(|x| {
                        DENSE_FFN_LAYERS.contains(x)
                            || GDP_ONLY_LAYERS.contains(x)
                            || GDP_MOE_LAYERS.contains(x)
                            || MQA_MOE_LAYERS.contains(x)
                    })
                    .count()
            } else {
                0
            };

            if is_dense {
                let fr = self
                    .weights
                    .get(&format!("layers.{l}.ffn_connection.reader.read_logit"))?;
                let fw = self
                    .weights
                    .get(&format!("layers.{l}.ffn_connection.writer.write_logit"))?;
                let fret = self.weights.get(&format!(
                    "layers.{l}.ffn_connection.writer.discount.retention_logit"
                ))?;
                let fnw = self.weights.get(&format!("layers.{l}.ffn_norm.weight"))?;
                let w1 = self.weights.get(&format!("layers.{l}.ffn.ffn.w1.weight"))?;
                let w2 = self.weights.get(&format!("layers.{l}.ffn.ffn.w2.weight"))?;
                wide_read_rmsnorm(
                    self.r0.as_f32(),
                    self.r1.as_f32(),
                    self.r2.as_f32(),
                    fr.as_f32(),
                    fnw.as_f32(),
                    NORM_EPS,
                    DIM,
                    self.x_buf.as_mut_f32(),
                    &self.stream,
                )?;
                run_linear(
                    w1,
                    self.x_buf.as_f32(),
                    self.h_dense.as_mut_f32(),
                    true,
                    false,
                    &self.stream,
                )?;
                run_linear(
                    w2,
                    self.h_dense.as_f32(),
                    self.u_buf.as_mut_f32(),
                    false,
                    false,
                    &self.stream,
                )?;
                wide_write(
                    self.r0.as_mut_f32(),
                    self.r1.as_mut_f32(),
                    self.r2.as_mut_f32(),
                    self.u_buf.as_f32(),
                    fw.as_f32(),
                    fret.as_f32(),
                    MAX_FORGET,
                    DIM,
                    &self.stream,
                )?;
                mark!(0);
                if trace && matches!(l, 1 | 3 | 69 | 71) {
                    self.stream.sync()?;
                    let mut norms = [0.0f32; 3];
                    let mut u_h = vec![0.0f32; DIM as usize];
                    self.u_buf.copy_d2h(unsafe {
                        std::slice::from_raw_parts_mut(
                            u_h.as_mut_ptr() as *mut u8,
                            DIM as usize * 4,
                        )
                    })?;
                    let un = u_h.iter().map(|v| v * v).sum::<f32>().sqrt();
                    for (si, rb) in [&self.r0, &self.r1, &self.r2].iter().enumerate() {
                        let mut v = vec![0.0f32; DIM as usize];
                        rb.copy_d2h(unsafe {
                            std::slice::from_raw_parts_mut(
                                v.as_mut_ptr() as *mut u8,
                                DIM as usize * 4,
                            )
                        })?;
                        norms[si] = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                    }
                    println!(
                        "  [TRACE] L{l:02} DENSE u_norm={un:.4} u0..3={:?} | R={norms:?}",
                        &u_h[..3]
                    );
                }
                continue;
            }

            let has_moe = is_gdp_moe || is_mqa_moe;
            let mut active_m_pos = 0usize;
            let mut active_seq = 0u32;

            // 1. PRE-MIXER Shortcut MoE Dispatch (reads R BEFORE mixer writes!)
            if has_moe {
                let mp = moe_slot(l).unwrap();
                active_m_pos = mp;
                self.seq_counter = self.seq_counter.wrapping_add(1);
                active_seq = self.seq_counter;

                let sr = self
                    .weights
                    .get(&format!("layers.{l}.shortcut_moe_reader.read_logit"))?;
                let sn = self
                    .weights
                    .get(&format!("layers.{l}.shortcut_moe_pre_norm.weight"))?;
                let gate = self.weights.get(&format!("layers.{l}.gate.weight"))?;
                let rbias = self.weights.get(&format!("layers.{l}.router_biases"))?;
                let down = self
                    .weights
                    .get(&format!("layers.{l}.routed_expert_down_proj.weight"))?;

                wide_read_rmsnorm(
                    self.r0.as_f32(),
                    self.r1.as_f32(),
                    self.r2.as_f32(),
                    sr.as_f32(),
                    sn.as_f32(),
                    NORM_EPS,
                    DIM,
                    self.x_buf.as_mut_f32(),
                    &self.stream,
                )?;
                run_linear(
                    gate,
                    self.x_buf.as_f32(),
                    self.moe_gate_logits.as_mut_f32(),
                    false,
                    false,
                    &self.stream,
                )?;
                run_linear(
                    down,
                    self.x_buf.as_f32(),
                    self.moe_z.as_mut_f32(),
                    false,
                    false,
                    &self.stream,
                )?;
                router_topk10_cpu_dispatch(
                    self.moe_gate_logits.as_f32(),
                    rbias.as_f32(),
                    self.weights.expert_to_slot_gpu[mp].as_ptr() as *const i16,
                    self.moe_z.as_f32(),
                    &self.mb,
                    mp as u32,
                    active_seq,
                    self.moe_hot_slots.as_mut_ptr() as *mut i32,
                    self.moe_hot_weights.as_mut_f32(),
                    self.moe_hot_count.as_mut_ptr() as *mut u32,
                    &self.stream,
                )?;
                // Sync so CPU cold pool executes exact real latent vector on this token (correctness-first!)
                // (Overlapped async stream dispatch is wired for Stage 3C once greedy logits match!)
                self.stream.sync()?;
                mark!(6);
                let mb_r = self.mb.host_ref();
                let cc = mb_r.cold_count as usize;
                let hc = mb_r.hot_count as usize;
                if track_stats {
                    self.zipf.total_hot += hc as u64;
                    self.zipf.total_cold += cc as u64;
                    token_cold_sum += cc;
                    for k in 0..TOPK_EXPERTS {
                        let eid = mb_r.topk_ids[k] as usize;
                        if eid < NUM_EXPERTS {
                            self.zipf.counts[mp][eid] += 1;
                        }
                    }
                }
                let mut x_lat = [0.0f32; LATENT_DIM];
                for i in 0..LATENT_DIM {
                    x_lat[i] = f16_bits_to_f32(mb_r.x_latent[i]);
                }
                let mut w_ptrs = [(
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                ); TOPK_EXPERTS];
                let mut c_weights = [0.0f32; TOPK_EXPERTS];
                for c in 0..cc {
                    let eid = mb_r.cold_ids[c] as usize;
                    let cp = self.weights.cold_ptrs[mp][eid];
                    w_ptrs[c] = (cp.w1p, cp.w1s, cp.w2p, cp.w2s);
                    c_weights[c] = mb_r.cold_weights[c];
                }
                let mut y_cold = [0.0f32; LATENT_DIM];
                if let Some(a) = audit.as_deref_mut() {
                    a.evaluate(
                        &self.weights,
                        mp,
                        &mb_r.cold_ids[..cc],
                        &c_weights,
                        &x_lat,
                        &mut y_cold,
                    )?;
                } else {
                    self.cpu_pool.run_cold_experts(
                        cc,
                        &w_ptrs,
                        &c_weights,
                        &x_lat,
                        &mut y_cold,
                        self.col_tiled_cold,
                        track_stats,
                    );
                }
                mark!(5);
                // Match the FP16 mailbox boundary in the graph and debug paths.
                for v in &mut y_cold {
                    *v = f16_bits_to_f32(crate::cpu_pool::f32_to_f16_bits(*v));
                }
                let cold_scale: f32 = std::env::var("NCE_COLD_SCALE")
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(1.0);
                if cold_scale != 1.0 {
                    for v in &mut y_cold {
                        *v *= cold_scale;
                    }
                }
                let yb = unsafe {
                    std::slice::from_raw_parts(y_cold.as_ptr() as *const u8, LATENT_DIM * 4)
                };
                if std::env::var("NCE_SKIP_COLD").is_ok() {
                    self.moe_y_cold.zero(&self.stream)?;
                } else {
                    self.moe_y_cold.copy_h2d(yb)?;
                }
            }

            mark!(skip);
            // 2. Mixer (GDP or Sparse MQA+DSA)
            let ar = self.weights.get(&format!(
                "layers.{l}.attention_connection.reader.read_logit"
            ))?;
            let aw = self.weights.get(&format!(
                "layers.{l}.attention_connection.writer.write_logit"
            ))?;
            let aret = self.weights.get(&format!(
                "layers.{l}.attention_connection.writer.discount.retention_logit"
            ))?;
            let anw = self
                .weights
                .get(&format!("layers.{l}.attention_norm.weight"))?;
            wide_read_rmsnorm(
                self.r0.as_f32(),
                self.r1.as_f32(),
                self.r2.as_f32(),
                ar.as_f32(),
                anw.as_f32(),
                NORM_EPS,
                DIM,
                self.x_buf.as_mut_f32(),
                &self.stream,
            )?;

            if is_gdp_only || is_gdp_moe {
                let gs = gdp_slot(l).unwrap();
                let wq = self
                    .weights
                    .get(&format!("layers.{l}.attention.wq.weight"))?;
                let wk = self
                    .weights
                    .get(&format!("layers.{l}.attention.wk.weight"))?;
                let wv = self
                    .weights
                    .get(&format!("layers.{l}.attention.wv.weight"))?;
                let wb = self
                    .weights
                    .get(&format!("layers.{l}.attention.w_beta.weight"))?;
                let wd = self
                    .weights
                    .get(&format!("layers.{l}.attention.w_decay.weight"))?;
                let wog = self
                    .weights
                    .get(&format!("layers.{l}.attention.wo_gate.weight"))?;
                let wo = self
                    .weights
                    .get(&format!("layers.{l}.attention.wo.weight"))?;
                let cqw = self
                    .weights
                    .get(&format!("layers.{l}.attention.q_conv1d.weight"))?;
                let ckw = self
                    .weights
                    .get(&format!("layers.{l}.attention.k_conv1d.weight"))?;
                let cvw = self
                    .weights
                    .get(&format!("layers.{l}.attention.v_conv1d.weight"))?;
                let alog = self
                    .weights
                    .get(&format!("layers.{l}.attention.decay.A_log"))?;
                let dtb = self
                    .weights
                    .get(&format!("layers.{l}.attention.decay.dt_bias"))?;
                let onw = self
                    .weights
                    .get(&format!("layers.{l}.attention.o_norm.weight"))?;

                if self.fast {
                    crate::ffi::gdp_inputs(
                        [wq, wk, wv, wb, wd, wog],
                        self.x_buf.as_f32(),
                        [
                            self.gdp_q.as_mut_f32(),
                            self.gdp_k.as_mut_f32(),
                            self.gdp_v.as_mut_f32(),
                            self.gdp_beta.as_mut_f32(),
                            self.gdp_dec.as_mut_f32(),
                            self.gdp_og.as_mut_f32(),
                        ],
                        is_gdp_only,
                        &self.stream,
                    )?;
                } else {
                    run_linear(
                        wq,
                        self.x_buf.as_f32(),
                        self.gdp_q.as_mut_f32(),
                        false,
                        false,
                        &self.stream,
                    )?;
                    run_linear(
                        wk,
                        self.x_buf.as_f32(),
                        self.gdp_k.as_mut_f32(),
                        false,
                        false,
                        &self.stream,
                    )?;
                    run_linear(
                        wv,
                        self.x_buf.as_f32(),
                        self.gdp_v.as_mut_f32(),
                        false,
                        false,
                        &self.stream,
                    )?;
                    run_linear(
                        wb,
                        self.x_buf.as_f32(),
                        self.gdp_beta.as_mut_f32(),
                        false,
                        false,
                        &self.stream,
                    )?;
                    run_linear(
                        wd,
                        self.x_buf.as_f32(),
                        self.gdp_dec.as_mut_f32(),
                        false,
                        false,
                        &self.stream,
                    )?;
                    run_linear(
                        wog,
                        self.x_buf.as_f32(),
                        self.gdp_og.as_mut_f32(),
                        false,
                        false,
                        &self.stream,
                    )?;
                }
                gdp_decode_step_fp32(
                    self.gdp_q.as_f32(),
                    self.gdp_k.as_f32(),
                    self.gdp_v.as_f32(),
                    self.gdp_cq[gs].as_mut_f32(),
                    self.gdp_ck[gs].as_mut_f32(),
                    self.gdp_cv[gs].as_mut_f32(),
                    cqw.as_f32(),
                    ckw.as_f32(),
                    cvw.as_f32(),
                    self.gdp_beta.as_f32(),
                    self.gdp_dec.as_f32(),
                    alog.as_f32(),
                    dtb.as_f32(),
                    self.gdp_og.as_f32(),
                    onw.as_f32(),
                    self.gdp_states[gs].as_mut_f32(),
                    self.gdp_y.as_mut_f32(),
                    None,
                    &self.stream,
                )?;
                run_linear(
                    wo,
                    self.gdp_y.as_f32(),
                    self.u_buf.as_mut_f32(),
                    false,
                    false,
                    &self.stream,
                )?;
            } else {
                let ms = mqa_slot(l).unwrap();
                let wq = self
                    .weights
                    .get(&format!("layers.{l}.attention.wq.weight"))?;
                let wk = self
                    .weights
                    .get(&format!("layers.{l}.attention.wk.weight"))?;
                let wv = self
                    .weights
                    .get(&format!("layers.{l}.attention.wv.weight"))?;
                let wo = self
                    .weights
                    .get(&format!("layers.{l}.attention.wo.weight"))?;
                let qin_w = self
                    .weights
                    .get(&format!("layers.{l}.attention.indexer.q_input_norm.weight"))?;
                let qin_b = self
                    .weights
                    .get(&format!("layers.{l}.attention.indexer.q_input_norm.bias"))?;
                let iwq = self
                    .weights
                    .get(&format!("layers.{l}.attention.indexer.wq_b.weight"))?;
                let iwk = self
                    .weights
                    .get(&format!("layers.{l}.attention.indexer.wk.weight"))?;
                let iwp = self
                    .weights
                    .get(&format!("layers.{l}.attention.indexer.weights_proj.weight"))?;
                let kn_w = self
                    .weights
                    .get(&format!("layers.{l}.attention.indexer.k_norm.weight"))?;
                let kn_b = self
                    .weights
                    .get(&format!("layers.{l}.attention.indexer.k_norm.bias"))?;

                run_linear(
                    wq,
                    self.x_buf.as_f32(),
                    self.mqa_q.as_mut_f32(),
                    false,
                    false,
                    &self.stream,
                )?;
                run_linear(
                    wk,
                    self.x_buf.as_f32(),
                    self.mqa_k.as_mut_f32(),
                    false,
                    false,
                    &self.stream,
                )?;
                run_linear(
                    wv,
                    self.x_buf.as_f32(),
                    self.mqa_v.as_mut_f32(),
                    false,
                    false,
                    &self.stream,
                )?;
                kv_append_fp8(
                    self.mqa_k.as_f32(),
                    self.kv_k_fp8[ms].as_mut_ptr(),
                    self.kv_ks[ms].as_mut_f32(),
                    pos as i32,
                    256,
                    &self.stream,
                )?;
                kv_append_fp8(
                    self.mqa_v.as_f32(),
                    self.kv_v_fp8[ms].as_mut_ptr(),
                    self.kv_vs[ms].as_mut_f32(),
                    pos as i32,
                    256,
                    &self.stream,
                )?;

                // DSA indexer update
                layernorm(
                    self.x_buf.as_f32(),
                    qin_w.as_f32(),
                    qin_b.as_f32(),
                    DSA_EPS,
                    DIM,
                    self.mqa_qi_norm.as_mut_f32(),
                    &self.stream,
                )?;
                run_linear(
                    iwq,
                    self.mqa_qi_norm.as_f32(),
                    self.mqa_qi.as_mut_f32(),
                    false,
                    false,
                    &self.stream,
                )?;
                run_linear(
                    iwp,
                    self.x_buf.as_f32(),
                    self.mqa_wi.as_mut_f32(),
                    false,
                    false,
                    &self.stream,
                )?;
                scale_inplace(self.mqa_wi.as_mut_f32(), 0.5, 4, &self.stream)?;
                run_linear(
                    iwk,
                    self.x_buf.as_f32(),
                    self.mqa_ki.as_mut_f32(),
                    false,
                    false,
                    &self.stream,
                )?;
                layernorm(
                    self.mqa_ki.as_f32(),
                    kn_w.as_f32(),
                    kn_b.as_f32(),
                    DSA_EPS,
                    128,
                    self.mqa_ki.as_mut_f32(),
                    &self.stream,
                )?;
                kv_append_fp8(
                    self.mqa_ki.as_f32(),
                    self.idx_k_fp8[ms].as_mut_ptr(),
                    self.idx_ks[ms].as_mut_f32(),
                    pos as i32,
                    128,
                    &self.stream,
                )?;

                let seq_len = pos + 1;
                let n_sel = if seq_len <= 2048 {
                    write_seq_indices(
                        self.mqa_topk.as_mut_ptr() as *mut i32,
                        seq_len as i32,
                        &self.stream,
                    )?;
                    seq_len
                } else {
                    dsa_indexer_score_fp8(
                        self.mqa_qi.as_f32(),
                        self.mqa_wi.as_f32(),
                        self.idx_k_fp8[ms].as_ptr(),
                        self.idx_ks[ms].as_f32(),
                        self.mqa_scores.as_mut_f32(),
                        self.mqa_scratch.as_mut_ptr().cast(),
                        seq_len as i32,
                        &self.stream,
                    )?;
                    dsa_topk_2048_multiblock(
                        self.mqa_scores.as_f32(),
                        self.mqa_topk.as_mut_ptr() as *mut i32,
                        self.mqa_scratch.as_mut_ptr() as *mut u32,
                        seq_len as i32,
                        2048,
                        &self.stream,
                    )?;
                    #[cfg(test)]
                    {
                        self.stream.sync()?;
                        let mut scores = vec![0u8; seq_len * 4];
                        let mut indices = vec![0u8; 2048 * 4];
                        self.mqa_scores.copy_d2h(&mut scores)?;
                        self.mqa_topk.copy_d2h(&mut indices)?;
                        let mut expected: Vec<usize> = (0..seq_len).collect();
                        let score = |i: usize| {
                            f32::from_ne_bytes(scores[i * 4..i * 4 + 4].try_into().unwrap())
                        };
                        expected.sort_by(|&a, &b| score(b).total_cmp(&score(a)));
                        expected.truncate(2048);
                        expected.sort_unstable();
                        let mut actual: Vec<_> = indices
                            .chunks_exact(4)
                            .map(|v| u32::from_ne_bytes(v.try_into().unwrap()) as usize)
                            .collect();
                        actual.sort_unstable();
                        assert_eq!(actual, expected, "DSA layer {l} pos {pos}");
                    }
                    2048
                };
                sparse_mqa_fused16_fp8(
                    self.mqa_q.as_f32(),
                    self.kv_k_fp8[ms].as_ptr(),
                    self.kv_ks[ms].as_f32(),
                    self.kv_v_fp8[ms].as_ptr(),
                    self.kv_vs[ms].as_f32(),
                    self.mqa_topk.as_ptr() as *const i32,
                    self.mqa_partials.as_mut_f32(),
                    self.mqa_out.as_mut_f32(),
                    n_sel as i32,
                    &self.stream,
                )?;
                run_linear(
                    wo,
                    self.mqa_out.as_f32(),
                    self.u_buf.as_mut_f32(),
                    false,
                    false,
                    &self.stream,
                )?;
            }
            wide_write(
                self.r0.as_mut_f32(),
                self.r1.as_mut_f32(),
                self.r2.as_mut_f32(),
                self.u_buf.as_f32(),
                aw.as_f32(),
                aret.as_f32(),
                MAX_FORGET,
                DIM,
                &self.stream,
            )?;
            mark!(if is_mqa_moe { 4 } else { 1 });
            if trace && matches!(l, 0 | 2 | 4 | 5 | 7 | 12 | 30 | 64) {
                self.stream.sync()?;
                let mut norms = [0.0f32; 3];
                let mut u_h = vec![0.0f32; DIM as usize];
                self.u_buf.copy_d2h(unsafe {
                    std::slice::from_raw_parts_mut(u_h.as_mut_ptr() as *mut u8, DIM as usize * 4)
                })?;
                let un = u_h.iter().map(|v| v * v).sum::<f32>().sqrt();
                for (si, rb) in [&self.r0, &self.r1, &self.r2].iter().enumerate() {
                    let mut v = vec![0.0f32; DIM as usize];
                    rb.copy_d2h(unsafe {
                        std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, DIM as usize * 4)
                    })?;
                    norms[si] = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                }
                println!(
                    "  [TRACE] L{l:02} MIXER u_norm={un:.4} u0..3={:?} | R={norms:?}",
                    &u_h[..3]
                );
            }

            // 3. MoE Shared + Hot + Cold + Up + Residual Write
            if has_moe {
                let _ = active_seq;
                let fr = self
                    .weights
                    .get(&format!("layers.{l}.ffn_connection.reader.read_logit"))?;
                let fw = self
                    .weights
                    .get(&format!("layers.{l}.ffn_connection.writer.write_logit"))?;
                let fret = self.weights.get(&format!(
                    "layers.{l}.ffn_connection.writer.discount.retention_logit"
                ))?;
                let fnw = self.weights.get(&format!("layers.{l}.ffn_norm.weight"))?;
                let sw1 = self
                    .weights
                    .get(&format!("layers.{l}.shared_experts.w1.weight"))?;
                let sw2 = self
                    .weights
                    .get(&format!("layers.{l}.shared_experts.w2.weight"))?;
                let up = self
                    .weights
                    .get(&format!("layers.{l}.routed_expert_up_proj.weight"))?;

                wide_read_rmsnorm(
                    self.r0.as_f32(),
                    self.r1.as_f32(),
                    self.r2.as_f32(),
                    fr.as_f32(),
                    fnw.as_f32(),
                    NORM_EPS,
                    DIM,
                    self.x_buf.as_mut_f32(),
                    &self.stream,
                )?;
                run_linear(
                    sw1,
                    self.x_buf.as_f32(),
                    self.h_dense.as_mut_f32(),
                    true,
                    false,
                    &self.stream,
                )?;
                run_linear(
                    sw2,
                    self.h_dense.as_f32(),
                    self.moe_u_shared.as_mut_f32(),
                    false,
                    false,
                    &self.stream,
                )?;

                if trace && l == 5 {
                    self.stream.sync()?;
                    let mut zn = vec![0.0f32; LATENT_DIM];
                    self.moe_z.copy_d2h(unsafe {
                        std::slice::from_raw_parts_mut(zn.as_mut_ptr() as *mut u8, LATENT_DIM * 4)
                    })?;
                    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
                    let mb_r = self.mb.host_ref();
                    println!(
                        "  [TRACE] L05 PRE-MOE z_n={:.4} z0..3={:?} | hot_cnt={} cold_cnt={} cold_ids={:?} cold_w={:?}",
                        norm(&zn), &zn[..3], mb_r.hot_count, mb_r.cold_count,
                        &mb_r.cold_ids[..mb_r.cold_count as usize],
                        &mb_r.cold_weights[..mb_r.cold_count as usize],
                    );
                }
                mark!(0);
                if self.profiling {
                    self.hot(active_m_pos, 1, 0)?;
                    mark!(2);
                    self.hot(active_m_pos, 2, 0)?;
                    mark!(3);
                    self.compare_hot(active_m_pos)?;
                    if self.snapshot.len() == active_m_pos {
                        self.snapshot.push(HotInputs::new()?);
                    }
                    self.swap_hot(active_m_pos);
                    mark!(skip);
                } else {
                    self.hot(active_m_pos, 0, 0)?;
                    if track_stats && pos==21 && l==5 && self.zipf.total_hot+self.zipf.total_cold==10 && std::env::var_os("NCE_HOT_PROBE").is_some() && self.hybrid.is_none() {
                        self.bench_screen(active_m_pos)?;
                    }
                }
                if trace && l == 5 {
                    self.stream.sync()?;
                    let mut yh_only = vec![0.0f32; LATENT_DIM];
                    self.moe_y_hot.copy_d2h(unsafe {
                        std::slice::from_raw_parts_mut(
                            yh_only.as_mut_ptr() as *mut u8,
                            LATENT_DIM * 4,
                        )
                    })?;
                    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
                    println!(
                        "  [TRACE] L05 y_hot_ONLY_n={:.4} y_hot0..3={:?}",
                        norm(&yh_only),
                        &yh_only[..3]
                    );
                }
                let lnorm = self
                    .weights
                    .get(&format!("layers.{l}.routed_expert_norm.weight"))?;
                add_inplace(
                    self.moe_y_hot.as_mut_f32(),
                    self.moe_y_cold.as_f32(),
                    LATENT_DIM as i32,
                    &self.stream,
                )?;
                rmsnorm_inplace(
                    self.moe_y_hot.as_mut_f32(),
                    lnorm.as_f32(),
                    NORM_EPS,
                    LATENT_DIM as i32,
                    &self.stream,
                )?;
                run_linear(
                    up,
                    self.moe_y_hot.as_f32(),
                    self.u_buf.as_mut_f32(),
                    false,
                    false,
                    &self.stream,
                )?;
                add_inplace(
                    self.u_buf.as_mut_f32(),
                    self.moe_u_shared.as_f32(),
                    DIM,
                    &self.stream,
                )?;
                wide_write(
                    self.r0.as_mut_f32(),
                    self.r1.as_mut_f32(),
                    self.r2.as_mut_f32(),
                    self.u_buf.as_f32(),
                    fw.as_f32(),
                    fret.as_f32(),
                    MAX_FORGET,
                    DIM,
                    &self.stream,
                )?;
                mark!(6);
                if trace && l == 5 {
                    self.stream.sync()?;
                    let mut yh = vec![0.0f32; LATENT_DIM];
                    let mut yc = vec![0.0f32; LATENT_DIM];
                    let mut us = vec![0.0f32; DIM as usize];
                    let mut ut = vec![0.0f32; DIM as usize];
                    self.moe_y_hot.copy_d2h(unsafe {
                        std::slice::from_raw_parts_mut(yh.as_mut_ptr() as *mut u8, LATENT_DIM * 4)
                    })?;
                    self.moe_y_cold.copy_d2h(unsafe {
                        std::slice::from_raw_parts_mut(yc.as_mut_ptr() as *mut u8, LATENT_DIM * 4)
                    })?;
                    self.moe_u_shared.copy_d2h(unsafe {
                        std::slice::from_raw_parts_mut(us.as_mut_ptr() as *mut u8, DIM as usize * 4)
                    })?;
                    self.u_buf.copy_d2h(unsafe {
                        std::slice::from_raw_parts_mut(ut.as_mut_ptr() as *mut u8, DIM as usize * 4)
                    })?;
                    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
                    let mb_r = self.mb.host_ref();
                    println!(
                        "  [TRACE] L05 MOE top10={:?} hc={} cc={} | y_hot+cold_n={:.4} y_cold_n={:.4} y_cold0..3={:?} u_sh_n={:.4} u_tot_n={:.4} u_tot0..3={:?}",
                        &mb_r.topk_ids[..10], mb_r.hot_count, mb_r.cold_count,
                        norm(&yh), norm(&yc), &yc[..3], norm(&us), norm(&ut), &ut[..3]
                    );
                    let mut norms = [0.0f32; 3];
                    for (si, rb) in [&self.r0, &self.r1, &self.r2].iter().enumerate() {
                        let mut v = vec![0.0f32; DIM as usize];
                        rb.copy_d2h(unsafe {
                            std::slice::from_raw_parts_mut(
                                v.as_mut_ptr() as *mut u8,
                                DIM as usize * 4,
                            )
                        })?;
                        norms[si] = norm(&v);
                    }
                    println!("  [TRACE] L05 post-MoE R={norms:?}");
                }
            }
            if let Some(bb) = self.bisect_buf.as_mut() {
                let dst = unsafe { bb.as_mut_f32().add(bslot * DIM as usize) };
                add_inplace(dst, self.r0.as_f32(), DIM, &self.stream)?;
            }
        }

        if track_stats {
            self.zipf.cold_per_token.push(token_cold_sum);
        }

        // Final wide residual readout + RMSNorm + LM Head
        let rl = self.weights.get("wide_residual_readout.read_logit")?;
        let nw = self.weights.get("norm.weight")?;
        let lm = self.weights.get("output.weight")?;
        wide_read_only(
            self.r0.as_f32(),
            self.r1.as_f32(),
            self.r2.as_f32(),
            rl.as_f32(),
            DIM,
            self.x_buf.as_mut_f32(),
            &self.stream,
        )?;
        rmsnorm_inplace(
            self.x_buf.as_mut_f32(),
            nw.as_f32(),
            NORM_EPS,
            DIM,
            &self.stream,
        )?;
        run_linear(
            lm,
            self.x_buf.as_f32(),
            self.logits.as_mut_f32(),
            false,
            false,
            &self.stream,
        )?;
        argmax_f32(
            self.logits.as_f32(),
            VOCAB_SIZE as i32,
            self.argmax_idx.as_mut_ptr() as *mut i32,
            self.argmax_val.as_mut_f32(),
            &self.stream,
        )?;
        self.stream.sync()?;

        if self.profiling {
            self.components[7] += stamp.elapsed().as_secs_f64() * 1000.;
        }
        if self.profiling {
            self.components[3] = self.measure_w2()?;
        }
        let mut idx_bytes = [0u8; 4];
        self.argmax_idx.copy_d2h(&mut idx_bytes)?;
        Ok(i32::from_le_bytes(idx_bytes) as u32)
    }

    /// Captures the full 44-layer decode step (short and DSA variants) into `n_segments` static HIP
    /// graphs with Shortcut MoE async mailbox dispatch/wait kernels baked in.
    pub fn capture_graphs(&mut self, n_segments: usize) -> Result<(), EngineError> {
        if let Some(win) = &mut self.window {win.graphs.clear(); win.mqa_graphs.clear();}
        self.graph_segs.clear();
        self.long_graphs.clear();
        self.chunk_graphs.clear();
        if n_segments == 0 {
            return Ok(());
        }
        self.capture_variant(n_segments, false, false, false)?;
        if self.max_ctx > 2048 {
            self.capture_variant(n_segments, true, false, false)?;
        }
        Ok(())
    }

    pub fn capture_prefill(&mut self, n_segments: usize) -> Result<(), EngineError> {
        if self.chunk_enabled
            && self.fast
            && self.sparse
            && !self.replay
            && n_segments > 0
            && self.bisect_buf.is_none()
            && self.snapshot.is_empty()
        {
            self.chunk_graphs.clear();
            self.capture_variant(n_segments, true, true, false)?;
        }
        Ok(())
    }

    fn capture_variant(
        &mut self,
        n_segments: usize,
        long: bool,
        batch: bool,
        window: bool,
    ) -> Result<(), EngineError> {
        let n_seg = n_segments.clamp(1, 44);
        let active_layers: Vec<usize> = (0..72)
            .filter(|l| {
                DENSE_FFN_LAYERS.contains(l)
                    || GDP_ONLY_LAYERS.contains(l)
                    || GDP_MOE_LAYERS.contains(l)
                    || MQA_MOE_LAYERS.contains(l)
            })
            .collect();
        let chunk = (active_layers.len() + n_seg - 1) / n_seg;
        let mut moe_seq = 0u32;

        self.stream.sync()?;
        for (si, layer_chunk) in active_layers.chunks(chunk).enumerate() {
            let is_first = si == 0;
            let is_last = si + 1 == active_layers.chunks(chunk).len();
            let seg_start_seq = moe_seq + 1;

            HipGraph::begin_capture(&self.stream)?;
            let guard = batch.then(crate::ffi::ChunkCapture::begin);
            if is_first {
                let emb = self.weights.get("tok_embeddings.weight")?;
                embed_lookup_mxfp4_dev(
                    emb.ptr,
                    emb.scale_ptr(),
                    if batch {
                        self.context.as_ptr().wrapping_add(8).cast()
                    } else {
                        self.step_params.dev_tok_ptr()
                    },
                    DIM,
                    self.r0.as_mut_f32(),
                    self.r1.as_mut_f32(),
                    self.r2.as_mut_f32(),
                    &self.stream,
                )?;
            }

            for &l in layer_chunk {
                let is_dense = DENSE_FFN_LAYERS.contains(&l);
                let is_gdp_only = GDP_ONLY_LAYERS.contains(&l);
                let is_gdp_moe = GDP_MOE_LAYERS.contains(&l);
                let is_mqa_moe = MQA_MOE_LAYERS.contains(&l);

                if is_dense {
                    let fr = self
                        .weights
                        .get(&format!("layers.{l}.ffn_connection.reader.read_logit"))?;
                    let fw = self
                        .weights
                        .get(&format!("layers.{l}.ffn_connection.writer.write_logit"))?;
                    let fret = self.weights.get(&format!(
                        "layers.{l}.ffn_connection.writer.discount.retention_logit"
                    ))?;
                    let fnw = self.weights.get(&format!("layers.{l}.ffn_norm.weight"))?;
                    let w1 = self.weights.get(&format!("layers.{l}.ffn.ffn.w1.weight"))?;
                    let w2 = self.weights.get(&format!("layers.{l}.ffn.ffn.w2.weight"))?;
                    wide_read_rmsnorm(
                        self.r0.as_f32(),
                        self.r1.as_f32(),
                        self.r2.as_f32(),
                        fr.as_f32(),
                        fnw.as_f32(),
                        NORM_EPS,
                        DIM,
                        self.x_buf.as_mut_f32(),
                        &self.stream,
                    )?;
                    run_linear(
                        w1,
                        self.x_buf.as_f32(),
                        self.h_dense.as_mut_f32(),
                        true,
                        false,
                        &self.stream,
                    )?;
                    run_linear(
                        w2,
                        self.h_dense.as_f32(),
                        self.u_buf.as_mut_f32(),
                        false,
                        false,
                        &self.stream,
                    )?;
                    wide_write(
                        self.r0.as_mut_f32(),
                        self.r1.as_mut_f32(),
                        self.r2.as_mut_f32(),
                        self.u_buf.as_f32(),
                        fw.as_f32(),
                        fret.as_f32(),
                        MAX_FORGET,
                        DIM,
                        &self.stream,
                    )?;
                    continue;
                }

                let has_moe = is_gdp_moe || is_mqa_moe;
                let mut cur_seq = 0u32;
                let mut active_mp = 0usize;
                if has_moe {
                    let mp = moe_slot(l).unwrap();
                    active_mp = mp;
                    moe_seq += 1;
                    cur_seq = moe_seq;

                    let sr = self
                        .weights
                        .get(&format!("layers.{l}.shortcut_moe_reader.read_logit"))?;
                    let sn = self
                        .weights
                        .get(&format!("layers.{l}.shortcut_moe_pre_norm.weight"))?;
                    let gate = self.weights.get(&format!("layers.{l}.gate.weight"))?;
                    let rbias = self.weights.get(&format!("layers.{l}.router_biases"))?;
                    let down = self
                        .weights
                        .get(&format!("layers.{l}.routed_expert_down_proj.weight"))?;

                    wide_read_rmsnorm(
                        self.r0.as_f32(),
                        self.r1.as_f32(),
                        self.r2.as_f32(),
                        sr.as_f32(),
                        sn.as_f32(),
                        NORM_EPS,
                        DIM,
                        self.x_buf.as_mut_f32(),
                        &self.stream,
                    )?;
                    run_linear(
                        gate,
                        self.x_buf.as_f32(),
                        self.moe_gate_logits.as_mut_f32(),
                        false,
                        false,
                        &self.stream,
                    )?;
                    run_linear(
                        down,
                        self.x_buf.as_f32(),
                        self.moe_z.as_mut_f32(),
                        false,
                        false,
                        &self.stream,
                    )?;
                    let mailbox = if window {
                        self.window.as_mut().unwrap().mailbox()
                    } else {
                        self.mb.dev_ptr()
                    };
                    crate::ffi::check(unsafe { crate::ffi::nce_router_topk10_cpu_dispatch(
                        self.moe_gate_logits.as_f32(),
                        rbias.as_f32(),
                        self.weights.expert_to_slot_gpu[mp].as_ptr() as *const i16,
                        self.moe_z.as_f32(),
                        mailbox,
                        mp as u32,
                        cur_seq,
                        self.moe_hot_slots.as_mut_ptr() as *mut i32,
                        self.moe_hot_weights.as_mut_f32(),
                        self.moe_hot_count.as_mut_ptr() as *mut u32,
                        self.stream.raw(),
                    ) })?;
                }

                let ar = self.weights.get(&format!(
                    "layers.{l}.attention_connection.reader.read_logit"
                ))?;
                let aw = self.weights.get(&format!(
                    "layers.{l}.attention_connection.writer.write_logit"
                ))?;
                let aret = self.weights.get(&format!(
                    "layers.{l}.attention_connection.writer.discount.retention_logit"
                ))?;
                let anw = self
                    .weights
                    .get(&format!("layers.{l}.attention_norm.weight"))?;
                wide_read_rmsnorm(
                    self.r0.as_f32(),
                    self.r1.as_f32(),
                    self.r2.as_f32(),
                    ar.as_f32(),
                    anw.as_f32(),
                    NORM_EPS,
                    DIM,
                    self.x_buf.as_mut_f32(),
                    &self.stream,
                )?;

                if is_gdp_only || is_gdp_moe {
                    let gs = gdp_slot(l).unwrap();
                    let wq = self
                        .weights
                        .get(&format!("layers.{l}.attention.wq.weight"))?;
                    let wk = self
                        .weights
                        .get(&format!("layers.{l}.attention.wk.weight"))?;
                    let wv = self
                        .weights
                        .get(&format!("layers.{l}.attention.wv.weight"))?;
                    let wb = self
                        .weights
                        .get(&format!("layers.{l}.attention.w_beta.weight"))?;
                    let wd = self
                        .weights
                        .get(&format!("layers.{l}.attention.w_decay.weight"))?;
                    let wog = self
                        .weights
                        .get(&format!("layers.{l}.attention.wo_gate.weight"))?;
                    let wo = self
                        .weights
                        .get(&format!("layers.{l}.attention.wo.weight"))?;
                    let cqw = self
                        .weights
                        .get(&format!("layers.{l}.attention.q_conv1d.weight"))?;
                    let ckw = self
                        .weights
                        .get(&format!("layers.{l}.attention.k_conv1d.weight"))?;
                    let cvw = self
                        .weights
                        .get(&format!("layers.{l}.attention.v_conv1d.weight"))?;
                    let alog = self
                        .weights
                        .get(&format!("layers.{l}.attention.decay.A_log"))?;
                    let dtb = self
                        .weights
                        .get(&format!("layers.{l}.attention.decay.dt_bias"))?;
                    let onw = self
                        .weights
                        .get(&format!("layers.{l}.attention.o_norm.weight"))?;
                    if self.fast {
                        crate::ffi::gdp_inputs(
                            [wq, wk, wv, wb, wd, wog],
                            self.x_buf.as_f32(),
                            [
                                self.gdp_q.as_mut_f32(),
                                self.gdp_k.as_mut_f32(),
                                self.gdp_v.as_mut_f32(),
                                self.gdp_beta.as_mut_f32(),
                                self.gdp_dec.as_mut_f32(),
                                self.gdp_og.as_mut_f32(),
                            ],
                            is_gdp_only,
                            &self.stream,
                        )?;
                    } else {
                        run_linear(
                            wq,
                            self.x_buf.as_f32(),
                            self.gdp_q.as_mut_f32(),
                            false,
                            false,
                            &self.stream,
                        )?;
                        run_linear(
                            wk,
                            self.x_buf.as_f32(),
                            self.gdp_k.as_mut_f32(),
                            false,
                            false,
                            &self.stream,
                        )?;
                        run_linear(
                            wv,
                            self.x_buf.as_f32(),
                            self.gdp_v.as_mut_f32(),
                            false,
                            false,
                            &self.stream,
                        )?;
                        run_linear(
                            wb,
                            self.x_buf.as_f32(),
                            self.gdp_beta.as_mut_f32(),
                            false,
                            false,
                            &self.stream,
                        )?;
                        run_linear(
                            wd,
                            self.x_buf.as_f32(),
                            self.gdp_dec.as_mut_f32(),
                            false,
                            false,
                            &self.stream,
                        )?;
                        run_linear(
                            wog,
                            self.x_buf.as_f32(),
                            self.gdp_og.as_mut_f32(),
                            false,
                            false,
                            &self.stream,
                        )?;
                    }
                    gdp_decode_step_fp32(
                        self.gdp_q.as_f32(),
                        self.gdp_k.as_f32(),
                        self.gdp_v.as_f32(),
                        self.gdp_cq[gs].as_mut_f32(),
                        self.gdp_ck[gs].as_mut_f32(),
                        self.gdp_cv[gs].as_mut_f32(),
                        cqw.as_f32(),
                        ckw.as_f32(),
                        cvw.as_f32(),
                        self.gdp_beta.as_f32(),
                        self.gdp_dec.as_f32(),
                        alog.as_f32(),
                        dtb.as_f32(),
                        self.gdp_og.as_f32(),
                        onw.as_f32(),
                        self.gdp_states[gs].as_mut_f32(),
                        self.gdp_y.as_mut_f32(),
                        if !window
                            && self.hybrid.is_none()
                            && self.fast
                            && self.sparse
                            && is_gdp_moe
                        {
                            let bank = &self.weights.hot_banks[active_mp];
                            Some([
                                bank.w1p.as_ptr(),
                                bank.w1s.as_ptr(),
                                self.moe_hot_slots.as_ptr(),
                                self.moe_hot_count.as_ptr(),
                                self.moe_z.as_ptr(),
                                self.moe_h_batch.as_mut_ptr(),
                                if self.sparse {
                                    self.nz.as_mut_ptr()
                                } else {
                                    std::ptr::null()
                                },
                            ])
                        } else {
                            None
                        },
                        &self.stream,
                    )?;
                    run_linear(
                        wo,
                        self.gdp_y.as_f32(),
                        self.u_buf.as_mut_f32(),
                        false,
                        false,
                        &self.stream,
                    )?;
                } else {
                    let ms = mqa_slot(l).unwrap();
                    let wq = self
                        .weights
                        .get(&format!("layers.{l}.attention.wq.weight"))?;
                    let wk = self
                        .weights
                        .get(&format!("layers.{l}.attention.wk.weight"))?;
                    let wv = self
                        .weights
                        .get(&format!("layers.{l}.attention.wv.weight"))?;
                    let wo = self
                        .weights
                        .get(&format!("layers.{l}.attention.wo.weight"))?;
                    let qin_w = self
                        .weights
                        .get(&format!("layers.{l}.attention.indexer.q_input_norm.weight"))?;
                    let qin_b = self
                        .weights
                        .get(&format!("layers.{l}.attention.indexer.q_input_norm.bias"))?;
                    let iwq = self
                        .weights
                        .get(&format!("layers.{l}.attention.indexer.wq_b.weight"))?;
                    let iwk = self
                        .weights
                        .get(&format!("layers.{l}.attention.indexer.wk.weight"))?;
                    let iwp = self
                        .weights
                        .get(&format!("layers.{l}.attention.indexer.weights_proj.weight"))?;
                    let kn_w = self
                        .weights
                        .get(&format!("layers.{l}.attention.indexer.k_norm.weight"))?;
                    let kn_b = self
                        .weights
                        .get(&format!("layers.{l}.attention.indexer.k_norm.bias"))?;
                    let d_pos = if long {
                        self.context.as_ptr().cast::<i32>()
                    } else {
                        self.step_params.dev_pos_ptr()
                    };
                    run_linear(
                        wq,
                        self.x_buf.as_f32(),
                        self.mqa_q.as_mut_f32(),
                        false,
                        false,
                        &self.stream,
                    )?;
                    run_linear(
                        wk,
                        self.x_buf.as_f32(),
                        self.mqa_k.as_mut_f32(),
                        false,
                        false,
                        &self.stream,
                    )?;
                    run_linear(
                        wv,
                        self.x_buf.as_f32(),
                        self.mqa_v.as_mut_f32(),
                        false,
                        false,
                        &self.stream,
                    )?;
                    kv_append_fp8_dev(
                        self.mqa_k.as_f32(),
                        self.kv_k_fp8[ms].as_mut_ptr(),
                        self.kv_ks[ms].as_mut_f32(),
                        d_pos,
                        256,
                        &self.stream,
                    )?;
                    kv_append_fp8_dev(
                        self.mqa_v.as_f32(),
                        self.kv_v_fp8[ms].as_mut_ptr(),
                        self.kv_vs[ms].as_mut_f32(),
                        d_pos,
                        256,
                        &self.stream,
                    )?;
                    layernorm(
                        self.x_buf.as_f32(),
                        qin_w.as_f32(),
                        qin_b.as_f32(),
                        DSA_EPS,
                        DIM,
                        self.mqa_qi_norm.as_mut_f32(),
                        &self.stream,
                    )?;
                    run_linear(
                        iwq,
                        self.mqa_qi_norm.as_f32(),
                        self.mqa_qi.as_mut_f32(),
                        false,
                        false,
                        &self.stream,
                    )?;
                    run_linear(
                        iwp,
                        self.x_buf.as_f32(),
                        self.mqa_wi.as_mut_f32(),
                        false,
                        false,
                        &self.stream,
                    )?;
                    scale_inplace(self.mqa_wi.as_mut_f32(), 0.5, 4, &self.stream)?;
                    run_linear(
                        iwk,
                        self.x_buf.as_f32(),
                        self.mqa_ki.as_mut_f32(),
                        false,
                        false,
                        &self.stream,
                    )?;
                    layernorm(
                        self.mqa_ki.as_f32(),
                        kn_w.as_f32(),
                        kn_b.as_f32(),
                        DSA_EPS,
                        128,
                        self.mqa_ki.as_mut_f32(),
                        &self.stream,
                    )?;
                    kv_append_fp8_dev(
                        self.mqa_ki.as_f32(),
                        self.idx_k_fp8[ms].as_mut_ptr(),
                        self.idx_ks[ms].as_mut_f32(),
                        d_pos,
                        128,
                        &self.stream,
                    )?;
                    if long {
                        crate::ffi::dsa_dynamic(
                            self.mqa_qi.as_f32(),
                            self.mqa_wi.as_f32(),
                            self.idx_k_fp8[ms].as_ptr(),
                            self.idx_ks[ms].as_f32(),
                            self.mqa_scores.as_mut_f32(),
                            self.mqa_scratch.as_mut_ptr().cast(),
                            self.mqa_topk.as_mut_ptr().cast(),
                            d_pos.wrapping_add(1),
                            self.max_ctx as i32,
                            &self.stream,
                        )?;
                    } else {
                        write_seq_indices_dev(
                            self.mqa_topk.as_mut_ptr().cast(),
                            d_pos,
                            &self.stream,
                        )?;
                    }
                    sparse_mqa_fused16_fp8_dev(
                        self.mqa_q.as_f32(),
                        self.kv_k_fp8[ms].as_ptr(),
                        self.kv_ks[ms].as_f32(),
                        self.kv_v_fp8[ms].as_ptr(),
                        self.kv_vs[ms].as_f32(),
                        self.mqa_topk.as_ptr() as *const i32,
                        self.mqa_partials.as_mut_f32(),
                        self.mqa_out.as_mut_f32(),
                        d_pos,
                        &self.stream,
                    )?;
                    run_linear(
                        wo,
                        self.mqa_out.as_f32(),
                        self.u_buf.as_mut_f32(),
                        false,
                        false,
                        &self.stream,
                    )?;
                }
                wide_write(
                    self.r0.as_mut_f32(),
                    self.r1.as_mut_f32(),
                    self.r2.as_mut_f32(),
                    self.u_buf.as_f32(),
                    aw.as_f32(),
                    aret.as_f32(),
                    MAX_FORGET,
                    DIM,
                    &self.stream,
                )?;

                if has_moe {
                    let fr = self
                        .weights
                        .get(&format!("layers.{l}.ffn_connection.reader.read_logit"))?;
                    let fw = self
                        .weights
                        .get(&format!("layers.{l}.ffn_connection.writer.write_logit"))?;
                    let fret = self.weights.get(&format!(
                        "layers.{l}.ffn_connection.writer.discount.retention_logit"
                    ))?;
                    let fnw = self.weights.get(&format!("layers.{l}.ffn_norm.weight"))?;
                    let sw1 = self
                        .weights
                        .get(&format!("layers.{l}.shared_experts.w1.weight"))?;
                    let sw2 = self
                        .weights
                        .get(&format!("layers.{l}.shared_experts.w2.weight"))?;
                    let up = self
                        .weights
                        .get(&format!("layers.{l}.routed_expert_up_proj.weight"))?;
                    let lnorm = self
                        .weights
                        .get(&format!("layers.{l}.routed_expert_norm.weight"))?;

                    wide_read_rmsnorm(
                        self.r0.as_f32(),
                        self.r1.as_f32(),
                        self.r2.as_f32(),
                        fr.as_f32(),
                        fnw.as_f32(),
                        NORM_EPS,
                        DIM,
                        self.x_buf.as_mut_f32(),
                        &self.stream,
                    )?;
                    run_linear(
                        sw1,
                        self.x_buf.as_f32(),
                        self.h_dense.as_mut_f32(),
                        true,
                        false,
                        &self.stream,
                    )?;
                    run_linear(
                        sw2,
                        self.h_dense.as_f32(),
                        self.moe_u_shared.as_mut_f32(),
                        false,
                        false,
                        &self.stream,
                    )?;

                    if window {
                        // Pause before expert normalization. Window-wide WMMA passes
                        // compute both hot MXFP4 and cold FWHT64 residuals in router order.
                        self.window
                            .as_mut()
                            .unwrap()
                            .graphs
                            .push(HipGraph::end_and_instantiate(&self.stream)?);
                        HipGraph::begin_capture(&self.stream)?;
                    } else {
                        self.hot(
                            active_mp,
                            if self.hybrid.is_none() && self.fast && self.sparse && is_gdp_moe {
                                2
                            } else {
                                0
                            },
                            cur_seq,
                        )?;
                    }
                    rmsnorm_inplace(
                        self.moe_y_hot.as_mut_f32(),
                        lnorm.as_f32(),
                        NORM_EPS,
                        LATENT_DIM as i32,
                        &self.stream,
                    )?;
                    run_linear(
                        up,
                        self.moe_y_hot.as_f32(),
                        self.u_buf.as_mut_f32(),
                        false,
                        false,
                        &self.stream,
                    )?;
                    add_inplace(
                        self.u_buf.as_mut_f32(),
                        self.moe_u_shared.as_f32(),
                        DIM,
                        &self.stream,
                    )?;
                    wide_write(
                        self.r0.as_mut_f32(),
                        self.r1.as_mut_f32(),
                        self.r2.as_mut_f32(),
                        self.u_buf.as_f32(),
                        fw.as_f32(),
                        fret.as_f32(),
                        MAX_FORGET,
                        DIM,
                        &self.stream,
                    )?;
                }
                if let Some(bb) = self.bisect_buf.as_mut() {
                    let bslot = (0..l)
                        .filter(|x| {
                            DENSE_FFN_LAYERS.contains(x)
                                || GDP_ONLY_LAYERS.contains(x)
                                || GDP_MOE_LAYERS.contains(x)
                                || MQA_MOE_LAYERS.contains(x)
                        })
                        .count();
                    let dst = unsafe { bb.as_mut_f32().add(bslot * DIM as usize) };
                    add_inplace(dst, self.r0.as_f32(), DIM, &self.stream)?;
                }
            }

            drop(guard);
            if is_last {
                if window {
                    self.window.as_mut().unwrap().graphs.push(
                        HipGraph::end_and_instantiate(&self.stream)?);
                    HipGraph::begin_capture(&self.stream)?;
                }
                let rl = self.weights.get("wide_residual_readout.read_logit")?;
                let nw = self.weights.get("norm.weight")?;
                let lm = self.weights.get("output.weight")?;
                wide_read_only(
                    self.r0
                        .as_f32()
                        .wrapping_add(if batch { 31 * 3072 } else { 0 }),
                    self.r1
                        .as_f32()
                        .wrapping_add(if batch { 31 * 3072 } else { 0 }),
                    self.r2
                        .as_f32()
                        .wrapping_add(if batch { 31 * 3072 } else { 0 }),
                    rl.as_f32(),
                    DIM,
                    self.x_buf.as_mut_f32(),
                    &self.stream,
                )?;
                rmsnorm_inplace(
                    self.x_buf.as_mut_f32(),
                    nw.as_f32(),
                    NORM_EPS,
                    DIM,
                    &self.stream,
                )?;
                run_linear(
                    lm,
                    self.x_buf.as_f32(),
                    self.logits.as_mut_f32(),
                    false,
                    false,
                    &self.stream,
                )?;
                argmax_f32(
                    self.logits.as_f32(),
                    VOCAB_SIZE as i32,
                    self.step_params.dev_argmax_idx_ptr(),
                    self.step_params.dev_argmax_val_ptr(),
                    &self.stream,
                )?;
            }

            let graph = HipGraph::end_and_instantiate(&self.stream)?;
            if window {
                self.window.as_mut().unwrap().graphs.push(graph);
                continue;
            }
            let seg_end_seq = moe_seq;
            let dst = if batch {
                &mut self.chunk_graphs
            } else if long {
                &mut self.long_graphs
            } else {
                &mut self.graph_segs
            };
            dst.push((graph, seg_start_seq, seg_end_seq));
        }
        Ok(())
    }

    /// Process a full causal chunk, or a short tail using the decode graph.
    pub fn has_prefill_graph(&self) -> bool {
        !self.chunk_graphs.is_empty()
    }

    pub fn has_window(&self) -> bool {
        self.window
            .as_ref()
            .is_some_and(|w| !w.graphs.is_empty())
    }

    pub fn prefill_chunk(&mut self, ids: &[u32], pos: usize) -> Result<u32, EngineError> {
        if ids.is_empty()
            || ids.len() > 32
            || pos.saturating_add(ids.len()) > self.max_ctx
            || ids.iter().any(|&v| v as usize >= VOCAB_SIZE)
        {
            return Err(EngineError::Invalid(
                "invalid prefill range or token".into(),
            ));
        }
        if ids.len() != 32 || self.chunk_graphs.is_empty() {
            let mut last = 0;
            for (i, &id) in ids.iter().enumerate() {
                last = self.step_token_graph(id, pos + i, false)?;
            }
            return Ok(last);
        }
        self.mb.reset();
        let data = &mut self.step_params.host_mut().context;
        data[..4].copy_from_slice(&(pos as i32).to_ne_bytes());
        data[4..8].copy_from_slice(&((pos + 1) as i32).to_ne_bytes());
        for (dst, id) in data[8..].chunks_exact_mut(4).zip(ids) {
            dst.copy_from_slice(&id.to_ne_bytes());
        }
        self.context.copy_h2d_at(0, data, &self.stream)?;
        for (graph, first, last) in &self.chunk_graphs {
            graph.launch(&self.stream)?;
            let _ = stream_query(&self.stream);
            if first <= last {
                self.cpu_pool
                    .serve_chunk(&self.mb, *first, *last, &self.weights.cold_ptrs);
            }
        }
        self.stream.sync()?;
        Ok(self.step_params.host_ref().argmax_idx as u32)
    }

    /// Production Stage 2.6b zero-bubble async decode step using segmented static HIP graphs
    /// and the unified pinned 5-core `[2, 4, 6, 8, 10]` AVX-512 VNNI mailbox server.
    pub fn step_token_graph(
        &mut self,
        token_id: u32,
        pos: usize,
        track_stats: bool,
    ) -> Result<u32, EngineError> {
        if pos >= self.max_ctx {
            return Err(EngineError::Invalid("context exceeded".into()));
        }
        if self.graph_segs.is_empty() {
            return self.step_token(token_id, pos, track_stats);
        }
        self.mb.host_ref().req_seq.store(0, Ordering::Release);
        self.mb.host_ref().ack_seq.store(0, Ordering::Release);
        {
            let p = self.step_params.host_mut();
            p.token_id = token_id;
            p.pos = pos as i32;
        }
        let mut tok_cold = 0usize;
        let graphs = if pos >= 2048 {
            let p = self.step_params.host_mut();
            p.context[..4].copy_from_slice(&(pos as i32).to_ne_bytes());
            p.context[4..8].copy_from_slice(&((pos + 1) as i32).to_ne_bytes());
            self.context.copy_h2d_at(0, &p.context[..8], &self.stream)?;
            &self.long_graphs
        } else {
            &self.graph_segs
        };
        for (graph, s_seq, e_seq) in graphs {
            graph.launch(&self.stream)?;
            let _ = stream_query(&self.stream);
            if !self.replay && *s_seq <= *e_seq {
                let (hc, cc, tc) = self.cpu_pool.serve_mailbox_range(
                    &self.mb,
                    *s_seq,
                    *e_seq,
                    &self.weights.cold_ptrs,
                    self.col_tiled_cold,
                    track_stats,
                    &mut self.zipf.counts,
                );
                if track_stats {
                    self.zipf.total_hot += hc;
                    self.zipf.total_cold += cc;
                    tok_cold += tc;
                }
            }
        }
        self.stream.sync()?;
        if track_stats {
            self.zipf.cold_per_token.push(tok_cold);
        }
        Ok(self.step_params.host_ref().argmax_idx as u32)
    }

    pub fn readout_hidden(&self, dst: *mut f32) -> Result<(), EngineError> {
        let rl = self.weights.get("wide_residual_readout.read_logit")?;
        wide_read_only(
            self.r0.as_f32(),
            self.r1.as_f32(),
            self.r2.as_f32(),
            rl.as_f32(),
            DIM,
            dst,
            &self.stream,
        )
    }

    pub fn seed_kv_for_sweep(&mut self, upto_pos: usize) -> Result<(), EngineError> {
        let n = upto_pos.min(self.max_ctx);
        if n == 0 {
            return Ok(());
        }
        // Valid FP8 E4M3 small values (~0x30 = 0.25) and positive finite scales.
        let kv_bytes = vec![0x30u8; 4096 * 256];
        let idx_bytes = vec![0x30u8; 4096 * 128];
        let scales: Vec<u8> = (0..4096).flat_map(|_| 0.01f32.to_le_bytes()).collect();
        for ms in 0..N_MQA {
            let mut pos = 0usize;
            while pos < n {
                let chunk = (n - pos).min(4096);
                self.kv_k_fp8[ms].copy_h2d_at(pos * 256, &kv_bytes[..chunk * 256], &self.stream)?;
                self.kv_v_fp8[ms].copy_h2d_at(pos * 256, &kv_bytes[..chunk * 256], &self.stream)?;
                self.idx_k_fp8[ms].copy_h2d_at(
                    pos * 128,
                    &idx_bytes[..chunk * 128],
                    &self.stream,
                )?;
                self.kv_ks[ms].copy_h2d_at(pos * 4, &scales[..chunk * 4], &self.stream)?;
                self.kv_vs[ms].copy_h2d_at(pos * 4, &scales[..chunk * 4], &self.stream)?;
                self.idx_ks[ms].copy_h2d_at(pos * 4, &scales[..chunk * 4], &self.stream)?;
                pos += chunk;
            }
        }
        self.stream.sync()
    }

    pub fn measure_mqa_at_pos(&mut self, seq_len: usize) -> Result<(f64, f64), EngineError> {
        let mut dsa_ms = 0.0f64;
        let mut mqa_ms = 0.0f64;
        self.stream.sync()?;
        for ms in 0..N_MQA {
            let n_sel = if seq_len <= 2048 {
                write_seq_indices(
                    self.mqa_topk.as_mut_ptr() as *mut i32,
                    seq_len as i32,
                    &self.stream,
                )?;
                seq_len
            } else {
                let t0 = std::time::Instant::now();
                dsa_indexer_score_fp8(
                    self.mqa_qi.as_f32(),
                    self.mqa_wi.as_f32(),
                    self.idx_k_fp8[ms].as_ptr(),
                    self.idx_ks[ms].as_f32(),
                    self.mqa_scores.as_mut_f32(),
                    self.mqa_scratch.as_mut_ptr().cast(),
                    seq_len as i32,
                    &self.stream,
                )?;
                dsa_topk_2048_multiblock(
                    self.mqa_scores.as_f32(),
                    self.mqa_topk.as_mut_ptr() as *mut i32,
                    self.mqa_scratch.as_mut_ptr() as *mut u32,
                    seq_len as i32,
                    2048,
                    &self.stream,
                )?;
                self.stream.sync()?;
                dsa_ms += t0.elapsed().as_secs_f64() * 1e3;
                2048
            };
            let t1 = std::time::Instant::now();
            sparse_mqa_fused16_fp8(
                self.mqa_q.as_f32(),
                self.kv_k_fp8[ms].as_ptr(),
                self.kv_ks[ms].as_f32(),
                self.kv_v_fp8[ms].as_ptr(),
                self.kv_vs[ms].as_f32(),
                self.mqa_topk.as_ptr() as *const i32,
                self.mqa_partials.as_mut_f32(),
                self.mqa_out.as_mut_f32(),
                n_sel as i32,
                &self.stream,
            )?;
            self.stream.sync()?;
            mqa_ms += t1.elapsed().as_secs_f64() * 1e3;
        }
        Ok((dsa_ms, mqa_ms))
    }

    pub fn logits_d2h(&self) -> Result<Vec<f32>, EngineError> {
        let mut host = vec![0.0f32; VOCAB_SIZE];
        self.read_logits(&mut host)?;
        Ok(host)
    }

    pub fn read_logits(&self, host: &mut [f32]) -> Result<(), EngineError> {
        if host.len() != VOCAB_SIZE {
            return Err(EngineError::Invalid("invalid logit buffer length".into()));
        }
        let dst =
            unsafe { std::slice::from_raw_parts_mut(host.as_mut_ptr() as *mut u8, VOCAB_SIZE * 4) };
        self.logits.copy_d2h(dst)
    }

    pub fn topk_logits(&self, k: usize) -> Result<Vec<(u32, f32)>, EngineError> {
        let mut host = vec![0.0f32; VOCAB_SIZE];
        let dst =
            unsafe { std::slice::from_raw_parts_mut(host.as_mut_ptr() as *mut u8, VOCAB_SIZE * 4) };
        self.logits.copy_d2h(dst)?;
        let mut idxs: Vec<usize> = (0..VOCAB_SIZE).collect();
        idxs.select_nth_unstable_by(k.min(VOCAB_SIZE - 1), |&a, &b| {
            host[b]
                .partial_cmp(&host[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut top: Vec<(u32, f32)> = idxs[..k].iter().map(|&i| (i as u32, host[i])).collect();
        top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        Ok(top)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hot_w2_zeroskip_real_layer5() -> Result<(), EngineError> {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/nemochonk-nano-95b-fwht64.nchonk");
        crate::cpu_pool::pin_current_thread_to_cpu(0);
        crate::cpu_pool::elevate_current_thread_priority();
        crate::ffi::init_device()?;
        hybrid::scalar_parity()?;
        let mut m = LoadedModel::load_prefill(&path, 4096, true)?;
        m.set_fast_path(true, true)?;
        m.profiling = true;
        let mut token = 1;
        for pos in 0..4 {
            token = m.step_token(token, pos, false)?;
        }
        println!(
            "[measured] layer5 samples={} max_abs_err={:e} differing_outputs={}",
            m.compared, m.max_err, m.bit_diff
        );
        assert!(m.compared > 0 && m.max_err <= 1e-5 && m.bit_diff == 0);
        // Share one model load with the long-context selection regression.
        let tok = nemochonk_tokenizer::TekkenTokenizer::from_file(Path::new(
            concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/tekken.json"),
        ))
        .unwrap();
        let ids = tok.encode(include_str!("../../../docs/architecture_verified.md"), true);
        m.reset_state()?;
        m.profiling = false;
        // Release the isolated W2 replay buffers before capturing prefill.
        m.set_fast_path(true, true)?;
        m.capture_graphs(8)?;
        m.capture_prefill(8)?;
        assert!(!m.chunk_graphs.is_empty());
        let snapshot = |m: &LoadedModel| -> Result<Vec<u8>, EngineError> {
            let mut out = Vec::new();
            for buf in m
                .gdp_states
                .iter()
                .chain(&m.gdp_cq)
                .chain(&m.gdp_ck)
                .chain(&m.gdp_cv)
                .chain(&m.kv_k_fp8)
                .chain(&m.kv_v_fp8)
                .chain(&m.kv_ks)
                .chain(&m.kv_vs)
                .chain(&m.idx_k_fp8)
                .chain(&m.idx_ks)
                .chain(std::iter::once(&m.logits))
            {
                let offset = out.len();
                out.resize(offset + buf.len, 0);
                buf.copy_d2h(&mut out[offset..])?;
            }
            Ok(out)
        };
        // Same initial unused KV tail for both runs.
        for (i, chunk) in ids[..128].chunks_exact(32).enumerate() {
            m.prefill_chunk(chunk, 32 * i)?;
        }
        let state = snapshot(&m)?;
        m.reset_state()?;
        let start = std::time::Instant::now();
        for (i, &id) in ids[..2052].iter().enumerate() {
            // The CPU oracle runs inside step_token, never inside a captured graph.
            if i >= 2048 {
                m.step_token(id, i, false)?;
            } else {
                m.step_token_graph(id, i, false)?;
            }
            if i == 127 {
                let other = snapshot(&m)?;
                let first = state.iter().zip(&other).position(|(a, b)| a != b);
                assert_eq!(first, None, "chunk GDP/KV/logits first differing byte");
                println!(
                    "[measured] chunk=32 vs single, 128 tokens: {} identical bytes",
                    state.len()
                );
            }
            if (i + 1) % 128 == 0 {
                println!(
                    "[DSA] progress={}/2052 rate={:.2} tok/s",
                    i + 1,
                    (i + 1) as f64 / start.elapsed().as_secs_f64()
                );
            }
        }
        println!("[measured] DSA top-2048 vs stable CPU selection: PASS 32/32");
        Ok(())
    }
}
