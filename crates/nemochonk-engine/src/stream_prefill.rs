//! Layer-major prompt windows. The pack remains the only backing store for
//! weights. Two bounded staging slabs alternate between DMA and computation.
use super::*;
use crate::ffi::{check, mem_get_info, HipEvent};
pub(super) fn pair_requested() -> bool {
    std::env::var("NCE_PAIR_JOBS").as_deref() == Ok("1")
}

const TILE: usize = 32;
const MAX: usize = 2048;
const COLD: usize = 355;
const SLAB: usize = 32;
const PAIR: usize = 2 * (786432 + 98304);

extern "C" {
    fn nce_window_supported() -> i32;
    fn nce_window_box(w: *mut u8) -> *mut u8;
    fn nce_window_init(w: *mut u8, map: *const i32, context: *const u32, tiles: i32) -> i32;
    fn nce_window_io(
        w: *mut u8,
        ctx: *mut u8,
        a: *mut f32,
        b: *mut f32,
        c: *mut f32,
        shared: *mut f32,
        hot: *mut f32,
        hot_slots: *const i32,
        hot_weights: *const f32,
        hot_count: *const u32,
        tile: i32,
        layer: i32,
        save: i32,
        s: *mut u8,
    ) -> i32;
    fn nce_window_hot_range(
        w: *mut u8,
        tmp: *mut u8,
        hidden: *mut u8,
        w1p: *const u8,
        w1s: *const u8,
        w2p: *const u8,
        w2s: *const u8,
        n: i32,
        hot_total: i32,
        start: i32,
        stop: i32,
        s: *mut u8,
    ) -> i32;
    fn nce_wdense_embed(
        wp: *const u8,
        ws: *const u8,
        tok_ids: *const u32,
        win_ptr: *mut u8,
        n_tokens: i32,
        stream: *mut u8,
    ) -> i32;
    fn nce_wdense_read_norm(
        win_ptr: *mut u8,
        read_logit: *const f32,
        norm_w: *const f32,
        eps: f32,
        out_fp16: *mut u8,
        n_tokens: i32,
        stream: *mut u8,
    ) -> i32;
    fn nce_wdense_write(
        win_ptr: *mut u8,
        u_fp16: *const u8,
        write_logit: *const f32,
        ret_logit: *const f32,
        max_forget: f32,
        n_tokens: i32,
        add_shared: i32,
        stream: *mut u8,
    ) -> i32;
    fn nce_wdense_norm_hot(
        win_ptr: *mut u8,
        norm_w: *const f32,
        eps: f32,
        out_fp16: *mut u8,
        n_tokens: i32,
        stream: *mut u8,
    ) -> i32;
    fn nce_wdense_transfer_r012(
        win_ptr: *mut u8,
        r0: *mut f32,
        r1: *mut f32,
        r2: *mut f32,
        offset: i32,
        save: i32,
        stream: *mut u8,
    ) -> i32;
    fn nce_wdense_gemm_mx(
        wp: *const u8,
        ws: *const u8,
        x_fp16: *const u8,
        y_out: *mut u8,
        w_fp16_scratch: *mut u8,
        n_tokens: i32,
        rows: i32,
        cols: i32,
        activate: i32,
        out_mode: i32,
        stream: *mut u8,
    ) -> i32;
    fn nce_wdense_gemm_q8(
        wq8: *const u8,
        x_fp16: *const u8,
        y_out: *mut u8,
        w_fp16_scratch: *mut u8,
        n_tokens: i32,
        rows: i32,
        cols: i32,
        out_mode: i32,
        stream: *mut u8,
    ) -> i32;
    fn nce_wdense_gdp(
        q_in: *const u8,
        k_in: *const u8,
        v_in: *const u8,
        cq: *mut f32,
        ck: *mut f32,
        cv: *mut f32,
        cqw: *const f32,
        ckw: *const f32,
        cvw: *const f32,
        beta: *const f32,
        decay: *const f32,
        a_log: *const f32,
        dt_bias: *const f32,
        og_in: *const u8,
        onw: *const f32,
        state: *mut f32,
        y_out: *mut u8,
        n_tokens: i32,
        stream: *mut u8,
    ) -> i32;
    fn nce_wdense_router(
        gate_logits: *const f32,
        router_biases: *const f32,
        expert_to_slot: *const i16,
        z_latent: *const f32,
        win_ptr: *mut u8,
        layer: i32,
        n_tokens: i32,
        stream: *mut u8,
    ) -> i32;
    fn nce_window_experts(
        w: *mut u8,
        tmp: *mut u8,
        hidden: *mut u8,
        bank: *const u8,
        n: i32,
        first: i32,
        end: i32,
        s: *mut u8,
    ) -> i32;
    fn nce_window_count_cold(w: *mut u8, counts_dev: *mut i32, n: i32, s: *mut u8) -> i32;
    fn nce_window_count_hot(
        w: *mut u8,
        counts_dev: *mut i32,
        hot_total: i32,
        n: i32,
        s: *mut u8,
    ) -> i32;
    fn nce_window_gather_rare(
        w: *mut u8,
        remap_dev: *const i32,
        n: i32,
        route_ids_dev: *mut i32,
        slots_dev: *mut i32,
        inputs_dev: *mut u8,
        count_dev: *mut i32,
        max_out: i32,
        s: *mut u8,
    ) -> i32;
    fn nce_window_experts_remap(
        w: *mut u8,
        tmp: *mut u8,
        hidden: *mut u8,
        bank: *const u8,
        remap_dev: *const i32,
        n: i32,
        first: i32,
        end: i32,
        s: *mut u8,
    ) -> i32;
    fn nce_window_scatter_cpu(
        tmp: *mut u8,
        route_ids_dev: *const i32,
        vals_dev: *const f32,
        n_routes: i32,
        s: *mut u8,
    ) -> i32;
    fn nce_window_combine(w: *mut u8, tmp: *mut u8, n: i32, s: *mut u8) -> i32;
}

const MAX_RARE: usize = 2048;

pub(super) struct Window {
    pub(super) graphs: Vec<HipGraph>,
    pub(super) mqa_graphs: Vec<HipGraph>,
    pub(super) dma: HipStream,
    pub(super) dma_done: [HipEvent; 2],
    pub(super) compute_done: [HipEvent; 2],
    pub(super) state: DeviceBuf,
    // None means a single 368 MiB arena. Legacy-only mode keeps small allocations.
    separate: Option<(DeviceBuf, DeviceBuf)>,
    pub(super) tok_dev: DeviceBuf,
    pub(super) counts_dev: DeviceBuf,
    pub(super) remap_dev: DeviceBuf,
    pub(super) rare_count_dev: DeviceBuf,
    pub(super) rare_ids_dev: DeviceBuf,
    pub(super) rare_slots_dev: DeviceBuf,
    pub(super) rare_in_dev: DeviceBuf,
    pub(super) rare_out_dev: DeviceBuf,
    pub(super) bank: [DeviceBuf; 2],
    pub(super) map: Vec<i32>,
    pub(super) slot_to_eid: Vec<[usize; COLD]>,
    pub(super) offsets: Vec<usize>,
}
impl Window {
    pub(super) fn mailbox(&mut self) -> *mut u8 {
        // Only the single-window router graph uses this mailbox.
        unsafe { nce_window_box(self.state.as_mut_ptr()) }
    }

    pub(super) fn paired(&self) -> bool {
        self.separate.is_none()
    }

    pub(super) fn new(weights: &NchonkWeights, ctx: usize) -> Result<Option<Self>, EngineError> {
        if weights.header.cold_layout != 2
            || weights.header.cold_per_layer != COLD as u32
            || ctx > 262144
        {
            return Ok(None);
        }
        if unsafe { nce_window_supported() } == 0 {return Ok(None)}
        let required = (368 << 20) + 2 * SLAB * PAIR;
        let (free, _) = mem_get_info()?;
        if free < (required + ctx * 5344 + (896 << 20)) as u64 {
            eprintln!("[prefill] insufficient free VRAM for window: {free} B");
            return Ok(None);
        }
        let mut map = vec![-1; NUM_MOE_LAYERS * NUM_EXPERTS];
        let mut slot_to_eid = vec![[0usize; COLD]; NUM_MOE_LAYERS];
        let mut offsets = Vec::with_capacity(COLD * NUM_MOE_LAYERS);
        let base = weights.cold_bank.as_ptr() as usize;
        for (l, ptrs) in weights.cold_ptrs.iter().enumerate() {
            let mut active: Vec<_> = ptrs
                .iter()
                .enumerate()
                .filter(|(_, p)| !p.w1p.is_null())
                .collect();
            if active.len() != COLD {
                return Ok(None);
            }
            active.sort_unstable_by_key(|(_, p)| p.w1p as usize);
            for (slot, (eid, ptr)) in active.into_iter().enumerate() {
                let start = ptr.w1p as usize;
                if start < base || start - base + PAIR > weights.cold_bank.len()
                    || ptr.w2p as usize != start + PAIR / 2
                {
                    return Ok(None);
                }
                offsets.push(start - base);
                map[l * NUM_EXPERTS + eid] = slot as i32;
                slot_to_eid[l][slot] = eid;
            }
        }
        let (state, separate) = if pair_requested() {
            super::pair_prefill::check_pair_ledger()?;
            (DeviceBuf::alloc(368 << 20)?, None)
        } else {
            (DeviceBuf::alloc(112 << 20)?, Some((
                DeviceBuf::alloc(128 << 20)?, DeviceBuf::alloc(128 << 20)?,
            )))
        };
        Ok(Some(Self {
            graphs: Vec::new(),
            mqa_graphs: Vec::new(),
            dma: HipStream::new()?,
            dma_done: [HipEvent::new()?, HipEvent::new()?],
            compute_done: [HipEvent::new()?, HipEvent::new()?],
            state,
            separate,
            tok_dev: DeviceBuf::alloc(MAX * 4)?,
            counts_dev: DeviceBuf::alloc(COLD * 4)?,
            remap_dev: DeviceBuf::alloc(COLD * 4)?,
            rare_count_dev: DeviceBuf::alloc(4)?,
            rare_ids_dev: DeviceBuf::alloc(MAX_RARE * 4)?,
            rare_slots_dev: DeviceBuf::alloc(MAX_RARE * 4)?,
            rare_in_dev: DeviceBuf::alloc(MAX_RARE * LATENT_DIM * 2)?,
            rare_out_dev: DeviceBuf::alloc(MAX_RARE * LATENT_DIM * 4)?,
            bank: [
                DeviceBuf::alloc(SLAB * PAIR)?,
                DeviceBuf::alloc(SLAB * PAIR)?,
            ],
            map,
            slot_to_eid,
            offsets,
        }))
    }
}

impl LoadedModel {
    pub fn enable_window(&mut self) -> Result<bool, EngineError> {
        if !self.has_prefill_graph() || !self.sparse || self.window.is_none() {
            return Ok(false);
        }
        if self.window.as_ref().unwrap().mqa_graphs.is_empty() {
            if let Err(e) = self.capture_window_mqa_and_readout() {
                self.window = None;
                return Err(e);
            }
        }
        Ok(true)
    }

    fn capture_window_mqa_and_readout(&mut self) -> Result<(), EngineError> {
        let mut mqa_graphs = Vec::with_capacity(N_MQA);
        self.stream.sync()?;
        for &l in &MQA_MOE_LAYERS {
            let ms = mqa_slot(l).unwrap();
            HipGraph::begin_capture(&self.stream)?;
            let _guard = crate::ffi::ChunkCapture::begin();
            let ar = self.weights.get(&format!("layers.{l}.attention_connection.reader.read_logit"))?;
            let aw = self.weights.get(&format!("layers.{l}.attention_connection.writer.write_logit"))?;
            let aret = self.weights.get(&format!("layers.{l}.attention_connection.writer.discount.retention_logit"))?;
            let anw = self.weights.get(&format!("layers.{l}.attention_norm.weight"))?;
            let wq = self.weights.get(&format!("layers.{l}.attention.wq.weight"))?;
            let wk = self.weights.get(&format!("layers.{l}.attention.wk.weight"))?;
            let wv = self.weights.get(&format!("layers.{l}.attention.wv.weight"))?;
            let wo = self.weights.get(&format!("layers.{l}.attention.wo.weight"))?;
            let qin_w = self.weights.get(&format!("layers.{l}.attention.indexer.q_input_norm.weight"))?;
            let qin_b = self.weights.get(&format!("layers.{l}.attention.indexer.q_input_norm.bias"))?;
            let iwq = self.weights.get(&format!("layers.{l}.attention.indexer.wq_b.weight"))?;
            let iwk = self.weights.get(&format!("layers.{l}.attention.indexer.wk.weight"))?;
            let iwp = self.weights.get(&format!("layers.{l}.attention.indexer.weights_proj.weight"))?;
            let kn_w = self.weights.get(&format!("layers.{l}.attention.indexer.k_norm.weight"))?;
            let kn_b = self.weights.get(&format!("layers.{l}.attention.indexer.k_norm.bias"))?;
            let d_pos = self.context.as_ptr().cast::<i32>();
            wide_read_rmsnorm(self.r0.as_f32(), self.r1.as_f32(), self.r2.as_f32(), ar.as_f32(), anw.as_f32(), NORM_EPS, DIM, self.x_buf.as_mut_f32(), &self.stream)?;
            run_linear(wq, self.x_buf.as_f32(), self.mqa_q.as_mut_f32(), false, false, &self.stream)?;
            run_linear(wk, self.x_buf.as_f32(), self.mqa_k.as_mut_f32(), false, false, &self.stream)?;
            run_linear(wv, self.x_buf.as_f32(), self.mqa_v.as_mut_f32(), false, false, &self.stream)?;
            kv_append_fp8_dev(self.mqa_k.as_f32(), self.kv_k_fp8[ms].as_mut_ptr(), self.kv_ks[ms].as_mut_f32(), d_pos, 256, &self.stream)?;
            kv_append_fp8_dev(self.mqa_v.as_f32(), self.kv_v_fp8[ms].as_mut_ptr(), self.kv_vs[ms].as_mut_f32(), d_pos, 256, &self.stream)?;
            layernorm(self.x_buf.as_f32(), qin_w.as_f32(), qin_b.as_f32(), DSA_EPS, DIM, self.mqa_qi_norm.as_mut_f32(), &self.stream)?;
            run_linear(iwq, self.mqa_qi_norm.as_f32(), self.mqa_qi.as_mut_f32(), false, false, &self.stream)?;
            run_linear(iwp, self.x_buf.as_f32(), self.mqa_wi.as_mut_f32(), false, false, &self.stream)?;
            scale_inplace(self.mqa_wi.as_mut_f32(), 0.5, 4, &self.stream)?;
            run_linear(iwk, self.x_buf.as_f32(), self.mqa_ki.as_mut_f32(), false, false, &self.stream)?;
            layernorm(self.mqa_ki.as_f32(), kn_w.as_f32(), kn_b.as_f32(), DSA_EPS, 128, self.mqa_ki.as_mut_f32(), &self.stream)?;
            kv_append_fp8_dev(self.mqa_ki.as_f32(), self.idx_k_fp8[ms].as_mut_ptr(), self.idx_ks[ms].as_mut_f32(), d_pos, 128, &self.stream)?;
            crate::ffi::dsa_dynamic(self.mqa_qi.as_f32(), self.mqa_wi.as_f32(), self.idx_k_fp8[ms].as_ptr(), self.idx_ks[ms].as_f32(), self.mqa_scores.as_mut_f32(), self.mqa_scratch.as_mut_ptr().cast(), self.mqa_topk.as_mut_ptr().cast(), d_pos.wrapping_add(1), self.max_ctx as i32, &self.stream)?;
            sparse_mqa_fused16_fp8_dev(self.mqa_q.as_f32(), self.kv_k_fp8[ms].as_ptr(), self.kv_ks[ms].as_f32(), self.kv_v_fp8[ms].as_ptr(), self.kv_vs[ms].as_f32(), self.mqa_topk.as_ptr() as *const i32, self.mqa_partials.as_mut_f32(), self.mqa_out.as_mut_f32(), d_pos, &self.stream)?;
            run_linear(wo, self.mqa_out.as_f32(), self.u_buf.as_mut_f32(), false, false, &self.stream)?;
            wide_write(self.r0.as_mut_f32(), self.r1.as_mut_f32(), self.r2.as_mut_f32(), self.u_buf.as_f32(), aw.as_f32(), aret.as_f32(), MAX_FORGET, DIM, &self.stream)?;
            drop(_guard);
            mqa_graphs.push(HipGraph::end_and_instantiate(&self.stream)?);
        }
        // Final readout graph (last token of the 32-row tile lives at offset 31 * DIM).
        HipGraph::begin_capture(&self.stream)?;
        let rl = self.weights.get("wide_residual_readout.read_logit")?;
        let nw = self.weights.get("norm.weight")?;
        let lm = self.weights.get("output.weight")?;
        let last = 31 * DIM as usize;
        wide_read_rmsnorm(
            unsafe { self.r0.as_f32().add(last) },
            unsafe { self.r1.as_f32().add(last) },
            unsafe { self.r2.as_f32().add(last) },
            rl.as_f32(),
            nw.as_f32(),
            NORM_EPS,
            DIM,
            self.x_buf.as_mut_f32(),
            &self.stream,
        )?;
        run_linear(lm, self.x_buf.as_f32(), self.logits.as_mut_f32(), false, false, &self.stream)?;
        argmax_f32(
            self.logits.as_f32(),
            VOCAB_SIZE as i32,
            self.step_params.dev_argmax_idx_ptr(),
            self.step_params.dev_argmax_val_ptr(),
            &self.stream,
        )?;
        let final_graph = HipGraph::end_and_instantiate(&self.stream)?;
        let win = self.window.as_mut().unwrap();
        win.mqa_graphs = mqa_graphs;
        win.graphs = vec![final_graph];
        Ok(())
    }

    pub fn prefill_window(&mut self, ids: &[u32], pos: usize) -> Result<u32, EngineError> {
        self.prefill_window_scheduled(ids, pos, std::env::var_os("NCE_SERIAL_PREFILL").is_none())
    }

    /// The benchmark can compare both orders on one resident model.
    pub fn prefill_window_scheduled(
        &mut self,
        ids: &[u32],
        pos: usize,
        stagger: bool,
    ) -> Result<u32, EngineError> {
        if ids.is_empty()
            || ids.len() > MAX
            || ids.len() % TILE != 0
            || pos.saturating_add(ids.len()) > self.max_ctx
            || ids.iter().any(|&v| v as usize >= VOCAB_SIZE)
        {
            return Err(EngineError::Invalid("invalid prefill window".into()));
        }
        let win = self
            .window
            .as_mut()
            .ok_or_else(|| EngineError::Invalid("streaming not initialized".into()))?;
        if win.graphs.is_empty() || win.mqa_graphs.len() != N_MQA {
            return Err(EngineError::Invalid("incomplete prefill graphs".into()));
        }
        let n_tok = ids.len() as i32;
        let mut ctx = Vec::with_capacity(ids.len() / TILE * 34);
        for (t, row) in ids.chunks_exact(TILE).enumerate() {
            let p = (pos + t * TILE) as u32;
            ctx.extend([p, p + 1]);
            ctx.extend_from_slice(row);
        }
        let tiles = (ids.len() / TILE) as i32;
        let ptr = win.state.as_mut_ptr();
        // The stream is synchronized at window boundaries. Reuse the same bytes
        // as 112 + 128 + 128 MiB for a single window (including a 2K tail).
        let (wptr, hptr) = match &mut win.separate {
            Some((work, hidden)) => (work.as_mut_ptr(), hidden.as_mut_ptr()),
            None => (ptr.wrapping_add(112 << 20), ptr.wrapping_add(240 << 20)),
        };
        let s = &self.stream;
        s.sync()?;
        let tok_bytes = unsafe {
            std::slice::from_raw_parts(ids.as_ptr() as *const u8, ids.len() * 4)
        };
        win.tok_dev.copy_h2d_at(0, tok_bytes, s)?;
        check(unsafe { nce_window_init(ptr, win.map.as_ptr(), ctx.as_ptr(), tiles) })?;

        let profile = std::env::var_os("NCE_PROFILE_WINDOW").is_some();
        let mut totals = [0.; 3];
        let mut mqa_s = 0.;
        let mut hot_s = 0.;
        // Each hot dispatch handles up to 64 experts. Finish all before cold combine.
        let stagger = stagger && (self.weights.header.hot_per_layer as usize).div_ceil(64) < COLD.div_ceil(SLAB);
        let num_slabs = COLD.div_ceil(SLAB);
        let mut used_compute = [false; 2];
        let enqueue_slab = |bank: &mut DeviceBuf,
                            dma: &HipStream,
                            dma_done: &HipEvent,
                            wait_ev: Option<&HipEvent>,
                            offsets: &[usize],
                            cold_bank: &[u8],
                            layer: usize,
                            slab_idx: usize|
         -> Result<(), EngineError> {
            if let Some(ev) = wait_ev {
                dma.wait_event(ev)?;
            }
            let first = slab_idx * SLAB;
            let end = (first + SLAB).min(COLD);
            let slice = &offsets[layer * COLD + first..layer * COLD + end];
            let mut start = 0;
            while start < slice.len() {
                let mut stop = start + 1;
                while stop < slice.len() && slice[stop] == slice[stop - 1] + PAIR {
                    stop += 1;
                }
                let src = &cold_bank[slice[start]..slice[stop - 1] + PAIR];
                bank.copy_h2d_at(start * PAIR, src, dma)?;
                start = stop;
            }
            dma_done.record(dma)
        };
        let r6c_cutoff: Option<usize> = if std::env::var_os("NCE_NO_R6C").is_some()
            || std::env::var_os("NCE_DUMP_ROUTES").is_some()
        {
            None
        } else {
            Some(
                std::env::var("NCE_R6C_CUTOFF")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(8),
            )
        };
        let enqueue_heavy_slab = |bank: &mut DeviceBuf,
                                  dma: &HipStream,
                                  dma_done: &HipEvent,
                                  wait_ev: Option<&HipEvent>,
                                  offsets: &[usize],
                                  cold_bank: &[u8],
                                  layer: usize,
                                  heavy_slice: &[usize]|
         -> Result<(), EngineError> {
            if let Some(ev) = wait_ev {
                dma.wait_event(ev)?;
            }
            let base = layer * COLD;
            let mut i = 0usize;
            while i < heavy_slice.len() {
                let mut j = i + 1;
                while j < heavy_slice.len()
                    && heavy_slice[j] == heavy_slice[j - 1] + 1
                    && offsets[base + heavy_slice[j]] == offsets[base + heavy_slice[j - 1]] + PAIR
                {
                    j += 1;
                }
                let src = &cold_bank[offsets[base + heavy_slice[i]]..offsets[base + heavy_slice[j - 1]] + PAIR];
                bank.copy_h2d_at(i * PAIR, src, dma)?;
                i = j;
            }
            dma_done.record(dma)
        };
        let mut r6c_heavy: Vec<usize> = Vec::with_capacity(COLD);
        let mut r6c_rare_ids: Vec<i32> = Vec::with_capacity(MAX_RARE);
        let mut r6c_rare_slots: Vec<i32> = Vec::with_capacity(MAX_RARE);
        let mut r6c_rare_eids: Vec<usize> = Vec::with_capacity(MAX_RARE);
        let mut r6c_rare_in: Vec<u16> = Vec::with_capacity(MAX_RARE * LATENT_DIM);
        let mut r6c_rare_out: Vec<f32> = Vec::with_capacity(MAX_RARE * LATENT_DIM);

        let t_pref = std::time::Instant::now();
        if r6c_cutoff.is_none() {
            enqueue_slab(
                &mut win.bank[0],
                &win.dma,
                &win.dma_done[0],
                None,
                &win.offsets,
                &self.weights.cold_bank,
                0,
                0,
            )?;
        }
        if profile {
            totals[1] += t_pref.elapsed().as_secs_f64();
        }

        let emb = self.weights.get("tok_embeddings.weight")?;
        check(unsafe {
            nce_wdense_embed(emb.ptr, emb.scale_ptr(), win.tok_dev.as_ptr().cast(), ptr, n_tok, s.raw())
        })?;

        const MIB: usize = 1 << 20;
        let active_layers: Vec<usize> = (0..72)
            .filter(|l| {
                DENSE_FFN_LAYERS.contains(l)
                    || GDP_ONLY_LAYERS.contains(l)
                    || GDP_MOE_LAYERS.contains(l)
                    || MQA_MOE_LAYERS.contains(l)
            })
            .collect();

        for &l in &active_layers {
            let is_dense = DENSE_FFN_LAYERS.contains(&l);
            let is_gdp_only = GDP_ONLY_LAYERS.contains(&l);
            let is_gdp_moe = GDP_MOE_LAYERS.contains(&l);
            let is_mqa_moe = MQA_MOE_LAYERS.contains(&l);
            let t0 = std::time::Instant::now();

            if is_dense {
                let fr = self.weights.get(&format!("layers.{l}.ffn_connection.reader.read_logit"))?;
                let fw = self.weights.get(&format!("layers.{l}.ffn_connection.writer.write_logit"))?;
                let fret = self.weights.get(&format!("layers.{l}.ffn_connection.writer.discount.retention_logit"))?;
                let fnw = self.weights.get(&format!("layers.{l}.ffn_norm.weight"))?;
                let w1 = self.weights.get(&format!("layers.{l}.ffn.ffn.w1.weight"))?;
                let w2 = self.weights.get(&format!("layers.{l}.ffn.ffn.w2.weight"))?;
                let x_fp16 = hptr;
                let h_fp16 = unsafe { hptr.add(12 * MIB) };
                let y_fp16 = unsafe { hptr.add(60 * MIB) };
                check(unsafe { nce_wdense_read_norm(ptr, fr.as_f32(), fnw.as_f32(), NORM_EPS, x_fp16, n_tok, s.raw()) })?;
                check(unsafe { nce_wdense_gemm_mx(w1.ptr, w1.scale_ptr(), x_fp16, h_fp16, wptr, n_tok, DENSE_INTER, DIM, 1, 0, s.raw()) })?;
                check(unsafe { nce_wdense_gemm_mx(w2.ptr, w2.scale_ptr(), h_fp16, y_fp16, wptr, n_tok, DIM, DENSE_INTER, 0, 0, s.raw()) })?;
                check(unsafe { nce_wdense_write(ptr, y_fp16, fw.as_f32(), fret.as_f32(), MAX_FORGET, n_tok, 0, s.raw()) })?;
                if profile {
                    s.sync()?;
                    totals[0] += t0.elapsed().as_secs_f64();
                }
                continue;
            }

            let has_moe = is_gdp_moe || is_mqa_moe;
            let mut active_mp = 0usize;
            if has_moe {
                let mp = moe_slot(l).unwrap();
                active_mp = mp;
                let sr = self.weights.get(&format!("layers.{l}.shortcut_moe_reader.read_logit"))?;
                let sn = self.weights.get(&format!("layers.{l}.shortcut_moe_pre_norm.weight"))?;
                let gate = self.weights.get(&format!("layers.{l}.gate.weight"))?;
                let rbias = self.weights.get(&format!("layers.{l}.router_biases"))?;
                let down = self.weights.get(&format!("layers.{l}.routed_expert_down_proj.weight"))?;
                let x_fp16 = hptr;
                let gate_f32 = unsafe { hptr.add(12 * MIB) as *mut f32 };
                let z_f32 = unsafe { hptr.add(16 * MIB) as *mut f32 };
                check(unsafe { nce_wdense_read_norm(ptr, sr.as_f32(), sn.as_f32(), NORM_EPS, x_fp16, n_tok, s.raw()) })?;
                check(unsafe { nce_wdense_gemm_q8(gate.ptr, x_fp16, gate_f32.cast(), wptr, n_tok, NUM_EXPERTS as i32, DIM, 1, s.raw()) })?;
                check(unsafe { nce_wdense_gemm_q8(down.ptr, x_fp16, z_f32.cast(), wptr, n_tok, LATENT_DIM as i32, DIM, 1, s.raw()) })?;
                check(unsafe { nce_wdense_router(gate_f32, rbias.as_f32(), self.weights.expert_to_slot_gpu[mp].as_ptr().cast(), z_f32, ptr, mp as i32, n_tok, s.raw()) })?;
                if let Some(mut cutoff) = r6c_cutoff {
                    let counts_ptr = win.counts_dev.as_mut_ptr() as *mut i32;
                    check(unsafe { nce_window_count_cold(ptr, counts_ptr, n_tok, s.raw()) })?;
                    s.sync()?;
                    let mut counts = [0i32; COLD];
                    unsafe {
                        win.counts_dev.copy_d2h_from(
                            0,
                            std::slice::from_raw_parts_mut(counts.as_mut_ptr() as *mut u8, COLD * 4),
                        )?;
                    }
                    let cutoff_req = cutoff;
                    let mut rare_tot: usize = counts
                        .iter()
                        .filter(|&&c| c > 0 && (c as usize) <= cutoff)
                        .map(|&c| c as usize)
                        .sum();
                    let mut fallback = false;
                    if rare_tot > MAX_RARE {
                        cutoff = 0;
                        rare_tot = 0;
                        fallback = true;
                    }
                    if let Some(trace_path) = std::env::var_os("NCE_R8_TRACE") {
                        let hot_total = self.weights.header.hot_per_layer as usize;
                        // Reuse rare_ids_dev (8 KiB+) safely before gather_rare writes it.
                        check(unsafe {
                            nce_window_count_hot(
                                ptr,
                                win.rare_ids_dev.as_mut_ptr().cast(),
                                hot_total as i32,
                                n_tok,
                                s.raw(),
                            )
                        })?;
                        s.sync()?;
                        let mut hcounts = vec![0i32; hot_total];
                        unsafe {
                            win.rare_ids_dev.copy_d2h_from(
                                0,
                                std::slice::from_raw_parts_mut(
                                    hcounts.as_mut_ptr() as *mut u8,
                                    hot_total * 4,
                                ),
                            )?;
                        }
                        let cold_sum: i64 = counts.iter().map(|&c| c as i64).sum();
                        let hot_sum: i64 = hcounts.iter().map(|&c| c as i64).sum();
                        assert_eq!(
                            cold_sum + hot_sum,
                            (ids.len() * TOPK_EXPERTS) as i64,
                            "R8.0 route total mismatch at pos={pos} layer={mp}: cold={cold_sum} hot={hot_sum}"
                        );
                        let win_ord = pos / MAX;
                        let line = format!(
                            "{{\"win\":{win_ord},\"pos\":{pos},\"layer\":{mp},\"cutoff_req\":{cutoff_req},\"cutoff_used\":{cutoff},\"fallback\":{fallback},\"cold_sum\":{cold_sum},\"hot_sum\":{hot_sum},\"cold\":{counts:?},\"hot\":{hcounts:?}}}\n"
                        );
                        let p = std::path::Path::new(&trace_path);
                        if let Some(parent) = p.parent() {
                            let _ = std::fs::create_dir_all(parent);
                        }
                        use std::io::Write;
                        let mut f = std::fs::OpenOptions::new()
                            .create(true)
                            .append(true)
                            .open(p)
                            .map_err(|e| EngineError::Invalid(format!("r8 trace open: {e}")))?;
                        f.write_all(line.as_bytes())
                            .map_err(|e| EngineError::Invalid(format!("r8 trace write: {e}")))?;
                    }
                    let mut remap = [-1i32; COLD];
                    r6c_heavy.clear();
                    for slot in 0..COLD {
                        let c = counts[slot];
                        if c <= 0 {
                            remap[slot] = -1;
                        } else if (c as usize) <= cutoff {
                            remap[slot] = -2;
                        } else {
                            remap[slot] = r6c_heavy.len() as i32;
                            r6c_heavy.push(slot);
                        }
                    }
                    unsafe {
                        win.remap_dev.copy_h2d_at(
                            0,
                            std::slice::from_raw_parts(remap.as_ptr() as *const u8, COLD * 4),
                            s,
                        )?;
                    }
                    r6c_rare_ids.clear();
                    r6c_rare_slots.clear();
                    r6c_rare_eids.clear();
                    r6c_rare_in.clear();
                    if rare_tot > 0 {
                        check(unsafe {
                            nce_window_gather_rare(
                                ptr,
                                win.remap_dev.as_ptr().cast(),
                                n_tok,
                                win.rare_ids_dev.as_mut_ptr().cast(),
                                win.rare_slots_dev.as_mut_ptr().cast(),
                                win.rare_in_dev.as_mut_ptr(),
                                win.rare_count_dev.as_mut_ptr().cast(),
                                MAX_RARE as i32,
                                s.raw(),
                            )
                        })?;
                        s.sync()?;
                        let mut got = 0i32;
                        unsafe {
                            win.rare_count_dev.copy_d2h_from(
                                0,
                                std::slice::from_raw_parts_mut(&mut got as *mut i32 as *mut u8, 4),
                            )?;
                        }
                        let n_rare = got as usize;
                        assert_eq!(n_rare, rare_tot, "R6c gathered rare count mismatch");
                        r6c_rare_ids.resize(n_rare, 0);
                        r6c_rare_slots.resize(n_rare, 0);
                        r6c_rare_in.resize(n_rare * LATENT_DIM, 0);
                        unsafe {
                            win.rare_ids_dev.copy_d2h_from(
                                0,
                                std::slice::from_raw_parts_mut(r6c_rare_ids.as_mut_ptr() as *mut u8, n_rare * 4),
                            )?;
                            win.rare_slots_dev.copy_d2h_from(
                                0,
                                std::slice::from_raw_parts_mut(r6c_rare_slots.as_mut_ptr() as *mut u8, n_rare * 4),
                            )?;
                            win.rare_in_dev.copy_d2h_from(
                                0,
                                std::slice::from_raw_parts_mut(r6c_rare_in.as_mut_ptr() as *mut u8, n_rare * LATENT_DIM * 2),
                            )?;
                        }
                        for &sl in &r6c_rare_slots {
                            r6c_rare_eids.push(win.slot_to_eid[mp][sl as usize]);
                        }
                    }
                    if !r6c_heavy.is_empty() {
                        let end = SLAB.min(r6c_heavy.len());
                        enqueue_heavy_slab(
                            &mut win.bank[0],
                            &win.dma,
                            &win.dma_done[0],
                            used_compute[0].then_some(&win.compute_done[0]),
                            &win.offsets,
                            &self.weights.cold_bank,
                            mp,
                            &r6c_heavy[..end],
                        )?;
                    }
                }
                if let Some(dir) = std::env::var_os("NCE_DUMP_ROUTES") {
                    s.sync()?;
                    const ROW_BYTES: usize = 55488;
                    const SLOT_OFF: usize = 55376;
                    const COUNT_OFF: usize = 55456;
                    let mut buf = vec![0u8; ids.len() * ROW_BYTES];
                    win.state.copy_d2h_from(0, &mut buf)?;
                    let mut counts = vec![0u32; COLD];
                    for t in 0..ids.len() {
                        let base = t * ROW_BYTES;
                        let cnt = i32::from_le_bytes(buf[base + COUNT_OFF..base + COUNT_OFF + 4].try_into().unwrap()) as usize;
                        assert!(cnt <= 10, "invalid cold count {cnt} at layer {mp} tok {t}");
                        for j in 0..cnt {
                            let off = base + SLOT_OFF + j * 4;
                            let slot = i32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as usize;
                            assert!(slot < COLD, "invalid cold slot {slot} at layer {mp} tok {t}");
                            counts[slot] += 1;
                        }
                    }
                    let path = std::path::Path::new(&dir).join(format!("routes_L{mp:02}.csv"));
                    if let Some(parent) = path.parent() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                    let mut csv = String::with_capacity(COLD * 12);
                    for (slot, c) in counts.iter().enumerate() {
                        csv.push_str(&format!("{mp},{slot},{c}\n"));
                    }
                    use std::io::Write;
                    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&path)
                        .map_err(|e| EngineError::Invalid(format!("dump routes open: {e}")))?;
                    f.write_all(csv.as_bytes())
                        .map_err(|e| EngineError::Invalid(format!("dump routes write: {e}")))?;
                }
            }

            if is_gdp_only || is_gdp_moe {
                let gs = gdp_slot(l).unwrap();
                let ar = self.weights.get(&format!("layers.{l}.attention_connection.reader.read_logit"))?;
                let aw = self.weights.get(&format!("layers.{l}.attention_connection.writer.write_logit"))?;
                let aret = self.weights.get(&format!("layers.{l}.attention_connection.writer.discount.retention_logit"))?;
                let anw = self.weights.get(&format!("layers.{l}.attention_norm.weight"))?;
                let wq = self.weights.get(&format!("layers.{l}.attention.wq.weight"))?;
                let wk = self.weights.get(&format!("layers.{l}.attention.wk.weight"))?;
                let wv = self.weights.get(&format!("layers.{l}.attention.wv.weight"))?;
                let wb = self.weights.get(&format!("layers.{l}.attention.w_beta.weight"))?;
                let wd = self.weights.get(&format!("layers.{l}.attention.w_decay.weight"))?;
                let wog = self.weights.get(&format!("layers.{l}.attention.wo_gate.weight"))?;
                let wo = self.weights.get(&format!("layers.{l}.attention.wo.weight"))?;
                let cqw = self.weights.get(&format!("layers.{l}.attention.q_conv1d.weight"))?;
                let ckw = self.weights.get(&format!("layers.{l}.attention.k_conv1d.weight"))?;
                let cvw = self.weights.get(&format!("layers.{l}.attention.v_conv1d.weight"))?;
                let alog = self.weights.get(&format!("layers.{l}.attention.decay.A_log"))?;
                let dtb = self.weights.get(&format!("layers.{l}.attention.decay.dt_bias"))?;
                let onw = self.weights.get(&format!("layers.{l}.attention.o_norm.weight"))?;

                let x_fp16 = hptr;
                let q_fp16 = unsafe { hptr.add(12 * MIB) };
                let k_fp16 = unsafe { hptr.add(24 * MIB) };
                let v_fp16 = unsafe { hptr.add(60 * MIB) };
                let og_fp16 = unsafe { hptr.add(78 * MIB) };
                let beta_f32 = unsafe { hptr.add(84 * MIB) as *mut f32 };
                let dec_f32 = unsafe { hptr.add(85 * MIB) as *mut f32 };
                let gy_fp16 = unsafe { hptr.add(86 * MIB) };
                let u_fp16 = unsafe { hptr.add(92 * MIB) };

                check(unsafe { nce_wdense_read_norm(ptr, ar.as_f32(), anw.as_f32(), NORM_EPS, x_fp16, n_tok, s.raw()) })?;
                check(unsafe { nce_wdense_gemm_mx(wq.ptr, wq.scale_ptr(), x_fp16, q_fp16, wptr, n_tok, 3072, DIM, 0, 0, s.raw()) })?;
                check(unsafe { nce_wdense_gemm_mx(wk.ptr, wk.scale_ptr(), x_fp16, k_fp16, wptr, n_tok, 9216, DIM, 0, 0, s.raw()) })?;
                check(unsafe { nce_wdense_gemm_mx(wv.ptr, wv.scale_ptr(), x_fp16, v_fp16, wptr, n_tok, 4608, DIM, 0, 0, s.raw()) })?;
                check(unsafe { nce_wdense_gemm_mx(wog.ptr, wog.scale_ptr(), x_fp16, og_fp16, wptr, n_tok, 1536, DIM, 0, 0, s.raw()) })?;
                check(unsafe { nce_wdense_gemm_mx(wb.ptr, wb.scale_ptr(), x_fp16, beta_f32.cast(), wptr, n_tok, 72, DIM, 0, 1, s.raw()) })?;
                check(unsafe { nce_wdense_gemm_mx(wd.ptr, wd.scale_ptr(), x_fp16, dec_f32.cast(), wptr, n_tok, 24, DIM, 0, 1, s.raw()) })?;
                check(unsafe {
                    nce_wdense_gdp(
                        q_fp16, k_fp16, v_fp16,
                        self.gdp_cq[gs].as_mut_f32(), self.gdp_ck[gs].as_mut_f32(), self.gdp_cv[gs].as_mut_f32(),
                        cqw.as_f32(), ckw.as_f32(), cvw.as_f32(),
                        beta_f32, dec_f32, alog.as_f32(), dtb.as_f32(),
                        og_fp16, onw.as_f32(),
                        self.gdp_states[gs].as_mut_f32(), gy_fp16, n_tok, s.raw(),
                    )
                })?;
                check(unsafe { nce_wdense_gemm_mx(wo.ptr, wo.scale_ptr(), gy_fp16, u_fp16, wptr, n_tok, DIM, 1536, 0, 0, s.raw()) })?;
                check(unsafe { nce_wdense_write(ptr, u_fp16, aw.as_f32(), aret.as_f32(), MAX_FORGET, n_tok, 0, s.raw()) })?;
            }
            let overlap = is_mqa_moe && stagger;
            let mut attention = |range: std::ops::Range<i32>| -> Result<(), EngineError> {
                let ms = mqa_slot(l).unwrap();
                if profile { s.sync()?; }
                let mqa_start = std::time::Instant::now();
                for tile in range {
                    check(unsafe { nce_wdense_transfer_r012(ptr, self.r0.as_mut_f32(), self.r1.as_mut_f32(), self.r2.as_mut_f32(), tile * TILE as i32, 0, s.raw()) })?;
                    check(unsafe { nce_window_io(ptr, self.context.as_mut_ptr(), self.r0.as_mut_f32(), self.r1.as_mut_f32(), self.r2.as_mut_f32(), self.moe_u_shared.as_mut_f32(), self.moe_y_hot.as_mut_f32(), self.moe_hot_slots.as_ptr().cast(), self.moe_hot_weights.as_f32(), self.moe_hot_count.as_ptr().cast(), tile, 0, 0, s.raw()) })?;
                    win.mqa_graphs[ms].launch(s)?;
                    check(unsafe { nce_wdense_transfer_r012(ptr, self.r0.as_mut_f32(), self.r1.as_mut_f32(), self.r2.as_mut_f32(), tile * TILE as i32, 1, s.raw()) })?;
                }
                if profile {
                    s.sync()?;
                    mqa_s += mqa_start.elapsed().as_secs_f64();
                }
                Ok(())
            };
            if is_mqa_moe && !overlap {
                attention(0..tiles)?;
            }

            if profile {
                s.sync()?;
                totals[0] += t0.elapsed().as_secs_f64();
            }

            if has_moe {
                let t_sh = std::time::Instant::now();
                let fr = self.weights.get(&format!("layers.{l}.ffn_connection.reader.read_logit"))?;
                let fw = self.weights.get(&format!("layers.{l}.ffn_connection.writer.write_logit"))?;
                let fret = self.weights.get(&format!("layers.{l}.ffn_connection.writer.discount.retention_logit"))?;
                let fnw = self.weights.get(&format!("layers.{l}.ffn_norm.weight"))?;
                let sw1 = self.weights.get(&format!("layers.{l}.shared_experts.w1.weight"))?;
                let sw2 = self.weights.get(&format!("layers.{l}.shared_experts.w2.weight"))?;
                let up = self.weights.get(&format!("layers.{l}.routed_expert_up_proj.weight"))?;
                let lnorm = self.weights.get(&format!("layers.{l}.routed_expert_norm.weight"))?;
                let shared = || -> Result<(), EngineError> {
                    let x_fp16 = hptr;
                    let sh_fp16 = unsafe { hptr.add(12 * MIB) };
                    check(unsafe { nce_wdense_read_norm(ptr, fr.as_f32(), fnw.as_f32(), NORM_EPS, x_fp16, n_tok, s.raw()) })?;
                    check(unsafe { nce_wdense_gemm_mx(sw1.ptr, sw1.scale_ptr(), x_fp16, sh_fp16, wptr, n_tok, INTER_DIM as i32, DIM, 1, 0, s.raw()) })?;
                    check(unsafe { nce_wdense_gemm_mx(sw2.ptr, sw2.scale_ptr(), sh_fp16, ptr, wptr, n_tok, DIM, INTER_DIM as i32, 0, 2, s.raw()) })?;
                    Ok(())
                };
                if !overlap {
                    shared()?;
                    if profile {
                        s.sync()?;
                        totals[0] += t_sh.elapsed().as_secs_f64();
                    }
                }

                let hb = &self.weights.hot_banks[active_mp];
                let hot_total = self.weights.header.hot_per_layer as i32;
                let mut run_hot = |start: i32, stop: i32| -> Result<(), EngineError> {
                    let th = std::time::Instant::now();
                    check(unsafe { nce_window_hot_range(ptr, wptr, hptr, hb.w1p.as_ptr(), hb.w1s.as_ptr(), hb.w2p.as_ptr(), hb.w2s.as_ptr(), n_tok, hot_total, start, stop, s.raw()) })?;
                    if profile {
                        s.sync()?;
                        hot_s += th.elapsed().as_secs_f64();
                    }
                    Ok(())
                };
                if !stagger || is_mqa_moe { run_hot(0, hot_total)?; }

                if r6c_cutoff.is_some() {
                    let heavy_len = r6c_heavy.len();
                    let h_slabs = heavy_len.div_ceil(SLAB);
                    let mut ran_cpu = false;
                    let mut next_tile = 0i32;
                    for index in 0..h_slabs {
                        let cur = index % 2;
                        let first = index * SLAB;
                        let end = (first + SLAB).min(heavy_len);
                        s.wait_event(&win.dma_done[cur])?;
                        let t = std::time::Instant::now();
                        check(unsafe {
                            nce_window_experts_remap(
                                ptr,
                                wptr,
                                hptr,
                                win.bank[cur].as_ptr(),
                                win.remap_dev.as_ptr().cast(),
                                n_tok,
                                first as i32,
                                end as i32,
                                s.raw(),
                            )
                        })?;
                        win.compute_done[cur].record(s)?;
                        used_compute[cur] = true;
                        if profile {
                            s.sync()?;
                            totals[2] += t.elapsed().as_secs_f64();
                        }
                        if stagger && !is_mqa_moe {
                            let start = index as i32 * 64;
                            if start < hot_total {
                                run_hot(start, (start + 64).min(hot_total))?;
                            }
                        }
                        if overlap && index + 1 < h_slabs {
                            let r = attention_tiles(tiles, index, h_slabs - 1);
                            next_tile = r.end;
                            attention(r)?;
                        }
                        if index + 1 < h_slabs {
                            let nb = (index + 1) % 2;
                            let nfirst = (index + 1) * SLAB;
                            let nend = (nfirst + SLAB).min(heavy_len);
                            enqueue_heavy_slab(
                                &mut win.bank[nb],
                                &win.dma,
                                &win.dma_done[nb],
                                used_compute[nb].then_some(&win.compute_done[nb]),
                                &win.offsets,
                                &self.weights.cold_bank,
                                active_mp,
                                &r6c_heavy[nfirst..nend],
                            )?;
                        }
                        if !ran_cpu && !r6c_rare_eids.is_empty() {
                            ran_cpu = true;
                            let n_rare = r6c_rare_eids.len();
                            r6c_rare_out.resize(n_rare * LATENT_DIM, 0.0);
                            self.cpu_pool.run_rare_routes_exact(
                                &r6c_rare_eids,
                                &r6c_rare_in,
                                &self.weights.cold_ptrs[active_mp],
                                &mut r6c_rare_out,
                            );
                        }
                    }
                    if stagger && !is_mqa_moe {
                        let done_hot = (h_slabs as i32) * 64;
                        if done_hot < hot_total {
                            run_hot(done_hot, hot_total)?;
                        }
                    }
                    if overlap && next_tile < tiles {
                        attention(next_tile..tiles)?;
                    }
                    if !ran_cpu && !r6c_rare_eids.is_empty() {
                        let n_rare = r6c_rare_eids.len();
                        r6c_rare_out.resize(n_rare * LATENT_DIM, 0.0);
                        self.cpu_pool.run_rare_routes_exact(
                            &r6c_rare_eids,
                            &r6c_rare_in,
                            &self.weights.cold_ptrs[active_mp],
                            &mut r6c_rare_out,
                        );
                    }
                    if !r6c_rare_eids.is_empty() {
                        let n_rare = r6c_rare_eids.len();
                        unsafe {
                            win.rare_out_dev.copy_h2d_at(
                                0,
                                std::slice::from_raw_parts(r6c_rare_out.as_ptr() as *const u8, n_rare * LATENT_DIM * 4),
                                s,
                            )?;
                        }
                        check(unsafe {
                            nce_window_scatter_cpu(
                                wptr,
                                win.rare_ids_dev.as_ptr().cast(),
                                win.rare_out_dev.as_ptr().cast(),
                                n_rare as i32,
                                s.raw(),
                            )
                        })?;
                    }
                    check(unsafe { nce_window_combine(ptr, wptr, n_tok, s.raw()) })?;
                } else {
                for index in 0..num_slabs {
                    let cur = index % 2;
                    let first = index * SLAB;
                    let end = (first + SLAB).min(COLD);
                    s.wait_event(&win.dma_done[cur])?;
                    let t = std::time::Instant::now();
                    check(unsafe { nce_window_experts(ptr, wptr, hptr, win.bank[cur].as_ptr(), n_tok, first as i32, end as i32, s.raw()) })?;
                    win.compute_done[cur].record(s)?;
                    used_compute[cur] = true;
                    if profile {
                        s.sync()?;
                        totals[2] += t.elapsed().as_secs_f64();
                    }
                    if stagger && !is_mqa_moe {
                        let start = index as i32 * 64;
                        if start < hot_total { run_hot(start, (start + 64).min(hot_total))?; }
                    }
                    // Consume independent causal tiles while the next full slab is copied.
                    // Cold outputs remain in Work until combine, so defer the shared FFN.
                    if overlap && index + 1 < num_slabs {
                        attention(attention_tiles(tiles, index, num_slabs - 1))?;
                    }
                    let next = if index + 1 < num_slabs {
                        Some((active_mp, index + 1))
                    } else if active_mp + 1 < NUM_MOE_LAYERS {
                        Some((active_mp + 1, 0))
                    } else {
                        None
                    };
                    if let Some((nl, ni)) = next {
                        let nb = ni % 2;
                        let t_c = std::time::Instant::now();
                        enqueue_slab(&mut win.bank[nb], &win.dma, &win.dma_done[nb], used_compute[nb].then_some(&win.compute_done[nb]), &win.offsets, &self.weights.cold_bank, nl, ni)?;
                        if profile {
                            totals[1] += t_c.elapsed().as_secs_f64();
                        }
                    }
                }
                }

                let t_up = std::time::Instant::now();
                if overlap { shared()?; }
                let z_fp16 = hptr;
                let u_fp16 = unsafe { hptr.add(12 * MIB) };
                check(unsafe { nce_wdense_norm_hot(ptr, lnorm.as_f32(), NORM_EPS, z_fp16, n_tok, s.raw()) })?;
                check(unsafe { nce_wdense_gemm_q8(up.ptr, z_fp16, u_fp16, wptr, n_tok, DIM, LATENT_DIM as i32, 0, s.raw()) })?;
                check(unsafe { nce_wdense_write(ptr, u_fp16, fw.as_f32(), fret.as_f32(), MAX_FORGET, n_tok, 1, s.raw()) })?;
                if profile {
                    s.sync()?;
                    totals[0] += t_up.elapsed().as_secs_f64();
                }
            }
        }

        check(unsafe { nce_wdense_transfer_r012(ptr, self.r0.as_mut_f32(), self.r1.as_mut_f32(), self.r2.as_mut_f32(), n_tok - 32, 0, s.raw()) })?;
        win.dma.sync()?;
        win.graphs[0].launch(s)?;
        s.sync()?;
        if profile {
            println!("[measured] pos={pos} mqa_s={mqa_s:.5}");
            println!(
                "[measured] n={} dense_gdp_mqa_s={:.3} hot_wmma_s={:.3} copy_s={:.3} experts_cold_s={:.3}",
                ids.len(),
                totals[0],
                hot_s,
                totals[1],
                totals[2]
            );
        }
        Ok(self.step_params.host_ref().argmax_idx as u32)
    }

    pub fn bench_r6b(&mut self, trace_name: &str) -> Result<(), EngineError> {
        let win = self
            .window
            .as_mut()
            .ok_or_else(|| EngineError::Invalid("window not initialized".into()))?;
        let mut counts = vec![[0usize; COLD]; NUM_MOE_LAYERS];
        for l in 0..NUM_MOE_LAYERS {
            let path = format!("target/plan/r6a/{trace_name}/routes_L{l:02}.csv");
            let text = std::fs::read_to_string(&path)
                .map_err(|e| EngineError::Invalid(format!("read {path}: {e}")))?;
            for line in text.lines() {
                let mut parts = line.split(',');
                let _ = parts.next();
                let slot: usize = parts.next().unwrap_or("0").parse().unwrap_or(0);
                let cnt: usize = parts.next().unwrap_or("0").parse().unwrap_or(0);
                if slot < COLD {
                    counts[l][slot] = cnt;
                }
            }
        }
        let mut slot_to_eid = vec![[0usize; COLD]; NUM_MOE_LAYERS];
        for l in 0..NUM_MOE_LAYERS {
            for eid in 0..NUM_EXPERTS {
                let s = win.map[l * NUM_EXPERTS + eid];
                if s >= 0 && (s as usize) < COLD {
                    slot_to_eid[l][s as usize] = eid;
                }
            }
        }
        let mut q = [[0i8; 768]; 32];
        let mut scale = [[0.01f32; 24]; 32];
        let mut bias = [[0.0f32; 24]; 32];
        for t in 0..32 {
            for k in 0..768 {
                q[t][k] = ((t * 131 + k * 37) % 127) as i8 - 63;
            }
            for g in 0..24 {
                scale[t][g] = 0.004 + (t % 5) as f32 * 0.001;
                bias[t][g] = 1.0;
            }
        }
        let mut out_sink = vec![0f32; 32 * TOPK_EXPERTS * LATENT_DIM];
        let mut upload_host = vec![0u8; 4096 * 4608];
        let dst = &mut win.bank[0];
        let dma = &win.dma;
        let offsets = &win.offsets;
        let cold_bank = &self.weights.cold_bank;

        let mut ctrl_ms = Vec::with_capacity(NUM_MOE_LAYERS);
        dma.sync()?;
        for l in 0..NUM_MOE_LAYERS {
            let t0 = std::time::Instant::now();
            let base = l * COLD;
            let mut start = 0usize;
            while start < COLD {
                let mut stop = start + 1;
                while stop < COLD && offsets[base + stop] == offsets[base + stop - 1] + PAIR {
                    stop += 1;
                }
                let src = &cold_bank[offsets[base + start]..offsets[base + stop - 1] + PAIR];
                let dst_off = (start % SLAB) * PAIR;
                let max_bytes = dst.len - dst_off;
                let mut sent = 0usize;
                while sent < src.len() {
                    let take = (src.len() - sent).min(max_bytes);
                    dst.copy_h2d_at(dst_off, &src[sent..sent + take], dma)?;
                    sent += take;
                }
                start = stop;
            }
            dma.sync()?;
            ctrl_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let ctrl_tot: f64 = ctrl_ms.iter().sum();
        let mut ctrl_sorted = ctrl_ms.clone();
        ctrl_sorted.sort_by(f64::total_cmp);
        let ctrl_p95 = ctrl_sorted[(NUM_MOE_LAYERS * 95 / 100).min(NUM_MOE_LAYERS - 1)];
        println!(
            "[measured] R6b trace={trace_name} CONTROL contiguous total_ms={ctrl_tot:.2} p95_L_ms={ctrl_p95:.2} eff_GBs={:.2}",
            (NUM_MOE_LAYERS * COLD * PAIR) as f64 / (ctrl_tot * 1e6)
        );
        println!("cutoff | gpu_ms  | cpu_ms  | upl_ms  | exp_ms  | saving% | p95_ms  | p95_ratio | routes | saved_GB");

        for &cutoff in &[0usize, 1, 2, 4, 6, 8, 12] {
            let mut sum_gpu = 0.0;
            let mut sum_cpu = 0.0;
            let mut sum_upl = 0.0;
            let mut sum_exp = 0.0;
            let mut layer_exp = Vec::with_capacity(NUM_MOE_LAYERS);
            let mut tot_routes = 0usize;
            let mut tot_saved_slots = 0usize;
            for l in 0..NUM_MOE_LAYERS {
                let mut groups = Vec::new();
                let mut heavy_slots = Vec::new();
                let mut l_routes = 0usize;
                for s in 0..COLD {
                    let c = counts[l][s];
                    if c == 0 {
                        tot_saved_slots += 1;
                    } else if c <= cutoff {
                        groups.push((slot_to_eid[l][s], c));
                        l_routes += c;
                        tot_saved_slots += 1;
                    } else {
                        heavy_slots.push(s);
                    }
                }
                tot_routes += l_routes;
                dma.sync()?;
                let tg = std::time::Instant::now();
                let base = l * COLD;
                let mut i = 0usize;
                let mut dst_pos = 0usize;
                while i < heavy_slots.len() {
                    let mut j = i + 1;
                    while j < heavy_slots.len()
                        && heavy_slots[j] == heavy_slots[j - 1] + 1
                        && offsets[base + heavy_slots[j]] == offsets[base + heavy_slots[j - 1]] + PAIR
                    {
                        j += 1;
                    }
                    let src = &cold_bank[offsets[base + heavy_slots[i]]..offsets[base + heavy_slots[j - 1]] + PAIR];
                    let mut sent = 0usize;
                    while sent < src.len() {
                        let off = dst_pos % dst.len;
                        let take = (src.len() - sent).min(dst.len - off);
                        dst.copy_h2d_at(off, &src[sent..sent + take], dma)?;
                        sent += take;
                        dst_pos += take;
                    }
                    i = j;
                }
                dma.sync()?;
                let gpu_ms = tg.elapsed().as_secs_f64() * 1000.0;

                let tc = std::time::Instant::now();
                self.cpu_pool.bench_raw_cold_groups(
                    &groups,
                    &self.weights.cold_ptrs[l],
                    &q,
                    &scale,
                    &bias,
                    &mut out_sink,
                );
                let cpu_ms = tc.elapsed().as_secs_f64() * 1000.0;

                let upl_bytes = l_routes * 4608;
                let upl_ms = if upl_bytes > 0 {
                    if upload_host.len() < upl_bytes {
                        upload_host.resize(upl_bytes, 0x3cu8);
                    }
                    let tu = std::time::Instant::now();
                    let mut sent = 0usize;
                    while sent < upl_bytes {
                        let take = (upl_bytes - sent).min(dst.len);
                        dst.copy_h2d_at(0, &upload_host[sent..sent + take], dma)?;
                        sent += take;
                    }
                    dma.sync()?;
                    tu.elapsed().as_secs_f64() * 1000.0
                } else {
                    0.0
                };

                let exp_ms = gpu_ms.max(cpu_ms + upl_ms);
                sum_gpu += gpu_ms;
                sum_cpu += cpu_ms;
                sum_upl += upl_ms;
                sum_exp += exp_ms;
                layer_exp.push(exp_ms);
            }
            layer_exp.sort_by(f64::total_cmp);
            let p95 = layer_exp[(NUM_MOE_LAYERS * 95 / 100).min(NUM_MOE_LAYERS - 1)];
            let saving = (1.0 - sum_exp / ctrl_tot) * 100.0;
            println!(
                "{cutoff:6} | {sum_gpu:7.1} | {sum_cpu:7.1} | {sum_upl:7.1} | {sum_exp:7.1} | {saving:6.2}% | {p95:7.2} | {:9.3} | {tot_routes:6} | {:8.3}",
                p95 / ctrl_p95,
                (tot_saved_slots * PAIR) as f64 / 1e9
            );
        }
        Ok(())
    }
}

fn attention_tiles(tiles: i32, index: usize, gaps: usize) -> std::ops::Range<i32> {
    let edge = |i: usize| (tiles as usize * i / gaps) as i32;
    edge(index)..edge(index + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn causal_tiles_are_ordered_once_even_for_short_windows() {
        let gaps = COLD.div_ceil(SLAB) - 1;
        for tiles in 1..=(MAX / TILE) as i32 {
            let scheduled = (0..gaps).flat_map(|i| attention_tiles(tiles, i, gaps));
            assert!(scheduled.eq(0..tiles));
        }
    }
}
