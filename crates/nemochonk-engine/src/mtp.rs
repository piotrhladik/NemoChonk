use crate::ffi::{
    add_inplace, argmax_f32, embed_lookup_mxfp4_dev, hot_experts_mxfp4_run, kv_append_fp8_dev,
    mxfp4_gemv, mxfp4_gemv_indexed, q8_0_gemv, rmsnorm_inplace, router_topk10_cpu_dispatch,
    sparse_mqa_fused16_fp8_dev, write_seq_indices_dev, DeviceBuf, EngineError, HipGraph,
    HipStream, MappedMailbox, MappedStepParams, MQA_Q_HEADS, MQA_SPLIT_K, NUM_EXPERTS,
    TOPK_EXPERTS,
};
use crate::loader::{GpuTensor, NchonkDtype, NchonkHeader, TensorEntry, Tier};
use crate::model::LoadedModel;
use memmap2::MmapOptions;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::atomic::Ordering;

const DIM: i32 = 3072;
const LATENT: usize = 768;
const INTER: usize = 4096;
const SHARED_INTER: usize = 4096;
const VOCAB_SIZE: usize = 262_144;
const NORM_EPS: f32 = 1e-5;

const W1P_STRIDE: usize = INTER * (LATENT / 2);
const W1S_STRIDE: usize = INTER * (LATENT / 32);
const W2P_STRIDE: usize = LATENT * (INTER / 2);
const W2S_STRIDE: usize = LATENT * (INTER / 32);

fn run_lin(
    t: GpuTensor,
    x: *const f32,
    y: *mut f32,
    sqrelu: bool,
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
            false,
            s,
        ),
        NchonkDtype::Q8_0 => q8_0_gemv(t.ptr, x, y, t.rows as i32, t.cols as i32, false, s),
        other => Err(EngineError::Invalid(format!("mtp unsupported dtype: {other:?}"))),
    }
}

pub struct MtpDrafter {
    _vram_slab: DeviceBuf,
    tensors: HashMap<String, GpuTensor>,
    pub vram_bytes: usize,
    pub max_ctx: usize,
    pub hot_count_loaded: usize,
    pub hot_route_hits: u64,
    pub hot_route_total: u64,
    pub route_counts: [u64; NUM_EXPERTS],
    step_params: MappedStepParams,
    mb: MappedMailbox,
    graph_h_backbone: Option<HipGraph>,
    graph_h_self: Option<HipGraph>,
    concat: DeviceBuf,
    dummy1: DeviceBuf,
    dummy2: DeviceBuf,
    x0: DeviceBuf,
    x_tmp: DeviceBuf,
    h_sh: DeviceBuf,
    u_tmp: DeviceBuf,
    q: DeviceBuf,
    k: DeviceBuf,
    v: DeviceBuf,
    attn_out: DeviceBuf,
    kv_k_fp8: DeviceBuf,
    kv_ks: DeviceBuf,
    kv_v_fp8: DeviceBuf,
    kv_vs: DeviceBuf,
    topk_idx: DeviceBuf,
    split_partials: DeviceBuf,
    pub frspec_n: usize,
    frspec_idx: DeviceBuf,
    logits: DeviceBuf,
    // Optional hot-expert VRAM bank (fits in ~350 MB free VRAM @ 128K)
    expert_to_slot: DeviceBuf,
    gate_logits: DeviceBuf,
    z_lat: DeviceBuf,
    h_batch: DeviceBuf,
    y_hot: DeviceBuf,
    u_routed: DeviceBuf,
    hot_slots: DeviceBuf,
    hot_weights: DeviceBuf,
    hot_cnt: DeviceBuf,
    hot_w1p: Option<DeviceBuf>,
    hot_w1s: Option<DeviceBuf>,
    hot_w2p: Option<DeviceBuf>,
    hot_w2s: Option<DeviceBuf>,
}

impl MtpDrafter {
    pub fn load(path: &Path, max_ctx: usize, stream: &HipStream) -> Result<Self, EngineError> {
        let mut file = File::open(path)?;
        let mut hdr_buf = [0u8; NchonkHeader::SIZE];
        file.read_exact(&mut hdr_buf)?;
        let header = NchonkHeader::from_bytes(&hdr_buf)
            .ok_or_else(|| EngineError::Invalid("bad .nchonk header for MTP".into()))?;
        file.seek(SeekFrom::Start(header.dir_offset))?;
        let mut dir_bytes = vec![0u8; header.dir_bytes as usize];
        file.read_exact(&mut dir_bytes)?;
        let entries: Vec<TensorEntry> = serde_json::from_slice(&dir_bytes)?;
        let mtp_entries: Vec<&TensorEntry> = entries
            .iter()
            .filter(|e| e.tier == Tier::Vram && e.name.starts_with("mtp_"))
            .collect();
        if mtp_entries.is_empty() {
            return Err(EngineError::Invalid("no mtp_ Vram tensors in .nchonk".into()));
        }
        let mut total = 0usize;
        for e in &mtp_entries {
            total = ((total + 63) & !63) + e.nbytes as usize;
        }
        let mut slab = DeviceBuf::alloc(total)?;
        let mut tensors = HashMap::new();
        let mut off = 0usize;
        for e in &mtp_entries {
            off = (off + 63) & !63;
            let src = unsafe {
                MmapOptions::new()
                    .offset(e.offset)
                    .len(e.nbytes as usize)
                    .map(&file)?
            };
            slab.copy_h2d_at(off, &src, stream)?;
            stream.sync()?;
            tensors.insert(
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
        let mut expert_to_slot = DeviceBuf::alloc(NUM_EXPERTS * 2)?;
        let neg1 = [-1i16; NUM_EXPERTS];
        let nb = unsafe { std::slice::from_raw_parts(neg1.as_ptr() as *const u8, NUM_EXPERTS * 2) };
        expert_to_slot.copy_h2d(nb)?;
        let mut frspec_idx = DeviceBuf::alloc(16384 * 4)?;
        let f_bytes: Vec<u8> = (0..16384i32).flat_map(i32::to_le_bytes).collect();
        frspec_idx.copy_h2d(&f_bytes)?;
        let kv_cap = max_ctx.min(2048);
        Ok(Self {
            _vram_slab: slab,
            tensors,
            vram_bytes: total,
            max_ctx: kv_cap,
            hot_count_loaded: 0,
            hot_route_hits: 0,
            hot_route_total: 0,
            route_counts: [0u64; NUM_EXPERTS],
            step_params: MappedStepParams::alloc()?,
            mb: MappedMailbox::alloc()?,
            graph_h_backbone: None,
            graph_h_self: None,
            concat: DeviceBuf::alloc(DIM as usize * 2 * 4)?,
            dummy1: DeviceBuf::alloc(DIM as usize * 4)?,
            dummy2: DeviceBuf::alloc(DIM as usize * 4)?,
            x0: DeviceBuf::alloc(DIM as usize * 4)?,
            x_tmp: DeviceBuf::alloc(DIM as usize * 4)?,
            h_sh: DeviceBuf::alloc(SHARED_INTER * 4)?,
            u_tmp: DeviceBuf::alloc(DIM as usize * 4)?,
            q: DeviceBuf::alloc(4096 * 4)?,
            k: DeviceBuf::alloc(256 * 4)?,
            v: DeviceBuf::alloc(256 * 4)?,
            attn_out: DeviceBuf::alloc(4096 * 4)?,
            kv_k_fp8: DeviceBuf::alloc(kv_cap * 256)?,
            kv_ks: DeviceBuf::alloc(kv_cap * 4)?,
            kv_v_fp8: DeviceBuf::alloc(kv_cap * 256)?,
            kv_vs: DeviceBuf::alloc(kv_cap * 4)?,
            topk_idx: DeviceBuf::alloc(2048 * 4)?,
            split_partials: DeviceBuf::alloc(MQA_SPLIT_K * MQA_Q_HEADS * 260 * 4)?,
            frspec_n: 0,
            frspec_idx,
            logits: DeviceBuf::alloc(VOCAB_SIZE * 4)?,
            expert_to_slot,
            gate_logits: DeviceBuf::alloc(NUM_EXPERTS * 4)?,
            z_lat: DeviceBuf::alloc(LATENT * 4)?,
            h_batch: DeviceBuf::alloc(TOPK_EXPERTS * INTER * 4)?,
            y_hot: DeviceBuf::alloc(LATENT * 4)?,
            u_routed: DeviceBuf::alloc(DIM as usize * 4)?,
            hot_slots: DeviceBuf::alloc(TOPK_EXPERTS * 4)?,
            hot_weights: DeviceBuf::alloc(TOPK_EXPERTS * 4)?,
            hot_cnt: DeviceBuf::alloc(4)?,
            hot_w1p: None,
            hot_w1s: None,
            hot_w2p: None,
            hot_w2s: None,
        })
    }

    /// Loads N raw MXFP4 MTP experts from a compact binary bundle:
    /// header: u32 count, followed by count * i16 expert_ids, then for each slot:
    /// w1p (1,572,864 B), w1s (98,304 B), w2p (1,572,864 B), w2s (98,304 B).
    pub fn load_hot_experts_bin(
        &mut self,
        path: &Path,
        stream: &HipStream,
    ) -> Result<(), EngineError> {
        let mut f = File::open(path)?;
        let mut cbuf = [0u8; 4];
        f.read_exact(&mut cbuf)?;
        let n = u32::from_le_bytes(cbuf) as usize;
        let mut map = [-1i16; NUM_EXPERTS];
        let mut ids_buf = vec![0u8; n * 2];
        f.read_exact(&mut ids_buf)?;
        for s in 0..n {
            let eid = u16::from_le_bytes([ids_buf[s * 2], ids_buf[s * 2 + 1]]) as usize;
            if eid < NUM_EXPERTS {
                map[eid] = s as i16;
            }
        }
        let mb_bytes = unsafe { std::slice::from_raw_parts(map.as_ptr() as *const u8, NUM_EXPERTS * 2) };
        self.expert_to_slot.copy_h2d(mb_bytes)?;

        let mut w1p = DeviceBuf::alloc(n * W1P_STRIDE)?;
        let mut w1s = DeviceBuf::alloc(n * W1S_STRIDE)?;
        let mut w2p = DeviceBuf::alloc(n * W2P_STRIDE)?;
        let mut w2s = DeviceBuf::alloc(n * W2S_STRIDE)?;
        let mut buf = vec![0u8; W1P_STRIDE];
        for s in 0..n {
            f.read_exact(&mut buf[..W1P_STRIDE])?;
            w1p.copy_h2d_at(s * W1P_STRIDE, &buf[..W1P_STRIDE], stream)?;
            f.read_exact(&mut buf[..W1S_STRIDE])?;
            w1s.copy_h2d_at(s * W1S_STRIDE, &buf[..W1S_STRIDE], stream)?;
            f.read_exact(&mut buf[..W2P_STRIDE])?;
            w2p.copy_h2d_at(s * W2P_STRIDE, &buf[..W2P_STRIDE], stream)?;
            f.read_exact(&mut buf[..W2S_STRIDE])?;
            w2s.copy_h2d_at(s * W2S_STRIDE, &buf[..W2S_STRIDE], stream)?;
        }
        stream.sync()?;
        self.hot_w1p = Some(w1p);
        self.hot_w1s = Some(w1s);
        self.hot_w2p = Some(w2p);
        self.hot_w2s = Some(w2s);
        self.hot_count_loaded = n;
        Ok(())
    }

    pub fn reset(&mut self, stream: &HipStream) -> Result<(), EngineError> {
        self.kv_k_fp8.zero(stream)?;
        self.kv_ks.zero(stream)?;
        self.kv_v_fp8.zero(stream)?;
        self.kv_vs.zero(stream)?;
        Ok(())
    }

    fn get(&self, name: &str) -> Result<GpuTensor, EngineError> {
        self.tensors
            .get(name)
            .copied()
            .ok_or_else(|| EngineError::Invalid(format!("missing mtp tensor: {name}")))
    }

    fn record_step_kernels(
        &mut self,
        model: &LoadedModel,
        use_backbone_h: bool,
    ) -> Result<(), EngineError> {
        let s = &model.stream;
        let emb = model.weights.get("tok_embeddings.weight")?;
        let lm = model.weights.get("output.weight")?;
        let e_ptr = self.concat.as_mut_f32();
        let h_ptr = unsafe { self.concat.as_mut_f32().add(DIM as usize) };
        let d_tok = self.step_params.dev_tok_ptr();
        let d_pos = self.step_params.dev_pos_ptr();

        if use_backbone_h {
            embed_lookup_mxfp4_dev(
                emb.ptr,
                emb.scale_ptr(),
                d_tok,
                DIM,
                e_ptr,
                self.dummy1.as_mut_f32(),
                self.dummy2.as_mut_f32(),
                s,
            )?;
            rmsnorm_inplace(e_ptr, self.get("mtp_norm_e.weight")?.as_f32(), NORM_EPS, DIM, s)?;
            model.readout_hidden(h_ptr)?;
        } else {
            self.concat.zero(s)?;
            embed_lookup_mxfp4_dev(
                emb.ptr,
                emb.scale_ptr(),
                d_tok,
                DIM,
                e_ptr,
                self.dummy1.as_mut_f32(),
                self.dummy2.as_mut_f32(),
                s,
            )?;
            rmsnorm_inplace(e_ptr, self.get("mtp_norm_e.weight")?.as_f32(), NORM_EPS, DIM, s)?;
            add_inplace(h_ptr, self.x0.as_f32(), DIM, s)?;
        }
        rmsnorm_inplace(h_ptr, self.get("mtp_norm_h.weight")?.as_f32(), NORM_EPS, DIM, s)?;
        run_lin(self.get("mtp_linear.weight")?, self.concat.as_f32(), self.x0.as_mut_f32(), false, s)?;

        // Always compute router top-10 (measures real MTP expert histogram + hot hit rate!)
        self.x_tmp.zero(s)?;
        add_inplace(self.x_tmp.as_mut_f32(), self.x0.as_f32(), DIM, s)?;
        rmsnorm_inplace(
            self.x_tmp.as_mut_f32(),
            self.get("mtp_layers.0.shortcut_moe_pre_norm.weight")?.as_f32(),
            NORM_EPS,
            DIM,
            s,
        )?;
        run_lin(
            self.get("mtp_layers.0.gate.weight")?,
            self.x_tmp.as_f32(),
            self.gate_logits.as_mut_f32(),
            false,
            s,
        )?;
        run_lin(
            self.get("mtp_layers.0.routed_expert_down_proj.weight")?,
            self.x_tmp.as_f32(),
            self.z_lat.as_mut_f32(),
            false,
            s,
        )?;
        router_topk10_cpu_dispatch(
            self.gate_logits.as_f32(),
            self.get("mtp_layers.0.router_biases")?.as_f32(),
            self.expert_to_slot.as_ptr() as *const i16,
            self.z_lat.as_f32(),
            &self.mb,
            0,
            1,
            self.hot_slots.as_mut_ptr() as *mut i32,
            self.hot_weights.as_mut_f32(),
            self.hot_cnt.as_mut_ptr() as *mut u32,
            s,
        )?;

        // Sparse MQA attention (NoPE, ctx <= 2048 -> DSA bypass)
        self.x_tmp.zero(s)?;
        add_inplace(self.x_tmp.as_mut_f32(), self.x0.as_f32(), DIM, s)?;
        rmsnorm_inplace(
            self.x_tmp.as_mut_f32(),
            self.get("mtp_layers.0.attention_norm.weight")?.as_f32(),
            NORM_EPS,
            DIM,
            s,
        )?;
        run_lin(self.get("mtp_layers.0.attention.wq.weight")?, self.x_tmp.as_f32(), self.q.as_mut_f32(), false, s)?;
        run_lin(self.get("mtp_layers.0.attention.wk.weight")?, self.x_tmp.as_f32(), self.k.as_mut_f32(), false, s)?;
        run_lin(self.get("mtp_layers.0.attention.wv.weight")?, self.x_tmp.as_f32(), self.v.as_mut_f32(), false, s)?;
        kv_append_fp8_dev(self.k.as_f32(), self.kv_k_fp8.as_mut_ptr(), self.kv_ks.as_mut_f32(), d_pos, 256, s)?;
        kv_append_fp8_dev(self.v.as_f32(), self.kv_v_fp8.as_mut_ptr(), self.kv_vs.as_mut_f32(), d_pos, 256, s)?;
        write_seq_indices_dev(self.topk_idx.as_mut_ptr() as *mut i32, d_pos, s)?;
        sparse_mqa_fused16_fp8_dev(
            self.q.as_f32(),
            self.kv_k_fp8.as_ptr(),
            self.kv_ks.as_f32(),
            self.kv_v_fp8.as_ptr(),
            self.kv_vs.as_f32(),
            self.topk_idx.as_ptr() as *const i32,
            self.split_partials.as_mut_f32(),
            self.attn_out.as_mut_f32(),
            d_pos,
            s,
        )?;
        run_lin(self.get("mtp_layers.0.attention.wo.weight")?, self.attn_out.as_f32(), self.u_tmp.as_mut_f32(), false, s)?;
        add_inplace(self.x0.as_mut_f32(), self.u_tmp.as_f32(), DIM, s)?;

        // Shared expert
        self.x_tmp.zero(s)?;
        add_inplace(self.x_tmp.as_mut_f32(), self.x0.as_f32(), DIM, s)?;
        rmsnorm_inplace(
            self.x_tmp.as_mut_f32(),
            self.get("mtp_layers.0.ffn_norm.weight")?.as_f32(),
            NORM_EPS,
            DIM,
            s,
        )?;
        run_lin(self.get("mtp_layers.0.shared_experts.w1.weight")?, self.x_tmp.as_f32(), self.h_sh.as_mut_f32(), true, s)?;
        run_lin(self.get("mtp_layers.0.shared_experts.w2.weight")?, self.h_sh.as_f32(), self.u_tmp.as_mut_f32(), false, s)?;
        add_inplace(self.x0.as_mut_f32(), self.u_tmp.as_f32(), DIM, s)?;

        // Optional hot routed experts (VRAM-only, zero CPU wait!)
        if let (Some(w1p), Some(w1s), Some(w2p), Some(w2s)) = (
            self.hot_w1p.as_ref(),
            self.hot_w1s.as_ref(),
            self.hot_w2p.as_ref(),
            self.hot_w2s.as_ref(),
        ) {
            hot_experts_mxfp4_run(
                w1p.as_ptr(),
                w1s.as_ptr(),
                w2p.as_ptr(),
                w2s.as_ptr(),
                self.hot_slots.as_ptr() as *const i32,
                self.hot_weights.as_f32(),
                self.hot_cnt.as_ptr() as *const u32,
                self.z_lat.as_f32(),
                self.h_batch.as_mut_f32(),
                self.y_hot.as_mut_f32(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
                0,
                s,
            )?;
            rmsnorm_inplace(
                self.y_hot.as_mut_f32(),
                self.get("mtp_layers.0.routed_expert_norm.weight")?.as_f32(),
                NORM_EPS,
                LATENT as i32,
                s,
            )?;
            run_lin(
                self.get("mtp_layers.0.routed_expert_up_proj.weight")?,
                self.y_hot.as_f32(),
                self.u_routed.as_mut_f32(),
                false,
                s,
            )?;
            add_inplace(self.x0.as_mut_f32(), self.u_routed.as_f32(), DIM, s)?;
        }

        // Final norm + shared LM head (full 262K or FR-Spec 16K shortlist)
        self.x_tmp.zero(s)?;
        add_inplace(self.x_tmp.as_mut_f32(), self.x0.as_f32(), DIM, s)?;
        rmsnorm_inplace(self.x_tmp.as_mut_f32(), self.get("mtp_norm.weight")?.as_f32(), NORM_EPS, DIM, s)?;
        if self.frspec_n > 0 {
            let n_idx = self.frspec_n as i32;
            mxfp4_gemv_indexed(
                lm.ptr,
                lm.scale_ptr(),
                self.x_tmp.as_f32(),
                self.frspec_idx.as_ptr() as *const i32,
                self.logits.as_mut_f32(),
                n_idx,
                DIM,
                s,
            )?;
            argmax_f32(
                self.logits.as_f32(),
                n_idx,
                self.step_params.dev_argmax_idx_ptr(),
                self.step_params.dev_argmax_val_ptr(),
                s,
            )?;
        } else {
            run_lin(lm, self.x_tmp.as_f32(), self.logits.as_mut_f32(), false, s)?;
            argmax_f32(
                self.logits.as_f32(),
                VOCAB_SIZE as i32,
                self.step_params.dev_argmax_idx_ptr(),
                self.step_params.dev_argmax_val_ptr(),
                s,
            )?;
        }
        Ok(())
    }

    pub fn sub_profile(&mut self, model: &LoadedModel) -> Result<(), EngineError> {
        let s = &model.stream;
        let emb = model.weights.get("tok_embeddings.weight")?;
        let lm = model.weights.get("output.weight")?;
        let e_ptr = self.concat.as_mut_f32();
        let h_ptr = unsafe { self.concat.as_mut_f32().add(DIM as usize) };
        let d_tok = self.step_params.dev_tok_ptr();
        let d_pos = self.step_params.dev_pos_ptr();
        self.step_params.host_mut().token_id = 1;
        self.step_params.host_mut().pos = 16;

        macro_rules! timed {
            ($label:expr, $body:block) => {{
                s.sync()?;
                let t0 = std::time::Instant::now();
                $body
                s.sync()?;
                println!("  [MTP SUB] {:16} = {:.4} ms", $label, t0.elapsed().as_secs_f64() * 1e3);
            }};
        }
        timed!("eh_proj", {
            embed_lookup_mxfp4_dev(emb.ptr, emb.scale_ptr(), d_tok, DIM, e_ptr, self.dummy1.as_mut_f32(), self.dummy2.as_mut_f32(), s)?;
            rmsnorm_inplace(e_ptr, self.get("mtp_norm_e.weight")?.as_f32(), NORM_EPS, DIM, s)?;
            model.readout_hidden(h_ptr)?;
            rmsnorm_inplace(h_ptr, self.get("mtp_norm_h.weight")?.as_f32(), NORM_EPS, DIM, s)?;
            run_lin(self.get("mtp_linear.weight")?, self.concat.as_f32(), self.x0.as_mut_f32(), false, s)?;
        });
        timed!("router_topk10", {
            run_lin(self.get("mtp_layers.0.gate.weight")?, self.x_tmp.as_f32(), self.gate_logits.as_mut_f32(), false, s)?;
            run_lin(self.get("mtp_layers.0.routed_expert_down_proj.weight")?, self.x_tmp.as_f32(), self.z_lat.as_mut_f32(), false, s)?;
            router_topk10_cpu_dispatch(self.gate_logits.as_f32(), self.get("mtp_layers.0.router_biases")?.as_f32(), self.expert_to_slot.as_ptr() as *const i16, self.z_lat.as_f32(), &self.mb, 0, 1, self.hot_slots.as_mut_ptr() as *mut i32, self.hot_weights.as_mut_f32(), self.hot_cnt.as_mut_ptr() as *mut u32, s)?;
        });
        timed!("mqa_attn", {
            run_lin(self.get("mtp_layers.0.attention.wq.weight")?, self.x_tmp.as_f32(), self.q.as_mut_f32(), false, s)?;
            run_lin(self.get("mtp_layers.0.attention.wk.weight")?, self.x_tmp.as_f32(), self.k.as_mut_f32(), false, s)?;
            run_lin(self.get("mtp_layers.0.attention.wv.weight")?, self.x_tmp.as_f32(), self.v.as_mut_f32(), false, s)?;
            kv_append_fp8_dev(self.k.as_f32(), self.kv_k_fp8.as_mut_ptr(), self.kv_ks.as_mut_f32(), d_pos, 256, s)?;
            kv_append_fp8_dev(self.v.as_f32(), self.kv_v_fp8.as_mut_ptr(), self.kv_vs.as_mut_f32(), d_pos, 256, s)?;
            write_seq_indices_dev(self.topk_idx.as_mut_ptr() as *mut i32, d_pos, s)?;
            sparse_mqa_fused16_fp8_dev(self.q.as_f32(), self.kv_k_fp8.as_ptr(), self.kv_ks.as_f32(), self.kv_v_fp8.as_ptr(), self.kv_vs.as_f32(), self.topk_idx.as_ptr() as *const i32, self.split_partials.as_mut_f32(), self.attn_out.as_mut_f32(), d_pos, s)?;
            run_lin(self.get("mtp_layers.0.attention.wo.weight")?, self.attn_out.as_f32(), self.u_tmp.as_mut_f32(), false, s)?;
        });
        timed!("shared_ffn", {
            run_lin(self.get("mtp_layers.0.shared_experts.w1.weight")?, self.x_tmp.as_f32(), self.h_sh.as_mut_f32(), true, s)?;
            run_lin(self.get("mtp_layers.0.shared_experts.w2.weight")?, self.h_sh.as_f32(), self.u_tmp.as_mut_f32(), false, s)?;
        });
        timed!("lm_head_262k", {
            run_lin(lm, self.x_tmp.as_f32(), self.logits.as_mut_f32(), false, s)?;
        });
        timed!("lm_head_16k", {
            mxfp4_gemv_indexed(lm.ptr, lm.scale_ptr(), self.x_tmp.as_f32(), self.frspec_idx.as_ptr() as *const i32, self.logits.as_mut_f32(), 16384, DIM, s)?;
        });
        timed!("argmax_16k", {
            argmax_f32(self.logits.as_f32(), 16384, self.step_params.dev_argmax_idx_ptr(), self.step_params.dev_argmax_val_ptr(), s)?;
        });
        Ok(())
    }

    pub fn capture_graphs(&mut self, model: &LoadedModel) -> Result<(), EngineError> {
        model.stream.sync()?;
        HipGraph::begin_capture(&model.stream)?;
        self.record_step_kernels(model, true)?;
        self.graph_h_backbone = Some(HipGraph::end_and_instantiate(&model.stream)?);

        HipGraph::begin_capture(&model.stream)?;
        self.record_step_kernels(model, false)?;
        self.graph_h_self = Some(HipGraph::end_and_instantiate(&model.stream)?);
        Ok(())
    }

    pub fn step_graph(
        &mut self,
        model: &LoadedModel,
        tok_id: u32,
        use_backbone_h: bool,
        pos: usize,
        track_routes: bool,
    ) -> Result<u32, EngineError> {
        if pos >= self.max_ctx {
            return Err(EngineError::Invalid("mtp ctx exceeded".into()));
        }
        self.mb.host_ref().req_seq.store(0, Ordering::Release);
        {
            let p = self.step_params.host_mut();
            p.token_id = tok_id;
            p.pos = pos as i32;
        }
        let g = if use_backbone_h {
            self.graph_h_backbone.as_ref()
        } else {
            self.graph_h_self.as_ref()
        }
        .ok_or_else(|| EngineError::Invalid("mtp graph not captured".into()))?;
        g.launch(&model.stream)?;
        model.stream.sync()?;
        if track_routes {
            let mb_r = self.mb.host_ref();
            self.hot_route_hits += mb_r.hot_count as u64;
            self.hot_route_total += (mb_r.hot_count + mb_r.cold_count) as u64;
            for k in 0..TOPK_EXPERTS {
                let eid = mb_r.topk_ids[k] as usize;
                if eid < NUM_EXPERTS {
                    self.route_counts[eid] += 1;
                }
            }
        }
        Ok(self.step_params.host_ref().argmax_idx as u32)
    }
}
