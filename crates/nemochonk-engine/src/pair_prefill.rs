//! R8: Paired two-window (A, B) shared-expansion prefill using the exact 368 MiB ledger
//! (A=88 MiB, B=88 MiB, C=120 MiB, D=72 MiB; +0 B vs legacy 112+128+128 MiB).
use super::*;
use crate::ffi::{check, HipEvent};

const TILE: usize = 32;
const MAX: usize = 2048;
const COLD: usize = 355;
const SLAB: usize = 32;
const PAIR: usize = 2 * (786432 + 98304);
const MAX_RARE: usize = 2048;
const MIB: usize = 1 << 20;

extern "C" {
    fn nce_pair_sizes(
        out_state: *mut usize,
        out_row: *mut usize,
        out_c: *mut usize,
        out_meta: *mut usize,
    ) -> i32;
    fn nce_pair_init(ptr: *mut u8, map: *const i32, ctx: *const i32, chunks: i32) -> i32;
    fn nce_pair_copy_ctx(ptr: *mut u8, context_dev: *mut u8, tile: i32, s: *mut u8) -> i32;
    fn nce_pair_embed(
        wp: *const u8,
        ws: *const u8,
        tok_ids: *const u32,
        state_ptr: *mut u8,
        n_tokens: i32,
        stream: *mut u8,
    ) -> i32;
    fn nce_pair_read_norm(
        state_ptr: *mut u8,
        read_logit: *const f32,
        norm_w: *const f32,
        eps: f32,
        out_fp16: *mut u8,
        n_tokens: i32,
        stream: *mut u8,
    ) -> i32;
    fn nce_pair_write(
        state_ptr: *mut u8,
        u_fp16: *const u8,
        shared_f32: *const f32,
        write_logit: *const f32,
        ret_logit: *const f32,
        max_forget: f32,
        n_tokens: i32,
        add_shared: i32,
        stream: *mut u8,
    ) -> i32;
    fn nce_pair_norm_hot(
        state_ptr: *mut u8,
        norm_w: *const f32,
        eps: f32,
        out_fp16: *mut u8,
        n_tokens: i32,
        stream: *mut u8,
    ) -> i32;
    fn nce_pair_transfer_r012(
        state_ptr: *mut u8,
        r0: *mut f32,
        r1: *mut f32,
        r2: *mut f32,
        offset: i32,
        save: i32,
        stream: *mut u8,
    ) -> i32;
    fn nce_pair_router(
        gate_logits: *const f32,
        router_biases: *const f32,
        expert_to_slot: *const i16,
        z_latent: *const f32,
        state_ptr: *mut u8,
        layer: i32,
        n_tokens: i32,
        stream: *mut u8,
    ) -> i32;
    fn nce_pair_count_cold(state_ptr: *mut u8, counts_dev: *mut i32, n: i32, stream: *mut u8)
        -> i32;
    fn nce_pair_count_hot(
        state_ptr: *mut u8,
        counts_dev: *mut i32,
        hot_total: i32,
        n: i32,
        stream: *mut u8,
    ) -> i32;
    fn nce_pair_gather_rare(
        state_ptr: *mut u8,
        remap_dev: *const i32,
        n: i32,
        route_ids_dev: *mut i32,
        slots_dev: *mut i32,
        inputs_dev: *mut u8,
        count_dev: *mut i32,
        max_out: i32,
        stream: *mut u8,
    ) -> i32;
    fn nce_pair_scatter_cpu(
        out_c: *mut u8,
        route_ids_dev: *const i32,
        vals_dev: *const f32,
        win_ord: i32,
        n_routes: i32,
        stream: *mut u8,
    ) -> i32;
    fn nce_pair_cold_group_fast(
        wa: *const u8,
        wb: *const u8,
        out_c: *mut u8,
        buf_d: *mut u8,
        bank: *const u8,
        slots: *const i32,
        mask_a: i32,
        mask_b: i32,
        b: i32,
        bank_offset: i32,
        n_each: i32,
        stream: *mut u8,
    ) -> i32;
    fn nce_pair_hot_group_fast(
        wa: *const u8,
        wb: *const u8,
        out_c: *mut u8,
        buf_d: *mut u8,
        w1p: *const u8,
        w1s: *const u8,
        w2p: *const u8,
        w2s: *const u8,
        b: i32,
        first_hot: i32,
        n_each: i32,
        stream: *mut u8,
    ) -> i32;
    fn nce_pair_combine_hot(w: *mut u8, out_c: *const u8, win_ord: i32, n: i32, s: *mut u8) -> i32;
    fn nce_pair_combine_cold(w: *mut u8, out_c: *const u8, win_ord: i32, n: i32, s: *mut u8) -> i32;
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
}

pub(super) fn check_pair_ledger() -> Result<(), EngineError> {
    let (mut st, mut row, mut c, mut meta) = (0, 0, 0, 0);
    unsafe { check(nce_pair_sizes(&mut st, &mut row, &mut c, &mut meta))? };
    if row != 43200 || st > (88 << 20) || c != (120 << 20) || meta > (8 << 20) {
        return Err(EngineError::Invalid(format!(
            "R8 ledger mismatch: row={row} state={st} c={c} meta={meta}"
        )));
    }
    Ok(())
}

/// Partition an ordered list of `(slot, job_count_J)` into contiguous greedy groups
/// respecting `b <= 8 && 48*b + sum(J) <= 512` (128 KiB units inside D's 64 MiB payload).
pub(crate) fn plan_greedy_groups(entries: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < entries.len() {
        let mut b = 0usize;
        let mut j_sum = 0usize;
        let start = i;
        while i < entries.len() && b < 8 {
            let j = entries[i].1;
            debug_assert!(j <= 256);
            if 48 * (b + 1) + (j_sum + j) <= 512 {
                b += 1;
                j_sum += j;
                i += 1;
            } else {
                break;
            }
        }
        assert!(b >= 1, "R8 group budget overflow on entry {:?}", entries[i]);
        out.push((start, i));
    }
    out
}

impl LoadedModel {
    pub fn has_pair_window(&self) -> bool {
        self.window.as_ref().is_some_and(|w| w.paired())
    }

    pub fn prefill_pair(&mut self, ids_a: &[u32], ids_b: &[u32], pos: usize) -> Result<u32, EngineError> {
        if ids_a.len() != MAX
            || ids_b.len() != MAX
            || pos.saturating_add(2 * MAX) > self.max_ctx
            || ids_a.iter().chain(ids_b.iter()).any(|&v| v as usize >= VOCAB_SIZE)
        {
            return Err(EngineError::Invalid("invalid prefill pair window".into()));
        }
        let win = self
            .window
            .as_mut()
            .ok_or_else(|| EngineError::Invalid("window not initialized".into()))?;
        if !win.paired() {
            return Err(EngineError::Invalid("pair window not enabled (set NCE_PAIR_JOBS=1)".into()));
        }
        if win.graphs.is_empty() || win.mqa_graphs.len() != N_MQA {
            return Err(EngineError::Invalid("incomplete prefill graphs".into()));
        }

        let n_tok = MAX as i32;
        let tiles = (MAX / TILE) as i32;
        let pa = win.state.as_mut_ptr(); // A: 88 MiB
        let pb = pa.wrapping_add(88 * MIB);
        let pc = pa.wrapping_add(176 * MIB);
        let pd = pa.wrapping_add(296 * MIB);
        let s = &self.stream;
        s.sync()?;

        let make_ctx = |base_pos: usize, ids: &[u32]| {
            let mut ctx = Vec::with_capacity(MAX / TILE * 34);
            for (t, row) in ids.chunks_exact(TILE).enumerate() {
                let p = (base_pos + t * TILE) as u32;
                ctx.extend([p, p + 1]);
                ctx.extend_from_slice(row);
            }
            ctx
        };
        let ctx_a = make_ctx(pos, ids_a);
        let ctx_b = make_ctx(pos + MAX, ids_b);
        check(unsafe { nce_pair_init(pa, win.map.as_ptr(), ctx_a.as_ptr().cast(), tiles) })?;
        check(unsafe { nce_pair_init(pb, win.map.as_ptr(), ctx_b.as_ptr().cast(), tiles) })?;

        let emb = self.weights.get("tok_embeddings.weight")?;
        for (wp, ids) in [(pa, ids_a), (pb, ids_b)] {
            let tb = unsafe { std::slice::from_raw_parts(ids.as_ptr() as *const u8, ids.len() * 4) };
            win.tok_dev.copy_h2d_at(0, tb, s)?;
            check(unsafe {
                nce_pair_embed(emb.ptr, emb.scale_ptr(), win.tok_dev.as_ptr().cast(), wp, n_tok, s.raw())
            })?;
        }

        let cutoff_cfg = std::env::var("NCE_R6C_CUTOFF")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(8);
        let prof = std::env::var_os("NCE_PROFILE_PAIR").is_some();
        let mut pt = [0.0f64; 8]; // dense, router, mixer, hot, cold_gpu, cpu, scatter+comb, shared
        let hot_total = self.weights.header.hot_per_layer as usize;
        let mut used_compute = [false; 2];

        let enqueue_union_slab = |bank: &mut DeviceBuf,
                                  dma: &HipStream,
                                  dma_done: &HipEvent,
                                  wait_ev: Option<&HipEvent>,
                                  offsets: &[usize],
                                  cold_bank: &[u8],
                                  layer: usize,
                                  slice: &[usize]|
         -> Result<(), EngineError> {
            if let Some(ev) = wait_ev {
                dma.wait_event(ev)?;
            }
            let base = layer * COLD;
            let mut i = 0usize;
            while i < slice.len() {
                let mut j = i + 1;
                while j < slice.len()
                    && slice[j] == slice[j - 1] + 1
                    && offsets[base + slice[j]] == offsets[base + slice[j - 1]] + PAIR
                {
                    j += 1;
                }
                let src = &cold_bank[offsets[base + slice[i]]..offsets[base + slice[j - 1]] + PAIR];
                bank.copy_h2d_at(i * PAIR, src, dma)?;
                i = j;
            }
            dma_done.record(dma)
        };

        let mut rare_ids: [Vec<i32>; 2] = [Vec::with_capacity(MAX_RARE), Vec::with_capacity(MAX_RARE)];
        let mut rare_slots: [Vec<i32>; 2] = [Vec::with_capacity(MAX_RARE), Vec::with_capacity(MAX_RARE)];
        let mut rare_eids: [Vec<usize>; 2] = [Vec::with_capacity(MAX_RARE), Vec::with_capacity(MAX_RARE)];
        let mut rare_in: [Vec<u16>; 2] = [Vec::with_capacity(MAX_RARE * LATENT_DIM), Vec::with_capacity(MAX_RARE * LATENT_DIM)];
        let mut rare_out: [Vec<f32>; 2] = [Vec::with_capacity(MAX_RARE * LATENT_DIM), Vec::with_capacity(MAX_RARE * LATENT_DIM)];
        let mut union_heavy: Vec<usize> = Vec::with_capacity(COLD);
        let mut union_entries: Vec<(usize, usize)> = Vec::with_capacity(COLD);
        let mut hot_entries: Vec<(usize, usize)> = Vec::with_capacity(hot_total);
        let mut hot_counts = [vec![0i32; hot_total], vec![0i32; hot_total]];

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

            if is_dense {
                let tp = std::time::Instant::now();
                let fr = self.weights.get(&format!("layers.{l}.ffn_connection.reader.read_logit"))?;
                let fw = self.weights.get(&format!("layers.{l}.ffn_connection.writer.write_logit"))?;
                let fret = self.weights.get(&format!("layers.{l}.ffn_connection.writer.discount.retention_logit"))?;
                let fnw = self.weights.get(&format!("layers.{l}.ffn_norm.weight"))?;
                let w1 = self.weights.get(&format!("layers.{l}.ffn.ffn.w1.weight"))?;
                let w2 = self.weights.get(&format!("layers.{l}.ffn.ffn.w2.weight"))?;
                let x_fp16 = pc;
                let h_fp16 = unsafe { pc.add(12 * MIB) };
                let y_fp16 = unsafe { pc.add(60 * MIB) };
                for wp in [pa, pb] {
                    check(unsafe { nce_pair_read_norm(wp, fr.as_f32(), fnw.as_f32(), NORM_EPS, x_fp16, n_tok, s.raw()) })?;
                    check(unsafe { nce_wdense_gemm_mx(w1.ptr, w1.scale_ptr(), x_fp16, h_fp16, pd, n_tok, DENSE_INTER, DIM, 1, 0, s.raw()) })?;
                    check(unsafe { nce_wdense_gemm_mx(w2.ptr, w2.scale_ptr(), h_fp16, y_fp16, pd, n_tok, DIM, DENSE_INTER, 0, 0, s.raw()) })?;
                    check(unsafe { nce_pair_write(wp, y_fp16, std::ptr::null(), fw.as_f32(), fret.as_f32(), MAX_FORGET, n_tok, 0, s.raw()) })?;
                }
                if prof { s.sync()?; pt[0] += tp.elapsed().as_secs_f64(); }
                continue;
            }

            let has_moe = is_gdp_moe || MQA_MOE_LAYERS.contains(&l);
            let mut active_mp = 0usize;
            let mut counts_ab = [[0i32; COLD]; 2];
            let mut ga = [false; COLD];
            let mut gb = [false; COLD];

            if has_moe {
                let tp = std::time::Instant::now();
                let mp = moe_slot(l).unwrap();
                active_mp = mp;
                let sr = self.weights.get(&format!("layers.{l}.shortcut_moe_reader.read_logit"))?;
                let sn = self.weights.get(&format!("layers.{l}.shortcut_moe_pre_norm.weight"))?;
                let gate = self.weights.get(&format!("layers.{l}.gate.weight"))?;
                let rbias = self.weights.get(&format!("layers.{l}.router_biases"))?;
                let down = self.weights.get(&format!("layers.{l}.routed_expert_down_proj.weight"))?;
                let x_fp16 = pc;
                let gate_f32 = unsafe { pc.add(12 * MIB) as *mut f32 };
                let z_f32 = unsafe { pc.add(16 * MIB) as *mut f32 };

                for (wo, wp) in [pa, pb].into_iter().enumerate() {
                    check(unsafe { nce_pair_read_norm(wp, sr.as_f32(), sn.as_f32(), NORM_EPS, x_fp16, n_tok, s.raw()) })?;
                    check(unsafe { nce_wdense_gemm_q8(gate.ptr, x_fp16, gate_f32.cast(), pd, n_tok, NUM_EXPERTS as i32, DIM, 1, s.raw()) })?;
                    check(unsafe { nce_wdense_gemm_q8(down.ptr, x_fp16, z_f32.cast(), pd, n_tok, LATENT_DIM as i32, DIM, 1, s.raw()) })?;
                    check(unsafe { nce_pair_router(gate_f32, rbias.as_f32(), self.weights.expert_to_slot_gpu[mp].as_ptr().cast(), z_f32, wp, mp as i32, n_tok, s.raw()) })?;
                    check(unsafe { nce_pair_count_cold(wp, win.counts_dev.as_mut_ptr().cast(), n_tok, s.raw()) })?;
                    check(unsafe { nce_pair_count_hot(wp, win.rare_ids_dev.as_mut_ptr().cast(), hot_total as i32, n_tok, s.raw()) })?;
                    s.sync()?;
                    unsafe {
                        win.counts_dev.copy_d2h_from(0, std::slice::from_raw_parts_mut(counts_ab[wo].as_mut_ptr() as *mut u8, COLD * 4))?;
                        win.rare_ids_dev.copy_d2h_from(0, std::slice::from_raw_parts_mut(hot_counts[wo].as_mut_ptr() as *mut u8, hot_total * 4))?;
                    }
                    let mut cutoff = cutoff_cfg;
                    let mut rare_tot: usize = counts_ab[wo].iter().filter(|&&c| c > 0 && (c as usize) <= cutoff).map(|&c| c as usize).sum();
                    if rare_tot > MAX_RARE {
                        cutoff = 0;
                        rare_tot = 0;
                    }
                    let mut remap = [-1i32; COLD];
                    let g_flag = if wo == 0 { &mut ga } else { &mut gb };
                    for slot in 0..COLD {
                        let c = counts_ab[wo][slot];
                        if c <= 0 {
                            remap[slot] = -1;
                        } else if (c as usize) <= cutoff {
                            remap[slot] = -2;
                        } else {
                            remap[slot] = 0;
                            g_flag[slot] = true;
                        }
                    }
                    rare_ids[wo].clear();
                    rare_slots[wo].clear();
                    rare_eids[wo].clear();
                    rare_in[wo].clear();
                    if rare_tot > 0 {
                        unsafe {
                            win.remap_dev.copy_h2d_at(0, std::slice::from_raw_parts(remap.as_ptr() as *const u8, COLD * 4), s)?;
                        }
                        check(unsafe {
                            nce_pair_gather_rare(
                                wp, win.remap_dev.as_ptr().cast(), n_tok,
                                win.rare_ids_dev.as_mut_ptr().cast(), win.rare_slots_dev.as_mut_ptr().cast(),
                                win.rare_in_dev.as_mut_ptr(), win.rare_count_dev.as_mut_ptr().cast(),
                                MAX_RARE as i32, s.raw(),
                            )
                        })?;
                        s.sync()?;
                        let mut got = 0i32;
                        unsafe {
                            win.rare_count_dev.copy_d2h_from(0, std::slice::from_raw_parts_mut(&mut got as *mut i32 as *mut u8, 4))?;
                        }
                        let n_rare = got as usize;
                        assert_eq!(n_rare, rare_tot);
                        rare_ids[wo].resize(n_rare, 0);
                        rare_slots[wo].resize(n_rare, 0);
                        rare_in[wo].resize(n_rare * LATENT_DIM, 0);
                        unsafe {
                            win.rare_ids_dev.copy_d2h_from(0, std::slice::from_raw_parts_mut(rare_ids[wo].as_mut_ptr() as *mut u8, n_rare * 4))?;
                            win.rare_slots_dev.copy_d2h_from(0, std::slice::from_raw_parts_mut(rare_slots[wo].as_mut_ptr() as *mut u8, n_rare * 4))?;
                            win.rare_in_dev.copy_d2h_from(0, std::slice::from_raw_parts_mut(rare_in[wo].as_mut_ptr() as *mut u8, n_rare * LATENT_DIM * 2))?;
                        }
                        for &sl in &rare_slots[wo] {
                            rare_eids[wo].push(win.slot_to_eid[mp][sl as usize]);
                        }
                    }
                }

                union_heavy.clear();
                union_entries.clear();
                for slot in 0..COLD {
                    if ga[slot] || gb[slot] {
                        let tot = (if ga[slot] { counts_ab[0][slot] } else { 0 })
                            + (if gb[slot] { counts_ab[1][slot] } else { 0 });
                        let j = (tot as usize).div_ceil(16);
                        union_heavy.push(slot);
                        union_entries.push((slot, j));
                    }
                }
                if !union_heavy.is_empty() {
                    let end = SLAB.min(union_heavy.len());
                    enqueue_union_slab(
                        &mut win.bank[0], &win.dma, &win.dma_done[0],
                        used_compute[0].then_some(&win.compute_done[0]),
                        &win.offsets, &self.weights.cold_bank, mp, &union_heavy[..end],
                    )?;
                }
                if prof { pt[1] += tp.elapsed().as_secs_f64(); }
            }

            let is_mqa_moe = MQA_MOE_LAYERS.contains(&l);
            // Causal mixer: GDP runs before experts; MQA tiles interleave across cold heavy slabs!
            let tm = std::time::Instant::now();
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
                let x_fp16 = pc;
                let q_fp16 = unsafe { pc.add(12 * MIB) };
                let k_fp16 = unsafe { pc.add(24 * MIB) };
                let v_fp16 = unsafe { pc.add(60 * MIB) };
                let og_fp16 = unsafe { pc.add(78 * MIB) };
                let beta_f32 = unsafe { pc.add(84 * MIB) as *mut f32 };
                let dec_f32 = unsafe { pc.add(85 * MIB) as *mut f32 };
                let gy_fp16 = unsafe { pc.add(86 * MIB) };
                let u_fp16 = unsafe { pc.add(92 * MIB) };
                for wp in [pa, pb] {
                    check(unsafe { nce_pair_read_norm(wp, ar.as_f32(), anw.as_f32(), NORM_EPS, x_fp16, n_tok, s.raw()) })?;
                    check(unsafe { nce_wdense_gemm_mx(wq.ptr, wq.scale_ptr(), x_fp16, q_fp16, pd, n_tok, 3072, DIM, 0, 0, s.raw()) })?;
                    check(unsafe { nce_wdense_gemm_mx(wk.ptr, wk.scale_ptr(), x_fp16, k_fp16, pd, n_tok, 9216, DIM, 0, 0, s.raw()) })?;
                    check(unsafe { nce_wdense_gemm_mx(wv.ptr, wv.scale_ptr(), x_fp16, v_fp16, pd, n_tok, 4608, DIM, 0, 0, s.raw()) })?;
                    check(unsafe { nce_wdense_gemm_mx(wog.ptr, wog.scale_ptr(), x_fp16, og_fp16, pd, n_tok, 1536, DIM, 0, 0, s.raw()) })?;
                    check(unsafe { nce_wdense_gemm_mx(wb.ptr, wb.scale_ptr(), x_fp16, beta_f32.cast(), pd, n_tok, 72, DIM, 0, 1, s.raw()) })?;
                    check(unsafe { nce_wdense_gemm_mx(wd.ptr, wd.scale_ptr(), x_fp16, dec_f32.cast(), pd, n_tok, 24, DIM, 0, 1, s.raw()) })?;
                    check(unsafe {
                        nce_wdense_gdp(
                            q_fp16, k_fp16, v_fp16,
                            self.gdp_cq[gs].as_mut_f32(), self.gdp_ck[gs].as_mut_f32(), self.gdp_cv[gs].as_mut_f32(),
                            cqw.as_f32(), ckw.as_f32(), cvw.as_f32(),
                            beta_f32, dec_f32, alog.as_f32(), dtb.as_f32(),
                            og_fp16, onw.as_f32(), self.gdp_states[gs].as_mut_f32(), gy_fp16, n_tok, s.raw(),
                        )
                    })?;
                    check(unsafe { nce_wdense_gemm_mx(wo.ptr, wo.scale_ptr(), gy_fp16, u_fp16, pd, n_tok, DIM, 1536, 0, 0, s.raw()) })?;
                    check(unsafe { nce_pair_write(wp, u_fp16, std::ptr::null(), aw.as_f32(), aret.as_f32(), MAX_FORGET, n_tok, 0, s.raw()) })?;
                }
            }
            if prof { s.sync()?; pt[2] += tm.elapsed().as_secs_f64(); }

            if has_moe {
                // Pre-plan shared HOT groups so we can stagger them into cold slab DMA gaps!
                let hb = &self.weights.hot_banks[active_mp];
                hot_entries.clear();
                for h_slot in 0..hot_total {
                    let tot = hot_counts[0][h_slot] + hot_counts[1][h_slot];
                    if tot > 0 {
                        hot_entries.push((h_slot, (tot as usize).div_ceil(16)));
                    }
                }
                let mut hot_groups: Vec<(usize, usize)> = Vec::new();
                let mut h_i = 0usize;
                while h_i < hot_entries.len() {
                    let first_slot = hot_entries[h_i].0;
                    let mut h_j = h_i + 1;
                    let mut j_sum = hot_entries[h_i].1;
                    let mut b = 1usize;
                    while h_j < hot_entries.len()
                        && b < 8
                        && hot_entries[h_j].0 == hot_entries[h_j - 1].0 + 1
                        && 48 * (b + 1) + (j_sum + hot_entries[h_j].1) <= 512
                    {
                        j_sum += hot_entries[h_j].1;
                        b += 1;
                        h_j += 1;
                    }
                    hot_groups.push((first_slot, b));
                    h_i = h_j;
                }
                let mut hot_l = 0.0f64;
                let mut mqa_l = 0.0f64;
                let mut run_hot_range = |g_start: usize, g_end: usize| -> Result<(), EngineError> {
                    let th = std::time::Instant::now();
                    for &(first_slot, b) in &hot_groups[g_start..g_end] {
                        check(unsafe {
                            nce_pair_hot_group_fast(
                                pa, pb, pc, pd,
                                hb.w1p.as_ptr(), hb.w1s.as_ptr(), hb.w2p.as_ptr(), hb.w2s.as_ptr(),
                                b as i32, first_slot as i32, n_tok, s.raw(),
                            )
                        })?;
                    }
                    if prof { hot_l += th.elapsed().as_secs_f64(); }
                    Ok(())
                };
                let ms_opt = if is_mqa_moe { mqa_slot(l) } else { None };
                let total_mqa_tiles = 2 * tiles; // A tiles [0..tiles), then B tiles [tiles..2*tiles)
                let mut run_mqa_range = |range: std::ops::Range<i32>| -> Result<(), EngineError> {
                    if let Some(ms) = ms_opt {
                        let tma = std::time::Instant::now();
                        for g_tile in range {
                            let (wp, tile) = if g_tile < tiles { (pa, g_tile) } else { (pb, g_tile - tiles) };
                            check(unsafe { nce_pair_transfer_r012(wp, self.r0.as_mut_f32(), self.r1.as_mut_f32(), self.r2.as_mut_f32(), tile * TILE as i32, 0, s.raw()) })?;
                            check(unsafe { nce_pair_copy_ctx(wp, self.context.as_mut_ptr(), tile, s.raw()) })?;
                            win.mqa_graphs[ms].launch(s)?;
                            check(unsafe { nce_pair_transfer_r012(wp, self.r0.as_mut_f32(), self.r1.as_mut_f32(), self.r2.as_mut_f32(), tile * TILE as i32, 1, s.raw()) })?;
                        }
                        if prof { mqa_l += tma.elapsed().as_secs_f64(); }
                    }
                    Ok(())
                };

                let tc = std::time::Instant::now();
                let h_len = union_heavy.len();
                let h_slabs = h_len.div_ceil(SLAB);
                let mut ran_cpu = false;
                let mut next_hot = 0usize;
                let mut next_tile = 0i32;
                let h_groups_len = hot_groups.len();
                let hot_per_slab = if h_slabs > 0 { h_groups_len.div_ceil(h_slabs) } else { h_groups_len };

                for index in 0..h_slabs {
                    let cur = index % 2;
                    let first = index * SLAB;
                    let end = (first + SLAB).min(h_len);
                    s.wait_event(&win.dma_done[cur])?;
                    let groups = plan_greedy_groups(&union_entries[first..end]);
                    for (gs_off, ge_off) in groups {
                        let b = ge_off - gs_off;
                        let mut sl_arr = [0i32; 8];
                        let mut ma = 0i32;
                        let mut mb = 0i32;
                        for k in 0..b {
                            let sl = union_heavy[first + gs_off + k];
                            sl_arr[k] = sl as i32;
                            if ga[sl] { ma |= 1 << k; }
                            if gb[sl] { mb |= 1 << k; }
                        }
                        check(unsafe {
                            nce_pair_cold_group_fast(
                                pa, pb, pc, pd, win.bank[cur].as_ptr(),
                                sl_arr.as_ptr(), ma, mb, b as i32, gs_off as i32, n_tok, s.raw(),
                            )
                        })?;
                    }
                    win.compute_done[cur].record(s)?;
                    used_compute[cur] = true;
                    // Queue next slab DMA BEFORE host CPU work / hot stagger!
                    if index + 1 < h_slabs {
                        let nb = (index + 1) % 2;
                        let nfirst = (index + 1) * SLAB;
                        let nend = (nfirst + SLAB).min(h_len);
                        enqueue_union_slab(
                            &mut win.bank[nb], &win.dma, &win.dma_done[nb],
                            used_compute[nb].then_some(&win.compute_done[nb]),
                            &win.offsets, &self.weights.cold_bank, active_mp, &union_heavy[nfirst..nend],
                        )?;
                    }
                    // Stagger hot groups and MQA tiles into the DMA transfer window!
                    if next_hot < h_groups_len {
                        let hend = (next_hot + hot_per_slab).min(h_groups_len);
                        run_hot_range(next_hot, hend)?;
                        next_hot = hend;
                    }
                    if is_mqa_moe && index + 1 < h_slabs {
                        let end_t = (((index + 1) * total_mqa_tiles as usize) / (h_slabs - 1).max(1)).min(total_mqa_tiles as usize) as i32;
                        if end_t > next_tile {
                            run_mqa_range(next_tile..end_t)?;
                            next_tile = end_t;
                        }
                    }
                    if !ran_cpu {
                        ran_cpu = true;
                        let tcpu = std::time::Instant::now();
                        for wo in 0..2 {
                            let nr = rare_eids[wo].len();
                            if nr > 0 {
                                rare_out[wo].resize(nr * LATENT_DIM, 0.0);
                                self.cpu_pool.run_rare_routes_exact(
                                    &rare_eids[wo], &rare_in[wo],
                                    &self.weights.cold_ptrs[active_mp], &mut rare_out[wo],
                                );
                            }
                        }
                        if prof { pt[5] += tcpu.elapsed().as_secs_f64(); }
                    }
                }
                if next_hot < h_groups_len {
                    run_hot_range(next_hot, h_groups_len)?;
                }
                if is_mqa_moe && next_tile < total_mqa_tiles {
                    run_mqa_range(next_tile..total_mqa_tiles)?;
                }
                if prof {
                    pt[2] += mqa_l;
                    pt[3] += hot_l;
                }
                if !ran_cpu {
                    let tcpu = std::time::Instant::now();
                    for wo in 0..2 {
                        let nr = rare_eids[wo].len();
                        if nr > 0 {
                            rare_out[wo].resize(nr * LATENT_DIM, 0.0);
                            self.cpu_pool.run_rare_routes_exact(
                                &rare_eids[wo], &rare_in[wo],
                                &self.weights.cold_ptrs[active_mp], &mut rare_out[wo],
                            );
                        }
                    }
                    if prof { pt[5] += tcpu.elapsed().as_secs_f64(); }
                }
                if prof { s.sync()?; pt[4] += tc.elapsed().as_secs_f64(); }
                let ts = std::time::Instant::now();
                check(unsafe { nce_pair_combine_hot(pa, pc, 0, n_tok, s.raw()) })?;
                check(unsafe { nce_pair_combine_hot(pb, pc, 1, n_tok, s.raw()) })?;
                for wo in 0..2 {
                    let nr = rare_eids[wo].len();
                    if nr > 0 {
                        unsafe {
                            win.rare_ids_dev.copy_h2d_at(0, std::slice::from_raw_parts(rare_ids[wo].as_ptr() as *const u8, nr * 4), s)?;
                            win.rare_out_dev.copy_h2d_at(0, std::slice::from_raw_parts(rare_out[wo].as_ptr() as *const u8, nr * LATENT_DIM * 4), s)?;
                        }
                        check(unsafe { nce_pair_scatter_cpu(pc, win.rare_ids_dev.as_ptr().cast(), win.rare_out_dev.as_ptr().cast(), wo as i32, nr as i32, s.raw()) })?;
                    }
                }
                check(unsafe { nce_pair_combine_cold(pa, pc, 0, n_tok, s.raw()) })?;
                check(unsafe { nce_pair_combine_cold(pb, pc, 1, n_tok, s.raw()) })?;
                if prof { s.sync()?; pt[6] += ts.elapsed().as_secs_f64(); }

                // 3) Shared FFN + up projection + residual write (C is now free; place shared FP32 at C+64 MiB).
                let tsh = std::time::Instant::now();
                let fr = self.weights.get(&format!("layers.{l}.ffn_connection.reader.read_logit"))?;
                let fw = self.weights.get(&format!("layers.{l}.ffn_connection.writer.write_logit"))?;
                let fret = self.weights.get(&format!("layers.{l}.ffn_connection.writer.discount.retention_logit"))?;
                let fnw = self.weights.get(&format!("layers.{l}.ffn_norm.weight"))?;
                let sw1 = self.weights.get(&format!("layers.{l}.shared_experts.w1.weight"))?;
                let sw2 = self.weights.get(&format!("layers.{l}.shared_experts.w2.weight"))?;
                let up = self.weights.get(&format!("layers.{l}.routed_expert_up_proj.weight"))?;
                let lnorm = self.weights.get(&format!("layers.{l}.routed_expert_norm.weight"))?;
                let x_fp16 = pc;
                let sh_fp16 = unsafe { pc.add(12 * MIB) };
                let sh_f32 = unsafe { pc.add(64 * MIB) as *mut f32 };
                let u_fp16 = unsafe { pc.add(3 * MIB) };
                for wp in [pa, pb] {
                    check(unsafe { nce_pair_read_norm(wp, fr.as_f32(), fnw.as_f32(), NORM_EPS, x_fp16, n_tok, s.raw()) })?;
                    check(unsafe { nce_wdense_gemm_mx(sw1.ptr, sw1.scale_ptr(), x_fp16, sh_fp16, pd, n_tok, INTER_DIM as i32, DIM, 1, 0, s.raw()) })?;
                    check(unsafe { nce_wdense_gemm_mx(sw2.ptr, sw2.scale_ptr(), sh_fp16, sh_f32.cast(), pd, n_tok, DIM, INTER_DIM as i32, 0, 1, s.raw()) })?;
                    check(unsafe { nce_pair_norm_hot(wp, lnorm.as_f32(), NORM_EPS, x_fp16, n_tok, s.raw()) })?;
                    check(unsafe { nce_wdense_gemm_q8(up.ptr, x_fp16, u_fp16, pd, n_tok, DIM, LATENT_DIM as i32, 0, s.raw()) })?;
                    check(unsafe { nce_pair_write(wp, u_fp16, sh_f32, fw.as_f32(), fret.as_f32(), MAX_FORGET, n_tok, 1, s.raw()) })?;
                }
                if prof { s.sync()?; pt[7] += tsh.elapsed().as_secs_f64(); }
            }
        }

        if prof {
            println!(
                "[measured] PAIR4096 profile: dense={:.3}s router={:.3}s mixer={:.3}s hot={:.3}s cold_incl_cpu={:.3}s (cpu={:.3}s) scatter_comb={:.3}s shared={:.3}s",
                pt[0], pt[1], pt[2], pt[3], pt[4], pt[5], pt[6], pt[7]
            );
        }

        // Final readout from window B's last 32 rows.
        check(unsafe { nce_pair_transfer_r012(pb, self.r0.as_mut_f32(), self.r1.as_mut_f32(), self.r2.as_mut_f32(), n_tok - 32, 0, s.raw()) })?;
        win.dma.sync()?;
        win.graphs[0].launch(s)?;
        s.sync()?;
        Ok(self.step_params.host_ref().argmax_idx as u32)
    }
}
