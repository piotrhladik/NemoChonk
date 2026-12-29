use std::ffi::CStr;
use std::ptr::NonNull;
use std::sync::atomic::AtomicU32;
use thiserror::Error;

pub const LATENT_DIM: usize = 768;
pub const INTER_DIM: usize = 4096;
pub const TOPK_EXPERTS: usize = 10;
pub const NUM_EXPERTS: usize = 512;
pub const NUM_MOE_LAYERS: usize = 28;
pub const MQA_Q_HEADS: usize = 16;
pub const MQA_SPLIT_K: usize = 32;

#[derive(Error, Debug)]
pub enum EngineError {
    #[error("HIP error ({code}): {message}")]
    Hip { code: i32, message: String },
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid model/state: {0}")]
    Invalid(String),
}

#[repr(C, align(64))]
pub struct EngineMailbox {
    pub req_seq: AtomicU32,
    pub req_pad: [u32; 15],

    pub ack_seq: AtomicU32,
    pub ack_pad: [u32; 15],

    pub layer_id: u32,
    pub cold_count: u32,
    pub cold_ids: [u32; TOPK_EXPERTS],
    pub cold_weights: [f32; TOPK_EXPERTS],
    pub hot_count: u32,
    pub pad2: u32,
    pub topk_ids: [u32; TOPK_EXPERTS],
    pub x_latent: [u16; LATENT_DIM],
    pub y_cold: [u16; LATENT_DIM],
}

extern "C" {
    fn nce_init_device(
        name_buf: *mut u8,
        name_len: i32,
        total_mem: *mut u64,
        wall_clk_khz: *mut i32,
    ) -> i32;
    fn nce_mem_get_info(free_mem: *mut u64, total_mem: *mut u64) -> i32;
    fn nce_gpu_arch(buf: *mut u8, buf_len: i32) -> i32;
    fn nce_alloc_device(bytes: u64, out_ptr: *mut *mut u8) -> i32;
    fn nce_free_device(ptr: *mut u8) -> i32;
    fn nce_memset_zero(ptr: *mut u8, bytes: u64, stream: *mut u8) -> i32;
    fn nce_memcpy_h2d(dst: *mut u8, src: *const u8, bytes: u64) -> i32;
    fn nce_memcpy_h2d_async(dst: *mut u8, src: *const u8, bytes: u64, stream: *mut u8) -> i32;
    fn nce_memcpy_d2h(dst: *mut u8, src: *const u8, bytes: u64) -> i32;
    fn nce_stream_create(out_stream: *mut *mut u8) -> i32;
    fn nce_stream_destroy(stream: *mut u8) -> i32;
    fn nce_stream_sync(stream: *mut u8) -> i32;
    fn nce_event_create(out_event: *mut *mut u8) -> i32;
    fn nce_event_destroy(event: *mut u8) -> i32;
    fn nce_event_record(event: *mut u8, stream: *mut u8) -> i32;
    fn nce_stream_wait_event(stream: *mut u8, event: *mut u8) -> i32;
    fn nce_last_error(buf: *mut u8, buf_len: i32) -> i32;
    fn nce_alloc_mapped_buf(bytes: u64, out_host: *mut *mut u8, out_dev: *mut *mut u8) -> i32;
    fn nce_free_mapped_buf(host_ptr: *mut u8) -> i32;

    fn nce_embed_lookup_mxfp4(
        w_packed: *const u8,
        w_scale: *const u8,
        token_id: u32,
        dim: i32,
        r0: *mut f32,
        r1: *mut f32,
        r2: *mut f32,
        stream: *mut u8,
    ) -> i32;
    fn nce_wide_read_only(
        r0: *const f32,
        r1: *const f32,
        r2: *const f32,
        read_logit: *const f32,
        dim: i32,
        out_x: *mut f32,
        stream: *mut u8,
    ) -> i32;
    fn nce_wide_read_rmsnorm(
        r0: *const f32,
        r1: *const f32,
        r2: *const f32,
        read_logit: *const f32,
        norm_w: *const f32,
        eps: f32,
        dim: i32,
        out_x: *mut f32,
        stream: *mut u8,
    ) -> i32;
    fn nce_wide_read_layernorm(
        x_in: *const f32,
        ln_w: *const f32,
        ln_b: *const f32,
        eps: f32,
        dim: i32,
        out_x: *mut f32,
        stream: *mut u8,
    ) -> i32;
    fn nce_rmsnorm_inplace(
        x: *mut f32,
        norm_w: *const f32,
        eps: f32,
        dim: i32,
        stream: *mut u8,
    ) -> i32;
    fn nce_wide_write(
        r0: *mut f32,
        r1: *mut f32,
        r2: *mut f32,
        u: *const f32,
        write_logit: *const f32,
        retention_logit: *const f32,
        max_forget: f32,
        dim: i32,
        stream: *mut u8,
    ) -> i32;
    fn nce_add_inplace(dst: *mut f32, src: *const f32, n: i32, stream: *mut u8) -> i32;
    fn nce_scale_inplace(dst: *mut f32, scale: f32, n: i32, stream: *mut u8) -> i32;
    fn nce_mxfp4_gemv_indexed(
        w_packed: *const u8,
        w_scale: *const u8,
        x: *const f32,
        vocab_idx: *const i32,
        y_short: *mut f32,
        n_idx: i32,
        cols: i32,
        stream: *mut u8,
    ) -> i32;
    fn nce_mxfp4_gemv(
        w_packed: *const u8,
        w_scale: *const u8,
        x: *const f32,
        y: *mut f32,
        rows: i32,
        cols: i32,
        apply_sqrelu: i32,
        accum: i32,
        stream: *mut u8,
    ) -> i32;
    fn nce_q8_0_gemv(
        w_q8: *const u8,
        x: *const f32,
        y: *mut f32,
        rows: i32,
        cols: i32,
        accum: i32,
        stream: *mut u8,
    ) -> i32;
    fn nce_gdp_decode_step_fp32(
        q_in: *const f32,
        k_in: *const f32,
        v_in: *const f32,
        conv_q_state: *mut f32,
        conv_k_state: *mut f32,
        conv_v_state: *mut f32,
        conv_q_w: *const f32,
        conv_k_w: *const f32,
        conv_v_w: *const f32,
        beta_raw: *const f32,
        decay_raw: *const f32,
        a_log: *const f32,
        dt_bias: *const f32,
        o_gate_raw: *const f32,
        o_norm_w: *const f32,
        state: *mut f32,
        y_out: *mut f32,
        hot: *const *const u8,
        stream: *mut u8,
    ) -> i32;
    fn nce_kv_append_fp8(
        src: *const f32,
        cache_fp8: *mut u8,
        cache_scales: *mut f32,
        pos: i32,
        dim: i32,
        stream: *mut u8,
    ) -> i32;
    fn nce_write_seq_indices(idx_out: *mut i32, n: i32, stream: *mut u8) -> i32;
    fn nce_dsa_indexer_score_fp8(
        q_idx: *const f32,
        w_idx: *const f32,
        k_idx_fp8: *const u8,
        k_idx_scales: *const f32,
        out_scores: *mut f32,
        scratch: *mut u32,
        seq_len: i32,
        stream: *mut u8,
    ) -> i32;
    fn nce_dsa_topk_2048_multiblock(
        scores: *const f32,
        out_indices: *mut i32,
        scratch: *mut u32,
        seq_len: i32,
        topk: i32,
        stream: *mut u8,
    ) -> i32;
    fn nce_sparse_mqa_fused16_fp8(
        q_attn: *const f32,
        k_cache_fp8: *const u8,
        k_scales: *const f32,
        v_cache_fp8: *const u8,
        v_scales: *const f32,
        topk_indices: *const i32,
        split_partials: *mut f32,
        out: *mut f32,
        n_selected: i32,
        stream: *mut u8,
    ) -> i32;
    pub(crate) fn nce_router_topk10_cpu_dispatch(
        gate_logits: *const f32,
        router_biases: *const f32,
        expert_to_slot: *const i16,
        z_latent: *const f32,
        mb_dev: *mut u8,
        layer_id: u32,
        seq: u32,
        out_hot_slots: *mut i32,
        out_hot_weights: *mut f32,
        out_hot_count: *mut u32,
        stream: *mut u8,
    ) -> i32;
    fn nce_gdp_inputs(
        p: *const *const u8,
        scales: *const *const u8,
        out: *const *mut f32,
        x: *const f32,
        solo: i32,
        stream: *mut u8,
    ) -> i32;
    fn nce_layout_inplace(
        p: *mut u8,
        s: *mut u8,
        tp: *mut u8,
        ts: *mut u8,
        n: i32,
        capacity: i32,
        inverse: i32,
        stream: *mut u8,
    ) -> i32;
    fn nce_layout(
        src: *const u8,
        ss: *const u8,
        dst: *mut u8,
        ds: *mut u8,
        slots: i32,
        inverse: i32,
        stream: *mut u8,
    ) -> i32;
    fn nce_hot_experts_mxfp4_run(
        w1_p_base: *const u8,
        w1_s_base: *const u8,
        w2_p_base: *const u8,
        w2_s_base: *const u8,
        hot_slots: *const i32,
        hot_weights: *const f32,
        hot_count: *const u32,
        z_latent: *const f32,
        h_batch: *mut f32,
        y_accum: *mut f32,
        workspace: *mut u8,
        mailbox: *mut u8,
        seq: u32,
        phase: i32,
        stream: *mut u8,
    ) -> i32;
    fn nce_argmax_f32(
        logits: *const f32,
        n: i32,
        out_idx: *mut i32,
        out_val: *mut f32,
        stream: *mut u8,
    ) -> i32;
    fn nce_wait_mailbox_and_add_cold(
        mb_dev: *mut u8,
        expected_seq: u32,
        y_hot: *mut f32,
        stream: *mut u8,
    ) -> i32;
    fn nce_embed_lookup_mxfp4_dev(
        w_packed: *const u8,
        w_scale: *const u8,
        d_token_id: *const u32,
        dim: i32,
        r0: *mut f32,
        r1: *mut f32,
        r2: *mut f32,
        stream: *mut u8,
    ) -> i32;
    fn nce_kv_append_fp8_dev(
        src: *const f32,
        cache_fp8: *mut u8,
        cache_scales: *mut f32,
        d_pos: *const i32,
        dim: i32,
        stream: *mut u8,
    ) -> i32;
    fn nce_capture_width(width: i32);
    fn nce_dsa_dynamic(
        q: *const f32,
        w: *const f32,
        k: *const u8,
        scales: *const f32,
        scores: *mut f32,
        scratch: *mut u32,
        out: *mut i32,
        length: *const i32,
        capacity: i32,
        stream: *mut u8,
    ) -> i32;
    fn nce_write_seq_indices_dev(idx_out: *mut i32, d_pos: *const i32, stream: *mut u8) -> i32;
    fn nce_sparse_mqa_fused16_fp8_dev(
        q_attn: *const f32,
        k_cache_fp8: *const u8,
        k_scales: *const f32,
        v_cache_fp8: *const u8,
        v_scales: *const f32,
        topk_indices: *const i32,
        split_partials: *mut f32,
        out: *mut f32,
        d_pos: *const i32,
        stream: *mut u8,
    ) -> i32;
    fn nce_stream_query(stream: *mut u8) -> i32;
    fn nce_stream_begin_capture(stream: *mut u8) -> i32;
    fn nce_stream_end_capture(stream: *mut u8, out_graph: *mut *mut u8) -> i32;
    fn nce_graph_instantiate(graph: *mut u8, out_exec: *mut *mut u8) -> i32;
    fn nce_graph_launch(graph_exec: *mut u8, stream: *mut u8) -> i32;
    fn nce_graph_destroy(graph: *mut u8, graph_exec: *mut u8) -> i32;
}

pub(crate) fn check(rc: i32) -> Result<(), EngineError> {
    if rc == 0 {
        return Ok(());
    }
    let mut buf = [0u8; 512];
    unsafe { nce_last_error(buf.as_mut_ptr(), buf.len() as i32) };
    let msg = CStr::from_bytes_until_nul(&buf)
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|_| "unknown HIP error".to_string());
    Err(EngineError::Hip {
        code: rc,
        message: msg,
    })
}

pub fn configure_rocm_env() {
    if std::env::var_os("AMD_LOG_LEVEL").is_none() {
        std::env::set_var("AMD_LOG_LEVEL", "0");
    }
    let tmp_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("hip_tmp")))
        .unwrap_or_else(|| std::env::temp_dir().join("nemochonk_hip_tmp"));
    if std::fs::create_dir_all(&tmp_dir).is_ok() {
        std::env::set_var("TMP", &tmp_dir);
        std::env::set_var("TEMP", &tmp_dir);
        std::env::set_var("TMPDIR", &tmp_dir);
    }
}

pub fn gpu_arch() -> Result<String, EngineError> {
    let mut buf = [0u8; 64];
    check(unsafe { nce_gpu_arch(buf.as_mut_ptr(), buf.len() as i32) })?;
    let s = CStr::from_bytes_until_nul(&buf)
        .map(|c| c.to_string_lossy().into_owned())
        .unwrap_or_default();
    Ok(s)
}

pub fn mem_get_info() -> Result<(u64, u64), EngineError> {
    let mut free_mem = 0u64;
    let mut total_mem = 0u64;
    check(unsafe { nce_mem_get_info(&mut free_mem, &mut total_mem) })?;
    Ok((free_mem, total_mem))
}

pub fn init_device() -> Result<(String, u64, i32), EngineError> {
    let mut name = [0u8; 256];
    let mut total_mem = 0u64;
    let mut wall_clk = 100_000i32;
    check(unsafe {
        nce_init_device(
            name.as_mut_ptr(),
            name.len() as i32,
            &mut total_mem,
            &mut wall_clk,
        )
    })?;
    let name_str = CStr::from_bytes_until_nul(&name)
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|_| "AMD GPU".to_string());
    Ok((name_str, total_mem, wall_clk))
}

static DEVICE_BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub fn device_bytes() -> usize {
    DEVICE_BYTES.load(std::sync::atomic::Ordering::Relaxed)
}
pub struct DeviceBuf {
    ptr: NonNull<u8>,
    pub len: usize,
}
unsafe impl Send for DeviceBuf {}
unsafe impl Sync for DeviceBuf {}

impl DeviceBuf {
    pub fn alloc(bytes: usize) -> Result<Self, EngineError> {
        let alloc_bytes = bytes.max(64);
        let mut p: *mut u8 = std::ptr::null_mut();
        check(unsafe { nce_alloc_device(alloc_bytes as u64, &mut p) })?;
        let ptr = NonNull::new(p).ok_or_else(|| EngineError::Hip {
            code: -1,
            message: "hipMalloc returned null".into(),
        })?;
        DEVICE_BYTES.fetch_add(alloc_bytes, std::sync::atomic::Ordering::Relaxed);
        Ok(Self {
            ptr,
            len: alloc_bytes,
        })
    }

    pub fn zero(&mut self, stream: &HipStream) -> Result<(), EngineError> {
        check(unsafe { nce_memset_zero(self.ptr.as_ptr(), self.len as u64, stream.raw()) })
    }

    pub fn copy_h2d(&mut self, src: &[u8]) -> Result<(), EngineError> {
        if src.len() > self.len {
            return Err(EngineError::Invalid(format!(
                "h2d overflow {} > {}",
                src.len(),
                self.len
            )));
        }
        check(unsafe { nce_memcpy_h2d(self.ptr.as_ptr(), src.as_ptr(), src.len() as u64) })
    }

    pub fn copy_h2d_at(
        &mut self,
        offset: usize,
        src: &[u8],
        stream: &HipStream,
    ) -> Result<(), EngineError> {
        if offset + src.len() > self.len {
            return Err(EngineError::Invalid(format!(
                "h2d_at overflow {} > {}",
                offset + src.len(),
                self.len
            )));
        }
        check(unsafe {
            nce_memcpy_h2d_async(
                self.ptr.as_ptr().add(offset),
                src.as_ptr(),
                src.len() as u64,
                stream.raw(),
            )
        })
    }

    pub fn copy_d2h(&self, dst: &mut [u8]) -> Result<(), EngineError> {
        self.copy_d2h_from(0,dst)
    }
    pub fn copy_d2h_from(&self, offset:usize, dst:&mut[u8])->Result<(),EngineError>{
        if offset>self.len || dst.len()>self.len-offset {return Err(EngineError::Invalid("d2h range".into()));}
        if dst.len() > self.len {
            return Err(EngineError::Invalid(format!(
                "d2h overflow {} > {}",
                dst.len(),
                self.len
            )));
        }
        check(unsafe { nce_memcpy_d2h(dst.as_mut_ptr(), self.ptr.as_ptr().add(offset), dst.len() as u64) })
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }
    pub fn as_f32(&self) -> *const f32 {
        self.ptr.as_ptr() as *const f32
    }
    pub fn as_mut_f32(&mut self) -> *mut f32 {
        self.ptr.as_ptr() as *mut f32
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        DEVICE_BYTES.fetch_sub(self.len, std::sync::atomic::Ordering::Relaxed);
        unsafe {
            let _ = nce_free_device(self.ptr.as_ptr());
        }
    }
}

pub struct HipStream {
    ptr: *mut u8,
}
unsafe impl Send for HipStream {}
unsafe impl Sync for HipStream {}

impl HipStream {
    pub fn new() -> Result<Self, EngineError> {
        let mut p: *mut u8 = std::ptr::null_mut();
        check(unsafe { nce_stream_create(&mut p) })?;
        Ok(Self { ptr: p })
    }
    pub fn raw(&self) -> *mut u8 {
        self.ptr
    }
    pub fn sync(&self) -> Result<(), EngineError> {
        check(unsafe { nce_stream_sync(self.ptr) })
    }
    pub fn wait_event(&self, ev: &HipEvent) -> Result<(), EngineError> {
        check(unsafe { nce_stream_wait_event(self.ptr, ev.ptr.as_ptr()) })
    }
}

pub struct HipEvent {
    ptr: NonNull<u8>,
}
unsafe impl Send for HipEvent {}
unsafe impl Sync for HipEvent {}

impl HipEvent {
    pub fn new() -> Result<Self, EngineError> {
        let mut p: *mut u8 = std::ptr::null_mut();
        check(unsafe { nce_event_create(&mut p) })?;
        let ptr = NonNull::new(p).ok_or_else(|| EngineError::Hip {
            code: -1,
            message: "hipEventCreateWithFlags returned null".into(),
        })?;
        Ok(Self { ptr })
    }
    pub fn record(&self, stream: &HipStream) -> Result<(), EngineError> {
        check(unsafe { nce_event_record(self.ptr.as_ptr(), stream.ptr) })
    }
}

impl Drop for HipEvent {
    fn drop(&mut self) {
        unsafe {
            let _ = nce_event_destroy(self.ptr.as_ptr());
        }
    }
}

impl Drop for HipStream {
    fn drop(&mut self) {
        unsafe {
            let _ = nce_stream_destroy(self.ptr);
        }
    }
}

// Capture width is thread-local on the HIP side. Always restore decode mode.
pub(crate) struct ChunkCapture(std::marker::PhantomData<*mut ()>);
impl ChunkCapture {
    pub(crate) fn begin() -> Self {
        unsafe {
            nce_capture_width(32);
        }
        Self(std::marker::PhantomData)
    }
}
impl Drop for ChunkCapture {
    fn drop(&mut self) {
        unsafe {
            nce_capture_width(1);
        }
    }
}

pub struct MappedMailbox {
    rows: usize,
    host: NonNull<EngineMailbox>,
    dev: *mut u8,
}
unsafe impl Send for MappedMailbox {}
unsafe impl Sync for MappedMailbox {}

impl MappedMailbox {
    pub fn alloc() -> Result<Self, EngineError> {
        Self::many(1)
    }
    pub(crate) fn row(&self, i: usize) -> &mut EngineMailbox {
        assert!(i < self.rows);
        unsafe { &mut *self.host.as_ptr().add(i) }
    }
    pub(crate) fn many(rows: usize) -> Result<Self, EngineError> {
        let mut h: *mut u8 = std::ptr::null_mut();
        let mut d: *mut u8 = std::ptr::null_mut();
        check(unsafe {
            nce_alloc_mapped_buf(
                std::mem::size_of::<EngineMailbox>() as u64 * rows as u64,
                &mut h,
                &mut d,
            )
        })?;
        let host = NonNull::new(h as *mut EngineMailbox).ok_or_else(|| EngineError::Hip {
            code: -1,
            message: "mapped mailbox null".into(),
        })?;
        Ok(Self { host, dev: d, rows })
    }
    pub fn host_ref(&self) -> &EngineMailbox {
        unsafe { self.host.as_ref() }
    }
    pub fn host_mut(&self) -> &mut EngineMailbox {
        unsafe { &mut *self.host.as_ptr() }
    }
    pub fn dev_ptr(&self) -> *mut u8 {
        self.dev
    }
    pub fn reset(&self) {
        unsafe {
            std::ptr::write_bytes(self.host.as_ptr(), 0, self.rows);
        }
    }
}

impl Drop for MappedMailbox {
    fn drop(&mut self) {
        unsafe {
            let _ = nce_free_mapped_buf(self.host.as_ptr() as *mut u8);
        }
    }
}

pub fn embed_lookup_mxfp4(
    wp: *const u8,
    ws: *const u8,
    tok: u32,
    dim: i32,
    r0: *mut f32,
    r1: *mut f32,
    r2: *mut f32,
    s: &HipStream,
) -> Result<(), EngineError> {
    check(unsafe { nce_embed_lookup_mxfp4(wp, ws, tok, dim, r0, r1, r2, s.raw()) })
}
pub fn wide_read_only(
    r0: *const f32,
    r1: *const f32,
    r2: *const f32,
    rl: *const f32,
    dim: i32,
    out: *mut f32,
    s: &HipStream,
) -> Result<(), EngineError> {
    check(unsafe { nce_wide_read_only(r0, r1, r2, rl, dim, out, s.raw()) })
}
pub fn wide_read_rmsnorm(
    r0: *const f32,
    r1: *const f32,
    r2: *const f32,
    rl: *const f32,
    nw: *const f32,
    eps: f32,
    dim: i32,
    out: *mut f32,
    s: &HipStream,
) -> Result<(), EngineError> {
    check(unsafe { nce_wide_read_rmsnorm(r0, r1, r2, rl, nw, eps, dim, out, s.raw()) })
}
pub fn layernorm(
    x: *const f32,
    w: *const f32,
    b: *const f32,
    eps: f32,
    dim: i32,
    out: *mut f32,
    s: &HipStream,
) -> Result<(), EngineError> {
    check(unsafe { nce_wide_read_layernorm(x, w, b, eps, dim, out, s.raw()) })
}
pub fn rmsnorm_inplace(
    x: *mut f32,
    nw: *const f32,
    eps: f32,
    dim: i32,
    s: &HipStream,
) -> Result<(), EngineError> {
    check(unsafe { nce_rmsnorm_inplace(x, nw, eps, dim, s.raw()) })
}
pub fn wide_write(
    r0: *mut f32,
    r1: *mut f32,
    r2: *mut f32,
    u: *const f32,
    wl: *const f32,
    ret: *const f32,
    mf: f32,
    dim: i32,
    s: &HipStream,
) -> Result<(), EngineError> {
    check(unsafe { nce_wide_write(r0, r1, r2, u, wl, ret, mf, dim, s.raw()) })
}
pub fn add_inplace(
    dst: *mut f32,
    src: *const f32,
    n: i32,
    s: &HipStream,
) -> Result<(), EngineError> {
    check(unsafe { nce_add_inplace(dst, src, n, s.raw()) })
}
pub fn scale_inplace(dst: *mut f32, scale: f32, n: i32, s: &HipStream) -> Result<(), EngineError> {
    check(unsafe { nce_scale_inplace(dst, scale, n, s.raw()) })
}
#[allow(clippy::too_many_arguments)]
pub fn mxfp4_gemv_indexed(
    wp: *const u8,
    ws: *const u8,
    x: *const f32,
    vocab_idx: *const i32,
    y_short: *mut f32,
    n_idx: i32,
    cols: i32,
    s: &HipStream,
) -> Result<(), EngineError> {
    check(unsafe { nce_mxfp4_gemv_indexed(wp, ws, x, vocab_idx, y_short, n_idx, cols, s.raw()) })
}
pub fn mxfp4_gemv(
    wp: *const u8,
    ws: *const u8,
    x: *const f32,
    y: *mut f32,
    rows: i32,
    cols: i32,
    sqrelu: bool,
    accum: bool,
    s: &HipStream,
) -> Result<(), EngineError> {
    check(unsafe {
        nce_mxfp4_gemv(
            wp,
            ws,
            x,
            y,
            rows,
            cols,
            sqrelu as i32,
            accum as i32,
            s.raw(),
        )
    })
}
pub fn q8_0_gemv(
    w: *const u8,
    x: *const f32,
    y: *mut f32,
    rows: i32,
    cols: i32,
    accum: bool,
    s: &HipStream,
) -> Result<(), EngineError> {
    check(unsafe { nce_q8_0_gemv(w, x, y, rows, cols, accum as i32, s.raw()) })
}
#[allow(clippy::too_many_arguments)]
pub fn gdp_decode_step_fp32(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    cqs: *mut f32,
    cks: *mut f32,
    cvs: *mut f32,
    cqw: *const f32,
    ckw: *const f32,
    cvw: *const f32,
    beta: *const f32,
    dec: *const f32,
    alog: *const f32,
    dt: *const f32,
    og: *const f32,
    on: *const f32,
    state: *mut f32,
    y: *mut f32,
    hot: Option<[*const u8; 7]>,
    s: &HipStream,
) -> Result<(), EngineError> {
    check(unsafe {
        nce_gdp_decode_step_fp32(
            q,
            k,
            v,
            cqs,
            cks,
            cvs,
            cqw,
            ckw,
            cvw,
            beta,
            dec,
            alog,
            dt,
            og,
            on,
            state,
            y,
            hot.as_ref().map_or(std::ptr::null(), |a| a.as_ptr()),
            s.raw(),
        )
    })
}
pub fn kv_append_fp8(
    src: *const f32,
    cache: *mut u8,
    sc: *mut f32,
    pos: i32,
    dim: i32,
    s: &HipStream,
) -> Result<(), EngineError> {
    check(unsafe { nce_kv_append_fp8(src, cache, sc, pos, dim, s.raw()) })
}
pub fn write_seq_indices(idx: *mut i32, n: i32, s: &HipStream) -> Result<(), EngineError> {
    check(unsafe { nce_write_seq_indices(idx, n, s.raw()) })
}
pub fn dsa_indexer_score_fp8(
    qi: *const f32,
    wi: *const f32,
    ki: *const u8,
    ks: *const f32,
    out: *mut f32,
    scratch: *mut u32,
    seq_len: i32,
    s: &HipStream,
) -> Result<(), EngineError> {
    check(unsafe { nce_dsa_indexer_score_fp8(qi, wi, ki, ks, out, scratch, seq_len, s.raw()) })
}
pub fn dsa_topk_2048_multiblock(
    sc: *const f32,
    out: *mut i32,
    scratch: *mut u32,
    seq_len: i32,
    topk: i32,
    s: &HipStream,
) -> Result<(), EngineError> {
    check(unsafe { nce_dsa_topk_2048_multiblock(sc, out, scratch, seq_len, topk, s.raw()) })
}
#[allow(clippy::too_many_arguments)]
pub fn sparse_mqa_fused16_fp8(
    q: *const f32,
    k: *const u8,
    ks: *const f32,
    v: *const u8,
    vs: *const f32,
    topk: *const i32,
    partials: *mut f32,
    out: *mut f32,
    n_sel: i32,
    s: &HipStream,
) -> Result<(), EngineError> {
    check(unsafe {
        nce_sparse_mqa_fused16_fp8(q, k, ks, v, vs, topk, partials, out, n_sel, s.raw())
    })
}
#[allow(clippy::too_many_arguments)]
pub fn router_topk10_cpu_dispatch(
    logits: *const f32,
    biases: *const f32,
    e2s: *const i16,
    z: *const f32,
    mb: &MappedMailbox,
    layer_id: u32,
    seq: u32,
    h_slots: *mut i32,
    h_weights: *mut f32,
    h_count: *mut u32,
    s: &HipStream,
) -> Result<(), EngineError> {
    check(unsafe {
        nce_router_topk10_cpu_dispatch(
            logits,
            biases,
            e2s,
            z,
            mb.dev_ptr(),
            layer_id,
            seq,
            h_slots,
            h_weights,
            h_count,
            s.raw(),
        )
    })
}
#[allow(clippy::too_many_arguments)]
pub fn gdp_inputs(
    weights: [crate::loader::GpuTensor; 6],
    x: *const f32,
    out: [*mut f32; 6],
    solo: bool,
    s: &HipStream,
) -> Result<(), EngineError> {
    for (w, r) in weights.iter().zip([3072, 9216, 4608, 72, 24, 1536]) {
        if w.rows != r || w.cols != 3072 || w.dtype != crate::loader::NchonkDtype::Mxfp4 {
            return Err(EngineError::Invalid("unexpected GDP projection".into()));
        }
    }
    let p = weights.map(|w| w.ptr);
    let sc = weights.map(|w| w.scale_ptr());
    check(unsafe {
        nce_gdp_inputs(
            p.as_ptr(),
            sc.as_ptr(),
            out.as_ptr(),
            x,
            solo as i32,
            s.raw(),
        )
    })
}
pub fn transpose_w2(
    p: &mut DeviceBuf,
    sc: &mut DeviceBuf,
    to: &mut DeviceBuf,
    ts: &mut DeviceBuf,
    inverse: bool,
    s: &HipStream,
) -> Result<(), EngineError> {
    assert_eq!(p.len, sc.len * 16);
    assert_eq!(sc.len % 98304, 0);
    assert_eq!(to.len, ts.len * 16);
    assert!(ts.len >= 98304);
    check(unsafe {
        nce_layout_inplace(
            p.as_mut_ptr(),
            sc.as_mut_ptr(),
            to.as_mut_ptr(),
            ts.as_mut_ptr(),
            (sc.len / 98304) as i32,
            (ts.len / 98304) as i32,
            inverse as i32,
            s.raw(),
        )
    })
}
pub fn restore_routed_w2(
    p: &DeviceBuf,
    sc: &DeviceBuf,
    to: &mut DeviceBuf,
    ts: &mut DeviceBuf,
    slots: &[i32],
    s: &HipStream,
) -> Result<(), EngineError> {
    assert_eq!(p.len, sc.len * 16);
    assert_eq!(to.len, ts.len * 16);
    assert!(ts.len >= slots.len() * 98304);
    for (i, &slot) in slots.iter().enumerate() {
        if slot < 0 || slot as usize >= sc.len / 98304 {
            return Err(EngineError::Invalid("invalid routed w2 slot".into()));
        }
        unsafe {
            check(nce_layout(
                p.as_ptr().add(slot as usize * 1572864),
                sc.as_ptr().add(slot as usize * 98304),
                to.as_mut_ptr().add(i * 1572864),
                ts.as_mut_ptr().add(i * 98304),
                1,
                1,
                s.raw(),
            ))?;
        }
    }
    Ok(())
}
pub fn hot_experts_mxfp4_run(
    w1p: *const u8,
    w1s: *const u8,
    w2p: *const u8,
    w2s: *const u8,
    hs: *const i32,
    hw: *const f32,
    hc: *const u32,
    z: *const f32,
    h_batch: *mut f32,
    y_accum: *mut f32,
    workspace: *mut u8,
    mailbox: *mut u8,
    seq: u32,
    phase: i32,
    s: &HipStream,
) -> Result<(), EngineError> {
    check(unsafe {
        nce_hot_experts_mxfp4_run(
            w1p,
            w1s,
            w2p,
            w2s,
            hs,
            hw,
            hc,
            z,
            h_batch,
            y_accum,
            workspace,
            mailbox,
            seq,
            phase,
            s.raw(),
        )
    })
}
pub fn argmax_f32(
    logits: *const f32,
    n: i32,
    idx: *mut i32,
    val: *mut f32,
    s: &HipStream,
) -> Result<(), EngineError> {
    check(unsafe { nce_argmax_f32(logits, n, idx, val, s.raw()) })
}

#[repr(C, align(64))]
pub struct StepParams {
    pub token_id: u32,
    pub pos: i32,
    pub argmax_idx: i32,
    pub argmax_val: f32,
    pub context: [u8; 136],
}

pub struct MappedStepParams {
    host: NonNull<StepParams>,
    dev: *mut u8,
}
unsafe impl Send for MappedStepParams {}
unsafe impl Sync for MappedStepParams {}

impl MappedStepParams {
    pub fn alloc() -> Result<Self, EngineError> {
        let mut h: *mut u8 = std::ptr::null_mut();
        let mut d: *mut u8 = std::ptr::null_mut();
        check(unsafe {
            nce_alloc_mapped_buf(std::mem::size_of::<StepParams>() as u64, &mut h, &mut d)
        })?;
        let host = NonNull::new(h as *mut StepParams).ok_or_else(|| EngineError::Hip {
            code: -1,
            message: "mapped step params null".into(),
        })?;
        Ok(Self { host, dev: d })
    }
    pub fn host_ref(&self) -> &StepParams {
        unsafe { self.host.as_ref() }
    }
    pub fn host_mut(&mut self) -> &mut StepParams {
        unsafe { &mut *self.host.as_ptr() }
    }
    pub fn dev_tok_ptr(&self) -> *const u32 {
        self.dev as *const u32
    }
    pub fn dev_pos_ptr(&self) -> *const i32 {
        unsafe { self.dev.add(4) as *const i32 }
    }
    pub fn dev_argmax_idx_ptr(&self) -> *mut i32 {
        unsafe { self.dev.add(8) as *mut i32 }
    }
    pub fn dev_argmax_val_ptr(&self) -> *mut f32 {
        unsafe { self.dev.add(12) as *mut f32 }
    }
}

impl Drop for MappedStepParams {
    fn drop(&mut self) {
        unsafe {
            let _ = nce_free_mapped_buf(self.host.as_ptr() as *mut u8);
        }
    }
}

pub struct HipGraph {
    graph: *mut u8,
    exec: *mut u8,
}
unsafe impl Send for HipGraph {}
unsafe impl Sync for HipGraph {}

impl HipGraph {
    pub fn begin_capture(s: &HipStream) -> Result<(), EngineError> {
        check(unsafe { nce_stream_begin_capture(s.raw()) })
    }
    pub fn end_and_instantiate(s: &HipStream) -> Result<Self, EngineError> {
        let mut g: *mut u8 = std::ptr::null_mut();
        check(unsafe { nce_stream_end_capture(s.raw(), &mut g) })?;
        let mut e: *mut u8 = std::ptr::null_mut();
        let rc = unsafe { nce_graph_instantiate(g, &mut e) };
        if rc != 0 {
            unsafe {
                let _ = nce_graph_destroy(g, std::ptr::null_mut());
            }
            return check(rc).map(|_| unreachable!());
        }
        Ok(Self { graph: g, exec: e })
    }
    pub fn launch(&self, s: &HipStream) -> Result<(), EngineError> {
        check(unsafe { nce_graph_launch(self.exec, s.raw()) })
    }
}

impl Drop for HipGraph {
    fn drop(&mut self) {
        unsafe {
            let _ = nce_graph_destroy(self.graph, self.exec);
        }
    }
}

pub fn stream_query(s: &HipStream) -> i32 {
    unsafe { nce_stream_query(s.raw()) }
}
pub fn wait_mailbox_and_add_cold(
    mb: &MappedMailbox,
    expected_seq: u32,
    y_hot: *mut f32,
    s: &HipStream,
) -> Result<(), EngineError> {
    check(unsafe { nce_wait_mailbox_and_add_cold(mb.dev_ptr(), expected_seq, y_hot, s.raw()) })
}
pub fn embed_lookup_mxfp4_dev(
    wp: *const u8,
    ws: *const u8,
    d_tok: *const u32,
    dim: i32,
    r0: *mut f32,
    r1: *mut f32,
    r2: *mut f32,
    s: &HipStream,
) -> Result<(), EngineError> {
    check(unsafe { nce_embed_lookup_mxfp4_dev(wp, ws, d_tok, dim, r0, r1, r2, s.raw()) })
}
pub fn kv_append_fp8_dev(
    src: *const f32,
    cache: *mut u8,
    sc: *mut f32,
    d_pos: *const i32,
    dim: i32,
    s: &HipStream,
) -> Result<(), EngineError> {
    check(unsafe { nce_kv_append_fp8_dev(src, cache, sc, d_pos, dim, s.raw()) })
}
pub(crate) fn dsa_dynamic(
    q: *const f32,
    w: *const f32,
    k: *const u8,
    scales: *const f32,
    scores: *mut f32,
    scratch: *mut u32,
    out: *mut i32,
    length: *const i32,
    capacity: i32,
    s: &HipStream,
) -> Result<(), EngineError> {
    check(unsafe {
        nce_dsa_dynamic(
            q,
            w,
            k,
            scales,
            scores,
            scratch,
            out,
            length,
            capacity,
            s.raw(),
        )
    })
}

pub fn write_seq_indices_dev(
    idx: *mut i32,
    d_pos: *const i32,
    s: &HipStream,
) -> Result<(), EngineError> {
    check(unsafe { nce_write_seq_indices_dev(idx, d_pos, s.raw()) })
}
#[allow(clippy::too_many_arguments)]
pub fn sparse_mqa_fused16_fp8_dev(
    q: *const f32,
    k: *const u8,
    ks: *const f32,
    v: *const u8,
    vs: *const f32,
    topk: *const i32,
    partials: *mut f32,
    out: *mut f32,
    d_pos: *const i32,
    s: &HipStream,
) -> Result<(), EngineError> {
    check(unsafe {
        nce_sparse_mqa_fused16_fp8_dev(q, k, ks, v, vs, topk, partials, out, d_pos, s.raw())
    })
}
