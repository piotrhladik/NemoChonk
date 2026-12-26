use crate::error::HarnessError;
use std::ffi::CStr;
use std::ptr::NonNull;
use std::sync::atomic::AtomicU32;

pub const MAX_LAYERS: usize = 28;
pub const MAX_EXPERTS: usize = 512;
pub const TOPK_EXPERTS: usize = 10;
pub const LATENT_DIM: usize = 768;

pub const GDP_HEADS: usize = 24;
pub const GDP_DK: usize = 128;
pub const GDP_DV: usize = 64;
pub const GDP_NH: usize = 3;
pub const GDP_CONV_K: usize = 4;

pub const MQA_Q_HEADS: usize = 16;
pub const MQA_HEAD_DIM: usize = 256;
pub const DSA_IDX_HEADS: usize = 4;
pub const DSA_IDX_DIM: usize = 128;
pub const DSA_TOPK: usize = 2048;
pub const MQA_SPLIT_K: usize = 32;

#[repr(C, align(64))]
pub struct RoutingTable {
    pub expert_to_vram_slot: [[i16; MAX_EXPERTS]; MAX_LAYERS],
    pub hot_slots: [[i32; TOPK_EXPERTS]; MAX_LAYERS],
    pub hot_weights: [[f32; TOPK_EXPERTS]; MAX_LAYERS],
    pub hot_count: [u32; MAX_LAYERS],
    pub cold_ids: [[u32; TOPK_EXPERTS]; MAX_LAYERS],
    pub cold_weights: [[f32; TOPK_EXPERTS]; MAX_LAYERS],
    pub cold_count: [u32; MAX_LAYERS],
}

#[repr(C, align(64))]
pub struct Mailbox {
    pub req_seq: AtomicU32,
    pub req_pad: [u32; 15],

    pub ack_seq: AtomicU32,
    pub ack_pad: [u32; 15],

    pub layer_id: u32,
    pub cold_count: u32,
    pub cold_ids: [u32; TOPK_EXPERTS],
    pub cold_weights: [f32; TOPK_EXPERTS],

    pub x_latent: [u16; LATENT_DIM],
    pub y_cold: [u16; LATENT_DIM],

    pub gpu_stall_cycles: [u64; MAX_LAYERS],
    pub gpu_signal_ts: [u64; MAX_LAYERS],
    pub gpu_done_ts: [u64; MAX_LAYERS],
}

#[repr(C)]
pub struct RawDeviceInfo {
    pub name: [u8; 256],
    pub total_global_mem: u64,
    pub multi_processor_count: i32,
    pub warp_size: i32,
    pub l2_cache_size: i32,
    pub can_map_host_memory: i32,
    pub host_native_atomic_supported: i32,
    pub clock_rate_khz: i32,
    pub mem_clock_rate_khz: i32,
    pub mem_bus_width: i32,
    pub wall_clock_rate_khz: i32,
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub name: String,
    pub total_global_mem: u64,
    pub multi_processor_count: i32,
    pub warp_size: i32,
    pub l2_cache_size: i32,
    pub can_map_host_memory: bool,
    pub host_native_atomic_supported: bool,
    pub mem_bus_width: i32,
    pub wall_clock_rate_khz: i32,
}

extern "C" {
    fn nc_init_device(info: *mut RawDeviceInfo) -> i32;
    fn nc_alloc_device(bytes: u64, out_ptr: *mut *mut u8) -> i32;
    fn nc_free_device(ptr: *mut u8) -> i32;
    fn nc_alloc_pinned(bytes: u64, out_ptr: *mut *mut u8) -> i32;
    fn nc_free_pinned(ptr: *mut u8) -> i32;
    fn nc_alloc_mapped_mailbox(out_host: *mut *mut Mailbox, out_dev: *mut *mut Mailbox) -> i32;
    fn nc_free_mapped_mailbox(host_ptr: *mut Mailbox) -> i32;
    fn nc_memcpy_h2d(dst: *mut u8, src: *const u8, bytes: u64) -> i32;
    fn nc_memcpy_d2h(dst: *mut u8, src: *const u8, bytes: u64) -> i32;
    fn nc_memcpy_h2d_async(dst: *mut u8, src: *const u8, bytes: u64, stream: *mut u8) -> i32;
    fn nc_stream_create(out_stream: *mut *mut u8) -> i32;
    fn nc_stream_destroy(stream: *mut u8) -> i32;
    fn nc_stream_sync(stream: *mut u8) -> i32;
    fn nc_device_sync() -> i32;
    fn nc_launch_dram_bw_probe(
        buf: *const u8,
        out: *mut f32,
        bytes: u64,
        stream: *mut u8,
    ) -> i32;
    fn nc_launch_mxfp4_gemv_roofline(
        w_packed: *const u8,
        w_scale: *const u8,
        x: *const f32,
        y: *mut f32,
        rows: i32,
        cols: i32,
        stream: *mut u8,
    ) -> i32;
    fn nc_launch_expert_w1_sqrelu(
        w1_packed: *const u8,
        w1_scale: *const u8,
        x: *const f32,
        h: *mut f32,
        inter_dim: i32,
        latent_dim: i32,
        stream: *mut u8,
    ) -> i32;
    fn nc_launch_expert_w2_accum(
        w2_packed: *const u8,
        w2_scale: *const u8,
        h: *const f32,
        y_accum: *mut f32,
        route_weight: f32,
        latent_dim: i32,
        inter_dim: i32,
        zero_first: i32,
        stream: *mut u8,
    ) -> i32;
    fn nc_launch_hot_experts_batched(
        w1_packed_base: *const u8,
        w1_scale_base: *const u8,
        w2_packed_base: *const u8,
        w2_scale_base: *const u8,
        x: *const f32,
        h_scratch_batch: *mut f32,
        y_accum: *mut f32,
        route_weight: f32,
        n_hot: i32,
        inter_dim: i32,
        latent_dim: i32,
        stream: *mut u8,
    ) -> i32;
    fn nc_launch_mailbox_signal(
        dev_mb: *mut Mailbox,
        x_latent: *const f32,
        seq: u32,
        layer_id: u32,
        cold_id0: u32,
        cold_id1: u32,
        stream: *mut u8,
    ) -> i32;
    fn nc_launch_mailbox_wait_add(
        dev_mb: *mut Mailbox,
        y_accum: *mut f32,
        seq: u32,
        layer_id: u32,
        stream: *mut u8,
    ) -> i32;
    fn nc_launch_gdp_decode_step_fp32(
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
        stream: *mut u8,
    ) -> i32;
    fn nc_launch_gdp_decode_step_fp16(
        q_in: *const f32,
        k_in: *const f32,
        v_in: *const f32,
        conv_q_state: *mut u16,
        conv_k_state: *mut u16,
        conv_v_state: *mut u16,
        conv_q_w: *const f32,
        conv_k_w: *const f32,
        conv_v_w: *const f32,
        beta_raw: *const f32,
        decay_raw: *const f32,
        a_log: *const f32,
        dt_bias: *const f32,
        o_gate_raw: *const f32,
        o_norm_w: *const f32,
        state: *mut u16,
        y_out: *mut f32,
        stream: *mut u8,
    ) -> i32;
    fn nc_quantize_kv_to_fp8(
        src: *const f32,
        dst_fp8: *mut u8,
        dst_scales: *mut f32,
        n_tokens: i32,
        dim: i32,
        stream: *mut u8,
    ) -> i32;
    fn nc_launch_dsa_indexer_score_fp8(
        q_idx: *const f32,
        w_idx: *const f32,
        k_idx_fp8: *const u8,
        k_idx_scales: *const f32,
        out_scores: *mut f32,
        seq_len: i32,
        stream: *mut u8,
    ) -> i32;
    fn nc_launch_dsa_topk_2048(
        scores: *const f32,
        out_indices: *mut i32,
        seq_len: i32,
        topk: i32,
        stream: *mut u8,
    ) -> i32;
    fn nc_launch_dsa_topk_2048_multiblock(
        scores: *const f32,
        out_indices: *mut i32,
        scratch: *mut u32,
        seq_len: i32,
        topk: i32,
        stream: *mut u8,
    ) -> i32;
    fn nc_stream_query(stream: *mut u8) -> i32;
    fn nc_launch_sparse_mqa_attn_fp8(
        q_attn: *const f32,
        k_cache_fp8: *const u8,
        k_scales: *const f32,
        v_cache_fp8: *const u8,
        v_scales: *const f32,
        topk_indices: *const i32,
        out: *mut f32,
        n_selected: i32,
        stream: *mut u8,
    ) -> i32;
    fn nc_launch_sparse_mqa_attn_fp32_ref(
        q_attn: *const f32,
        k_cache: *const f32,
        v_cache: *const f32,
        topk_indices: *const i32,
        out: *mut f32,
        n_selected: i32,
        stream: *mut u8,
    ) -> i32;
    fn nc_launch_shortcut_route_and_dispatch(
        rt: *mut RoutingTable,
        dev_mb: *mut Mailbox,
        router_scores: *const f32,
        router_sigmoid: *const f32,
        x_latent: *const f32,
        seq: u32,
        layer_id: u32,
        stream: *mut u8,
    ) -> i32;
    fn nc_launch_indirected_hot_experts(
        rt: *const RoutingTable,
        layer_id: u32,
        w1_packed_base: *const u8,
        w1_scale_base: *const u8,
        w2_packed_base: *const u8,
        w2_scale_base: *const u8,
        x: *const f32,
        h_scratch_batch: *mut f32,
        y_accum: *mut f32,
        inter_dim: i32,
        latent_dim: i32,
        stream: *mut u8,
    ) -> i32;
    fn nc_launch_sparse_mqa_fused16_fp8(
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
    fn nc_launch_dsa_score_and_topk_fused(
        q_idx: *const f32,
        w_idx: *const f32,
        k_idx_fp8: *const u8,
        k_idx_scales: *const f32,
        scores: *mut f32,
        scratch: *mut u32,
        out_indices: *mut i32,
        seq_len: i32,
        topk: i32,
        stream: *mut u8,
    ) -> i32;
    fn nc_launch_indirected_hot_w1_only(
        rt: *const RoutingTable,
        layer_id: u32,
        w1_packed_base: *const u8,
        w1_scale_base: *const u8,
        x: *const f32,
        h_scratch_batch: *mut f32,
        inter_dim: i32,
        latent_dim: i32,
        stream: *mut u8,
    ) -> i32;
    fn nc_launch_indirected_hot_w2_wait_add(
        rt: *const RoutingTable,
        dev_mb: *mut Mailbox,
        seq: u32,
        layer_id: u32,
        w2_packed_base: *const u8,
        w2_scale_base: *const u8,
        h_scratch_batch: *const f32,
        y_accum: *mut f32,
        inter_dim: i32,
        latent_dim: i32,
        stream: *mut u8,
    ) -> i32;
    fn nc_launch_dense_gdp_fused(
        dense_p: *const u8,
        dense_s: *const u8,
        x_dense: *const f32,
        y_dense: *mut f32,
        dense_rows: i32,
        dense_cols: i32,
        q_in: *const f32,
        k_in: *const f32,
        v_in: *const f32,
        conv_q_state: *mut u16,
        conv_k_state: *mut u16,
        conv_v_state: *mut u16,
        conv_q_w: *const f32,
        conv_k_w: *const f32,
        conv_v_w: *const f32,
        beta_raw: *const f32,
        decay_raw: *const f32,
        a_log: *const f32,
        dt_bias: *const f32,
        o_gate_raw: *const f32,
        o_norm_w: *const f32,
        gdp_state: *mut u16,
        gdp_y: *mut f32,
        stream: *mut u8,
    ) -> i32;
    fn nc_launch_gdp_only_12_super(
        dense_p_base: *const u8,
        dense_s_base: *const u8,
        x_dense: *const f32,
        y_dense: *mut f32,
        rows_per_layer: i32,
        dense_cols: i32,
        q_in: *const f32,
        k_in: *const f32,
        v_in: *const f32,
        conv_q_all: *mut u16,
        conv_k_all: *mut u16,
        conv_v_all: *mut u16,
        conv_q_w: *const f32,
        conv_k_w: *const f32,
        conv_v_w: *const f32,
        beta_raw: *const f32,
        decay_raw: *const f32,
        a_log: *const f32,
        dt_bias: *const f32,
        o_gate_raw: *const f32,
        o_norm_w: *const f32,
        gdp_state_all: *mut u16,
        gdp_y: *mut f32,
        n_layers: i32,
        barrier_ctr: *mut u32,
        stream: *mut u8,
    ) -> i32;
    fn nc_stream_begin_capture(stream: *mut u8) -> i32;
    fn nc_stream_end_capture(stream: *mut u8, out_graph: *mut *mut u8) -> i32;
    fn nc_graph_instantiate(graph: *mut u8, out_exec: *mut *mut u8) -> i32;
    fn nc_graph_launch(exec: *mut u8, stream: *mut u8) -> i32;
    fn nc_graph_exec_destroy(exec: *mut u8) -> i32;
    fn nc_graph_destroy(graph: *mut u8) -> i32;
    fn nc_last_error_str(buf: *mut u8, buf_len: i32) -> i32;
}

fn check(rc: i32) -> Result<(), HarnessError> {
    if rc == 0 {
        return Ok(());
    }
    let mut buf = [0u8; 512];
    unsafe {
        nc_last_error_str(buf.as_mut_ptr(), buf.len() as i32);
    }
    let msg = CStr::from_bytes_until_nul(&buf)
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|_| "unknown HIP error".to_string());
    Err(HarnessError::Hip { code: rc, message: msg })
}

pub fn init_device() -> Result<DeviceInfo, HarnessError> {
    let mut raw = RawDeviceInfo {
        name: [0; 256],
        total_global_mem: 0,
        multi_processor_count: 0,
        warp_size: 0,
        l2_cache_size: 0,
        can_map_host_memory: 0,
        host_native_atomic_supported: 0,
        clock_rate_khz: 0,
        mem_clock_rate_khz: 0,
        mem_bus_width: 0,
        wall_clock_rate_khz: 0,
    };
    check(unsafe { nc_init_device(&mut raw) })?;
    let name = CStr::from_bytes_until_nul(&raw.name)
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|_| String::from_utf8_lossy(&raw.name).trim_end_matches('\0').to_string());
    Ok(DeviceInfo {
        name,
        total_global_mem: raw.total_global_mem,
        multi_processor_count: raw.multi_processor_count,
        warp_size: raw.warp_size,
        l2_cache_size: raw.l2_cache_size,
        can_map_host_memory: raw.can_map_host_memory != 0,
        host_native_atomic_supported: raw.host_native_atomic_supported != 0,
        mem_bus_width: raw.mem_bus_width,
        wall_clock_rate_khz: raw.wall_clock_rate_khz,
    })
}

pub struct DeviceBuf {
    ptr: NonNull<u8>,
    len: usize,
}

unsafe impl Send for DeviceBuf {}
unsafe impl Sync for DeviceBuf {}

impl DeviceBuf {
    pub fn alloc(bytes: usize) -> Result<Self, HarnessError> {
        let mut p: *mut u8 = std::ptr::null_mut();
        check(unsafe { nc_alloc_device(bytes as u64, &mut p) })?;
        let ptr = NonNull::new(p).ok_or_else(|| HarnessError::Hip {
            code: -1,
            message: "hipMalloc returned null".to_string(),
        })?;
        Ok(Self { ptr, len: bytes })
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    pub fn copy_from_host(&mut self, src: &[u8]) -> Result<(), HarnessError> {
        if src.len() > self.len {
            return Err(HarnessError::InvalidInput(format!(
                "h2d copy overflow: {} > {}",
                src.len(),
                self.len
            )));
        }
        check(unsafe { nc_memcpy_h2d(self.ptr.as_ptr(), src.as_ptr(), src.len() as u64) })
    }

    pub fn copy_to_host(&self, dst: &mut [u8]) -> Result<(), HarnessError> {
        if dst.len() > self.len {
            return Err(HarnessError::InvalidInput(format!(
                "d2h copy overflow: {} > {}",
                dst.len(),
                self.len
            )));
        }
        check(unsafe { nc_memcpy_d2h(dst.as_mut_ptr(), self.ptr.as_ptr(), dst.len() as u64) })
    }

    pub fn copy_from_pinned_async(
        &mut self,
        dst_offset: usize,
        src: *const u8,
        bytes: usize,
        stream: &HipStream,
    ) -> Result<(), HarnessError> {
        if dst_offset + bytes > self.len {
            return Err(HarnessError::InvalidInput("async h2d overflow".to_string()));
        }
        check(unsafe {
            nc_memcpy_h2d_async(
                self.ptr.as_ptr().add(dst_offset),
                src,
                bytes as u64,
                stream.raw(),
            )
        })
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        unsafe {
            let _ = nc_free_device(self.ptr.as_ptr());
        }
    }
}

pub struct PinnedBuf {
    ptr: NonNull<u8>,
    len: usize,
}

unsafe impl Send for PinnedBuf {}
unsafe impl Sync for PinnedBuf {}

impl PinnedBuf {
    pub fn alloc(bytes: usize) -> Result<Self, HarnessError> {
        let mut p: *mut u8 = std::ptr::null_mut();
        check(unsafe { nc_alloc_pinned(bytes as u64, &mut p) })?;
        let ptr = NonNull::new(p).ok_or_else(|| HarnessError::Hip {
            code: -1,
            message: "hipHostMalloc returned null".to_string(),
        })?;
        Ok(Self { ptr, len: bytes })
    }

    pub fn as_slice_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }
}

impl Drop for PinnedBuf {
    fn drop(&mut self) {
        unsafe {
            let _ = nc_free_pinned(self.ptr.as_ptr());
        }
    }
}

pub struct MappedMailbox {
    host: NonNull<Mailbox>,
    dev: *mut Mailbox,
}

unsafe impl Send for MappedMailbox {}
unsafe impl Sync for MappedMailbox {}

impl MappedMailbox {
    pub fn alloc() -> Result<Self, HarnessError> {
        let mut host: *mut Mailbox = std::ptr::null_mut();
        let mut dev: *mut Mailbox = std::ptr::null_mut();
        check(unsafe { nc_alloc_mapped_mailbox(&mut host, &mut dev) })?;
        let host = NonNull::new(host).ok_or_else(|| HarnessError::Hip {
            code: -1,
            message: "mapped mailbox host ptr null".to_string(),
        })?;
        Ok(Self { host, dev })
    }

    pub fn host_ptr(&self) -> *const Mailbox {
        self.host.as_ptr()
    }

    pub fn host_ref(&self) -> &Mailbox {
        unsafe { self.host.as_ref() }
    }

    pub fn dev_ptr(&self) -> *mut Mailbox {
        self.dev
    }

    pub fn reset(&self) {
        unsafe {
            std::ptr::write_bytes(self.host.as_ptr(), 0, 1);
        }
    }
}

impl Drop for MappedMailbox {
    fn drop(&mut self) {
        unsafe {
            let _ = nc_free_mapped_mailbox(self.host.as_ptr());
        }
    }
}

pub struct HipStream {
    ptr: *mut u8,
}

unsafe impl Send for HipStream {}
unsafe impl Sync for HipStream {}

impl HipStream {
    pub fn new() -> Result<Self, HarnessError> {
        let mut p: *mut u8 = std::ptr::null_mut();
        check(unsafe { nc_stream_create(&mut p) })?;
        Ok(Self { ptr: p })
    }

    pub fn raw(&self) -> *mut u8 {
        self.ptr
    }

    pub fn sync(&self) -> Result<(), HarnessError> {
        check(unsafe { nc_stream_sync(self.ptr) })
    }
}

impl Drop for HipStream {
    fn drop(&mut self) {
        unsafe {
            let _ = nc_stream_destroy(self.ptr);
        }
    }
}

pub fn device_sync() -> Result<(), HarnessError> {
    check(unsafe { nc_device_sync() })
}

pub fn launch_dram_bw_probe(
    buf: *const u8,
    out: *mut f32,
    bytes: usize,
    stream: &HipStream,
) -> Result<(), HarnessError> {
    check(unsafe { nc_launch_dram_bw_probe(buf, out, bytes as u64, stream.raw()) })
}

pub fn launch_mxfp4_gemv_roofline(
    w_packed: *const u8,
    w_scale: *const u8,
    x: *const f32,
    y: *mut f32,
    rows: i32,
    cols: i32,
    stream: &HipStream,
) -> Result<(), HarnessError> {
    check(unsafe {
        nc_launch_mxfp4_gemv_roofline(w_packed, w_scale, x, y, rows, cols, stream.raw())
    })
}

pub fn launch_expert_w1_sqrelu(
    w1_packed: *const u8,
    w1_scale: *const u8,
    x: *const f32,
    h: *mut f32,
    inter_dim: i32,
    latent_dim: i32,
    stream: &HipStream,
) -> Result<(), HarnessError> {
    check(unsafe {
        nc_launch_expert_w1_sqrelu(w1_packed, w1_scale, x, h, inter_dim, latent_dim, stream.raw())
    })
}

pub fn launch_expert_w2_accum(
    w2_packed: *const u8,
    w2_scale: *const u8,
    h: *const f32,
    y_accum: *mut f32,
    route_weight: f32,
    latent_dim: i32,
    inter_dim: i32,
    zero_first: bool,
    stream: &HipStream,
) -> Result<(), HarnessError> {
    check(unsafe {
        nc_launch_expert_w2_accum(
            w2_packed,
            w2_scale,
            h,
            y_accum,
            route_weight,
            latent_dim,
            inter_dim,
            if zero_first { 1 } else { 0 },
            stream.raw(),
        )
    })
}

#[allow(clippy::too_many_arguments)]
pub fn launch_hot_experts_batched(
    w1_packed_base: *const u8,
    w1_scale_base: *const u8,
    w2_packed_base: *const u8,
    w2_scale_base: *const u8,
    x: *const f32,
    h_scratch_batch: *mut f32,
    y_accum: *mut f32,
    route_weight: f32,
    n_hot: i32,
    inter_dim: i32,
    latent_dim: i32,
    stream: &HipStream,
) -> Result<(), HarnessError> {
    check(unsafe {
        nc_launch_hot_experts_batched(
            w1_packed_base,
            w1_scale_base,
            w2_packed_base,
            w2_scale_base,
            x,
            h_scratch_batch,
            y_accum,
            route_weight,
            n_hot,
            inter_dim,
            latent_dim,
            stream.raw(),
        )
    })
}

pub fn launch_mailbox_signal(
    mb: &MappedMailbox,
    x_latent: *const f32,
    seq: u32,
    layer_id: u32,
    cold_id0: u32,
    cold_id1: u32,
    stream: &HipStream,
) -> Result<(), HarnessError> {
    check(unsafe {
        nc_launch_mailbox_signal(mb.dev_ptr(), x_latent, seq, layer_id, cold_id0, cold_id1, stream.raw())
    })
}

pub fn launch_mailbox_wait_add(
    mb: &MappedMailbox,
    y_accum: *mut f32,
    seq: u32,
    layer_id: u32,
    stream: &HipStream,
) -> Result<(), HarnessError> {
    check(unsafe { nc_launch_mailbox_wait_add(mb.dev_ptr(), y_accum, seq, layer_id, stream.raw()) })
}

#[allow(clippy::too_many_arguments)]
pub fn launch_gdp_decode_step_fp32(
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
    stream: &HipStream,
) -> Result<(), HarnessError> {
    check(unsafe {
        nc_launch_gdp_decode_step_fp32(
            q_in, k_in, v_in,
            conv_q_state, conv_k_state, conv_v_state,
            conv_q_w, conv_k_w, conv_v_w,
            beta_raw, decay_raw, a_log, dt_bias,
            o_gate_raw, o_norm_w, state, y_out,
            stream.raw(),
        )
    })
}

#[allow(clippy::too_many_arguments)]
pub fn launch_gdp_decode_step_fp16(
    q_in: *const f32,
    k_in: *const f32,
    v_in: *const f32,
    conv_q_state: *mut u16,
    conv_k_state: *mut u16,
    conv_v_state: *mut u16,
    conv_q_w: *const f32,
    conv_k_w: *const f32,
    conv_v_w: *const f32,
    beta_raw: *const f32,
    decay_raw: *const f32,
    a_log: *const f32,
    dt_bias: *const f32,
    o_gate_raw: *const f32,
    o_norm_w: *const f32,
    state: *mut u16,
    y_out: *mut f32,
    stream: &HipStream,
) -> Result<(), HarnessError> {
    check(unsafe {
        nc_launch_gdp_decode_step_fp16(
            q_in, k_in, v_in,
            conv_q_state, conv_k_state, conv_v_state,
            conv_q_w, conv_k_w, conv_v_w,
            beta_raw, decay_raw, a_log, dt_bias,
            o_gate_raw, o_norm_w, state, y_out,
            stream.raw(),
        )
    })
}

pub fn quantize_kv_to_fp8(
    src: *const f32,
    dst_fp8: *mut u8,
    dst_scales: *mut f32,
    n_tokens: i32,
    dim: i32,
    stream: &HipStream,
) -> Result<(), HarnessError> {
    check(unsafe { nc_quantize_kv_to_fp8(src, dst_fp8, dst_scales, n_tokens, dim, stream.raw()) })
}

pub fn launch_dsa_indexer_score_fp8(
    q_idx: *const f32,
    w_idx: *const f32,
    k_idx_fp8: *const u8,
    k_idx_scales: *const f32,
    out_scores: *mut f32,
    seq_len: i32,
    stream: &HipStream,
) -> Result<(), HarnessError> {
    check(unsafe {
        nc_launch_dsa_indexer_score_fp8(q_idx, w_idx, k_idx_fp8, k_idx_scales, out_scores, seq_len, stream.raw())
    })
}

pub fn launch_dsa_topk_2048(
    scores: *const f32,
    out_indices: *mut i32,
    seq_len: i32,
    topk: i32,
    stream: &HipStream,
) -> Result<(), HarnessError> {
    check(unsafe { nc_launch_dsa_topk_2048(scores, out_indices, seq_len, topk, stream.raw()) })
}

pub fn launch_dsa_topk_2048_multiblock(
    scores: *const f32,
    out_indices: *mut i32,
    scratch: *mut u32,
    seq_len: i32,
    topk: i32,
    stream: &HipStream,
) -> Result<(), HarnessError> {
    check(unsafe {
        nc_launch_dsa_topk_2048_multiblock(scores, out_indices, scratch, seq_len, topk, stream.raw())
    })
}

pub fn stream_query(stream: &HipStream) -> Result<(), HarnessError> {
    check(unsafe { nc_stream_query(stream.raw()) })
}

#[allow(clippy::too_many_arguments)]
pub fn launch_sparse_mqa_attn_fp8(
    q_attn: *const f32,
    k_cache_fp8: *const u8,
    k_scales: *const f32,
    v_cache_fp8: *const u8,
    v_scales: *const f32,
    topk_indices: *const i32,
    out: *mut f32,
    n_selected: i32,
    stream: &HipStream,
) -> Result<(), HarnessError> {
    check(unsafe {
        nc_launch_sparse_mqa_attn_fp8(
            q_attn, k_cache_fp8, k_scales, v_cache_fp8, v_scales, topk_indices, out, n_selected, stream.raw(),
        )
    })
}

pub fn launch_sparse_mqa_attn_fp32_ref(
    q_attn: *const f32,
    k_cache: *const f32,
    v_cache: *const f32,
    topk_indices: *const i32,
    out: *mut f32,
    n_selected: i32,
    stream: &HipStream,
) -> Result<(), HarnessError> {
    check(unsafe {
        nc_launch_sparse_mqa_attn_fp32_ref(q_attn, k_cache, v_cache, topk_indices, out, n_selected, stream.raw())
    })
}

#[allow(clippy::too_many_arguments)]
pub fn launch_shortcut_route_and_dispatch(
    rt: *mut RoutingTable,
    mb: &MappedMailbox,
    router_scores: *const f32,
    router_sigmoid: *const f32,
    x_latent: *const f32,
    seq: u32,
    layer_id: u32,
    stream: &HipStream,
) -> Result<(), HarnessError> {
    check(unsafe {
        nc_launch_shortcut_route_and_dispatch(
            rt, mb.dev_ptr(), router_scores, router_sigmoid, x_latent, seq, layer_id, stream.raw(),
        )
    })
}

#[allow(clippy::too_many_arguments)]
pub fn launch_indirected_hot_experts(
    rt: *const RoutingTable,
    layer_id: u32,
    w1_packed_base: *const u8,
    w1_scale_base: *const u8,
    w2_packed_base: *const u8,
    w2_scale_base: *const u8,
    x: *const f32,
    h_scratch_batch: *mut f32,
    y_accum: *mut f32,
    inter_dim: i32,
    latent_dim: i32,
    stream: &HipStream,
) -> Result<(), HarnessError> {
    check(unsafe {
        nc_launch_indirected_hot_experts(
            rt, layer_id, w1_packed_base, w1_scale_base, w2_packed_base, w2_scale_base,
            x, h_scratch_batch, y_accum, inter_dim, latent_dim, stream.raw(),
        )
    })
}

#[allow(clippy::too_many_arguments)]
pub fn launch_sparse_mqa_fused16_fp8(
    q_attn: *const f32,
    k_cache_fp8: *const u8,
    k_scales: *const f32,
    v_cache_fp8: *const u8,
    v_scales: *const f32,
    topk_indices: *const i32,
    split_partials: *mut f32,
    out: *mut f32,
    n_selected: i32,
    stream: &HipStream,
) -> Result<(), HarnessError> {
    check(unsafe {
        nc_launch_sparse_mqa_fused16_fp8(
            q_attn,
            k_cache_fp8,
            k_scales,
            v_cache_fp8,
            v_scales,
            topk_indices,
            split_partials,
            out,
            n_selected,
            stream.raw(),
        )
    })
}

#[allow(clippy::too_many_arguments)]
pub fn launch_dsa_score_and_topk_fused(
    q_idx: *const f32,
    w_idx: *const f32,
    k_idx_fp8: *const u8,
    k_idx_scales: *const f32,
    scores: *mut f32,
    scratch: *mut u32,
    out_indices: *mut i32,
    seq_len: i32,
    topk: i32,
    stream: &HipStream,
) -> Result<(), HarnessError> {
    check(unsafe {
        nc_launch_dsa_score_and_topk_fused(
            q_idx,
            w_idx,
            k_idx_fp8,
            k_idx_scales,
            scores,
            scratch,
            out_indices,
            seq_len,
            topk,
            stream.raw(),
        )
    })
}

#[allow(clippy::too_many_arguments)]
pub fn launch_indirected_hot_w1_only(
    rt: *const RoutingTable,
    layer_id: u32,
    w1_packed_base: *const u8,
    w1_scale_base: *const u8,
    x: *const f32,
    h_scratch_batch: *mut f32,
    inter_dim: i32,
    latent_dim: i32,
    stream: &HipStream,
) -> Result<(), HarnessError> {
    check(unsafe {
        nc_launch_indirected_hot_w1_only(
            rt,
            layer_id,
            w1_packed_base,
            w1_scale_base,
            x,
            h_scratch_batch,
            inter_dim,
            latent_dim,
            stream.raw(),
        )
    })
}

#[allow(clippy::too_many_arguments)]
pub fn launch_indirected_hot_w2_wait_add(
    rt: *const RoutingTable,
    mb: &MappedMailbox,
    seq: u32,
    layer_id: u32,
    w2_packed_base: *const u8,
    w2_scale_base: *const u8,
    h_scratch_batch: *const f32,
    y_accum: *mut f32,
    inter_dim: i32,
    latent_dim: i32,
    stream: &HipStream,
) -> Result<(), HarnessError> {
    check(unsafe {
        nc_launch_indirected_hot_w2_wait_add(
            rt,
            mb.dev_ptr(),
            seq,
            layer_id,
            w2_packed_base,
            w2_scale_base,
            h_scratch_batch,
            y_accum,
            inter_dim,
            latent_dim,
            stream.raw(),
        )
    })
}

#[allow(clippy::too_many_arguments)]
pub fn launch_dense_gdp_fused(
    dense_p: *const u8,
    dense_s: *const u8,
    x_dense: *const f32,
    y_dense: *mut f32,
    dense_rows: i32,
    dense_cols: i32,
    q_in: *const f32,
    k_in: *const f32,
    v_in: *const f32,
    conv_q_state: *mut u16,
    conv_k_state: *mut u16,
    conv_v_state: *mut u16,
    conv_q_w: *const f32,
    conv_k_w: *const f32,
    conv_v_w: *const f32,
    beta_raw: *const f32,
    decay_raw: *const f32,
    a_log: *const f32,
    dt_bias: *const f32,
    o_gate_raw: *const f32,
    o_norm_w: *const f32,
    gdp_state: *mut u16,
    gdp_y: *mut f32,
    stream: &HipStream,
) -> Result<(), HarnessError> {
    check(unsafe {
        nc_launch_dense_gdp_fused(
            dense_p, dense_s, x_dense, y_dense, dense_rows, dense_cols,
            q_in, k_in, v_in, conv_q_state, conv_k_state, conv_v_state,
            conv_q_w, conv_k_w, conv_v_w, beta_raw, decay_raw, a_log, dt_bias,
            o_gate_raw, o_norm_w, gdp_state, gdp_y, stream.raw(),
        )
    })
}

#[allow(clippy::too_many_arguments)]
pub fn launch_gdp_only_12_super(
    dense_p_base: *const u8,
    dense_s_base: *const u8,
    x_dense: *const f32,
    y_dense: *mut f32,
    rows_per_layer: i32,
    dense_cols: i32,
    q_in: *const f32,
    k_in: *const f32,
    v_in: *const f32,
    conv_q_all: *mut u16,
    conv_k_all: *mut u16,
    conv_v_all: *mut u16,
    conv_q_w: *const f32,
    conv_k_w: *const f32,
    conv_v_w: *const f32,
    beta_raw: *const f32,
    decay_raw: *const f32,
    a_log: *const f32,
    dt_bias: *const f32,
    o_gate_raw: *const f32,
    o_norm_w: *const f32,
    gdp_state_all: *mut u16,
    gdp_y: *mut f32,
    n_layers: i32,
    barrier_ctr: *mut u32,
    stream: &HipStream,
) -> Result<(), HarnessError> {
    check(unsafe {
        nc_launch_gdp_only_12_super(
            dense_p_base, dense_s_base, x_dense, y_dense, rows_per_layer, dense_cols,
            q_in, k_in, v_in, conv_q_all, conv_k_all, conv_v_all,
            conv_q_w, conv_k_w, conv_v_w, beta_raw, decay_raw, a_log, dt_bias,
            o_gate_raw, o_norm_w, gdp_state_all, gdp_y, n_layers, barrier_ctr, stream.raw(),
        )
    })
}

pub struct HipGraph {
    ptr: *mut u8,
}

impl HipGraph {
    pub fn begin_capture(stream: &HipStream) -> Result<(), HarnessError> {
        check(unsafe { nc_stream_begin_capture(stream.raw()) })
    }

    pub fn end_capture(stream: &HipStream) -> Result<Self, HarnessError> {
        let mut p: *mut u8 = std::ptr::null_mut();
        check(unsafe { nc_stream_end_capture(stream.raw(), &mut p) })?;
        Ok(Self { ptr: p })
    }

    pub fn instantiate(&self) -> Result<HipGraphExec, HarnessError> {
        let mut p: *mut u8 = std::ptr::null_mut();
        check(unsafe { nc_graph_instantiate(self.ptr, &mut p) })?;
        Ok(HipGraphExec { ptr: p })
    }
}

impl Drop for HipGraph {
    fn drop(&mut self) {
        unsafe {
            let _ = nc_graph_destroy(self.ptr);
        }
    }
}

pub struct HipGraphExec {
    ptr: *mut u8,
}

impl HipGraphExec {
    pub fn launch(&self, stream: &HipStream) -> Result<(), HarnessError> {
        check(unsafe { nc_graph_launch(self.ptr, stream.raw()) })
    }
}

impl Drop for HipGraphExec {
    fn drop(&mut self) {
        unsafe {
            let _ = nc_graph_exec_destroy(self.ptr);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn mailbox_abi_layout() {
        assert_eq!(align_of::<Mailbox>(), 64);
        assert_eq!(offset_of!(Mailbox, req_seq), 0);
        assert_eq!(offset_of!(Mailbox, ack_seq), 64);
        assert_eq!(offset_of!(Mailbox, layer_id), 128);
        assert_eq!(offset_of!(Mailbox, x_latent), 216);
        assert_eq!(offset_of!(Mailbox, y_cold), 216 + LATENT_DIM * 2);
        assert!(size_of::<Mailbox>() >= 216 + LATENT_DIM * 4 + MAX_LAYERS * 24);
    }
}
