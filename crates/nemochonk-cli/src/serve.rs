use crate::chat::{sample_next, ChatConfig, Rng, TOOL_CALLS};
use crate::stage3c::faults;
use axum::{
    extract::{Query, State},
    http::StatusCode,
    response::{
        sse::{Event, KeepAlive, Sse},
        Html, IntoResponse, Json, Response,
    },
    routing::{get, post},
    Router,
};
use nemochonk_engine::{
    cpu_pool::detect_worker_cpus,
    ffi::{device_bytes, gpu_arch, init_device, mem_get_info},
    loader::NchonkHeader,
    EngineError, GdpCheckpoint, LoadedModel,
};
use nemochonk_tokenizer::{
    Effort, TekkenTokenizer, ARGS_ID, AVAILABLE_TOOLS_ID, BOS_ID,
    END_AVAILABLE_TOOLS_ID, END_INST_ID, END_SETTINGS_ID, END_SYSTEM_PROMPT_ID, END_THINK_ID,
    END_TOOL_RESULTS_ID, EOS_ID, INST_ID, SETTINGS_ID, SYSTEM_PROMPT_ID, THINK_ID, TOOL_CALLS_ID,
    TOOL_RESULTS_ID,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::VecDeque,
    convert::Infallible,
    io::Read,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::{Instant, SystemTime, UNIX_EPOCH},
};
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::UnboundedReceiverStream;

const INDEX_HTML: &str = include_str!("web/index.html");
const DEFAULT_SETTINGS_PATH: &str = "models/serve_settings.json";
const DEFAULT_PRESETS_PATH: &str = "models/serve_presets.json";
const DEFAULT_HISTORY_PATH: &str = "models/serve_history.json";
const MAX_LOGS: usize = 100;
const MAX_HISTORY: usize = 200;
const CTX_PRESETS: [usize; 9] = [
    4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576,
];
const MAX_SUPPORTED_CTX: usize = 1_048_576;

// Exact byte constants matching crates/nemochonk-engine/src/model.rs
const N_MQA: usize = 8;
const KV_DSA_BYTES_PER_TOK_PER_LAYER: u64 = 256 + 4 + 256 + 4 + 128 + 4; // 652 B
const KV_DSA_BYTES_PER_TOK: u64 = (N_MQA as u64) * KV_DSA_BYTES_PER_TOK_PER_LAYER; // 5,216 B
const MQA_SCORES_BYTES_PER_TOK: u64 = 32 * 4; // 128 B/tok for chunk-32 prefill (model.rs:369)
const CTX_BYTES_PER_TOK: u64 = KV_DSA_BYTES_PER_TOK + MQA_SCORES_BYTES_PER_TOK; // 5,344 B/tok
const GDP_PERSISTENT_BYTES: u64 =
    32 * (24 * 128 * 64 * 4 + 3072 * 3 * 4 + 9216 * 3 * 4 + 4608 * 3 * 4); // 31,653,888 B
const PREFILL_SCRATCH_BYTES: u64 = 64 * 1024 * 1024; // covers C32 nz (32 MB) + MQA/MoE/residual scratch
const WDDM_HEADROOM_BYTES: u64 = 1280 * 1024 * 1024; // safe OS/driver reserve for "ok" vs "tight"

#[derive(Clone, Serialize)]
pub struct LogEntry {
    pub ts: u64,
    pub level: &'static str,
    pub endpoint: &'static str,
    pub prompt_tok: usize,
    pub gen_tok: usize,
    pub prefill_tok_s: Option<f64>,
    pub decode_tok_s: Option<f64>,
    pub status: String,
    pub message: String,
}

#[derive(Clone, Serialize)]
pub struct RuntimeConfig {
    pub model_path: String,
    pub model_name: String,
    pub max_ctx: usize,
    pub thinking_mode: String,
    pub block_tools: bool,
    pub temp: f32,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub max_tokens: Option<usize>,
    pub host: String,
    pub port: u16,
    pub state: String,
    pub last_error: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct SavedSettings {
    pub model_path: Option<String>,
    pub max_ctx: Option<usize>,
    pub thinking_mode: Option<String>,
    pub block_tools: Option<bool>,
    pub temp: Option<f32>,
    pub top_p: Option<f32>,
    pub repeat_penalty: Option<f32>,
    pub max_tokens: Option<usize>,
}

impl SavedSettings {
    pub fn from_runtime(cfg: &RuntimeConfig) -> Self {
        Self {
            model_path: Some(cfg.model_path.clone()),
            max_ctx: Some(cfg.max_ctx),
            thinking_mode: Some(cfg.thinking_mode.clone()),
            block_tools: Some(cfg.block_tools),
            temp: Some(cfg.temp),
            top_p: Some(cfg.top_p),
            repeat_penalty: Some(cfg.repeat_penalty),
            max_tokens: cfg.max_tokens,
        }
    }
}

pub fn settings_path() -> PathBuf {
    PathBuf::from(DEFAULT_SETTINGS_PATH)
}

pub fn presets_path() -> PathBuf {
    PathBuf::from(DEFAULT_PRESETS_PATH)
}

pub fn history_path() -> PathBuf {
    PathBuf::from(DEFAULT_HISTORY_PATH)
}

fn write_json_atomic<T: Serialize + ?Sized>(path: &Path, value: &T) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let json = serde_json::to_string_pretty(value)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, json)?;
    std::fs::rename(&tmp, path)
}

pub fn load_saved_settings(path: &Path) -> Option<SavedSettings> {
    let raw = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

pub fn save_settings(path: &Path, cfg: &RuntimeConfig) -> std::io::Result<()> {
    write_json_atomic(path, &SavedSettings::from_runtime(cfg))
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct PresetEntry {
    pub name: String,
    pub builtin: bool,
    pub max_ctx: Option<usize>,
    pub thinking_mode: String,
    pub block_tools: bool,
    pub temp: f32,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub max_tokens: Option<usize>,
}

pub fn builtin_presets() -> Vec<PresetEntry> {
    vec![
        PresetEntry {
            name: "Fast Chat".into(),
            builtin: true,
            max_ctx: None,
            thinking_mode: "off".into(),
            block_tools: false,
            temp: 0.4,
            top_p: 0.95,
            repeat_penalty: 1.05,
            max_tokens: None,
        },
        PresetEntry {
            name: "Coding / Tools".into(),
            builtin: true,
            max_ctx: None,
            thinking_mode: "high".into(),
            block_tools: false,
            temp: 0.2,
            top_p: 0.95,
            repeat_penalty: 1.05,
            max_tokens: None,
        },
        PresetEntry {
            name: "Deep Reasoning".into(),
            builtin: true,
            max_ctx: None,
            thinking_mode: "max".into(),
            block_tools: false,
            temp: 0.2,
            top_p: 0.95,
            repeat_penalty: 1.05,
            max_tokens: None,
        },
        PresetEntry {
            name: "Deterministic Eval".into(),
            builtin: true,
            max_ctx: None,
            thinking_mode: "high".into(),
            block_tools: true,
            temp: 0.0,
            top_p: 1.0,
            repeat_penalty: 1.0,
            max_tokens: None,
        },
    ]
}

pub fn load_custom_presets(path: &Path) -> Vec<PresetEntry> {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let Ok(mut items) = serde_json::from_str::<Vec<PresetEntry>>(&raw) else {
        return Vec::new();
    };
    for item in &mut items {
        item.builtin = false;
    }
    items
}

pub fn save_custom_presets(path: &Path, items: &[PresetEntry]) -> std::io::Result<()> {
    write_json_atomic(path, items)
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct HistoryEntry {
    pub ts: u64,
    pub req_id: String,
    pub model_name: String,
    pub max_ctx: usize,
    pub thinking_mode: String,
    pub prompt_tok: usize,
    pub gen_tok: usize,
    pub cached_tokens: usize,
    pub prefill_tok_s: Option<f64>,
    pub decode_tok_s: Option<f64>,
    pub hot_hit_pct: Option<f64>,
    pub cpu_zero_skip_pct: Option<f64>,
    pub faults: Option<u64>,
    pub finish_reason: String,
    pub stream: bool,
}

pub fn load_history(path: &Path) -> VecDeque<HistoryEntry> {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return VecDeque::new();
    };
    let Ok(mut items) = serde_json::from_str::<VecDeque<HistoryEntry>>(&raw) else {
        return VecDeque::new();
    };
    while items.len() > MAX_HISTORY {
        items.pop_front();
    }
    items
}

pub fn save_history(path: &Path, items: &VecDeque<HistoryEntry>) -> std::io::Result<()> {
    write_json_atomic(path, items)
}

fn push_history(history: &Mutex<VecDeque<HistoryEntry>>, entry: HistoryEntry) {
    if let Ok(mut q) = history.lock() {
        if q.len() >= MAX_HISTORY {
            q.pop_front();
        }
        q.push_back(entry);
        let _ = save_history(&history_path(), &q);
    }
}

#[derive(Clone)]
pub struct ServeConfig {
    pub host: String,
    pub port: u16,
    pub model_path: String,
    pub model_name: String,
    pub graph_segments: usize,
    pub block_tools: bool,
    pub thinking_mode: String,
    pub temp: f32,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub max_tokens: Option<usize>,
    pub use_graph: bool,
}

#[derive(Clone, Serialize)]
pub struct SystemInfo {
    pub gpu_name: String,
    pub gpu_arch: String,
    pub vram_total_bytes: u64,
    pub vram_free_bytes: u64,
    pub cpu_name: String,
    pub physical_cores: usize,
    pub worker_cores: Vec<usize>,
    pub has_avx512_vnni: bool,
    pub ram_total_bytes: u64,
    pub ram_avail_bytes: u64,
    pub os_name: String,
    pub virtual_lock_status: String,
    pub rocm_version: i32,
}

#[derive(Serialize)]
pub struct BudgetResponse {
    pub model_path: String,
    pub max_ctx: usize,
    pub dense_vram_bytes: u64,
    pub hot_vram_bytes: u64,
    pub kv_and_dsa_vram_bytes: u64,
    pub scratch_vram_bytes: u64,
    pub estimated_total_vram_bytes: u64,
    pub vram_total_bytes: u64,
    pub vram_free_bytes: u64,
    pub vram_available_for_load_bytes: u64,
    pub cold_ram_bytes: u64,
    pub ram_total_bytes: u64,
    pub ram_avail_bytes: u64,
    pub recommended_max_ctx: usize,
    pub fit_status: &'static str,
}

pub struct LiveTelemetry {
    pub start: Instant,
    pub vram_total_bytes: u64,
    pub ram_cold_bytes: AtomicU64,
    pub virtual_lock: String,
    pub busy: AtomicBool,
    pub cancel_flag: AtomicBool,
    pub requests_served: AtomicU64,
    pub gdp_rollbacks: AtomicU64,
    pub ctx_used: AtomicUsize,
    pub has_prefill: AtomicBool,
    pub prefill_tok_s_bits: AtomicU64,
    pub has_decode: AtomicBool,
    pub decode_tok_s_bits: AtomicU64,
    pub has_hit: AtomicBool,
    pub hot_hit_pct_bits: AtomicU64,
    pub has_zero_skip: AtomicBool,
    pub cpu_zero_skip_pct_bits: AtomicU64,
    pub has_faults: AtomicBool,
    pub last_faults: AtomicU64,
}

pub struct CompletionOutcome {
    pub prompt_tokens: usize,
    pub reasoning_content: Option<String>,
    pub text: Option<String>,
    pub tool_calls: Vec<OpenAIToolCall>,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub finish_reason: &'static str,
}

pub enum JobKind {
    Stream(mpsc::UnboundedSender<Result<Event, Infallible>>),
    Once(oneshot::Sender<Result<CompletionOutcome, (StatusCode, String)>>),
}

pub enum EngineCmd {
    Complete {
        req_id: String,
        model_name: String,
        messages: Vec<ChatMessage>,
        tools: Option<serde_json::Value>,
        chat_cfg: ChatConfig,
        seed: Option<u64>,
        effort: Effort,
        direct: bool,
        kind: JobKind,
    },
    Load {
        model_path: String,
        max_ctx: usize,
        reply: oneshot::Sender<Result<String, String>>,
    },
    Unload {
        reply: oneshot::Sender<Result<(), String>>,
    },
}

pub struct AppState {
    pub job_tx: std::sync::mpsc::Sender<EngineCmd>,
    pub cfg: Mutex<RuntimeConfig>,
    pub logs: Mutex<VecDeque<LogEntry>>,
    pub presets: Mutex<Vec<PresetEntry>>,
    pub history: Mutex<VecDeque<HistoryEntry>>,
    pub telemetry: Arc<LiveTelemetry>,
    pub use_graph: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct OpenAIFunctionCall {
    pub name: String,
    pub arguments: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct OpenAIToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: OpenAIFunctionCall,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ContentPart {
    #[serde(rename = "type")]
    pub part_type: Option<String>,
    pub text: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

impl MessageContent {
    pub fn as_text(&self) -> String {
        match self {
            MessageContent::Text(s) => s.clone(),
            MessageContent::Parts(parts) => parts
                .iter()
                .filter_map(|p| {
                    if p.part_type.as_deref().unwrap_or("text") == "text" {
                        p.text.as_deref()
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>()
                .join(""),
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<MessageContent>,
    #[serde(default)]
    pub tool_calls: Option<Vec<OpenAIToolCall>>,
    #[serde(default)]
    #[allow(dead_code)] // Transport metadata, deliberately excluded from v15 prompts.
    pub tool_call_id: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    pub name: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    pub reasoning_content: Option<String>,
}

impl ChatMessage {
    pub fn text(&self) -> String {
        self.content
            .as_ref()
            .map(|c| c.as_text())
            .unwrap_or_default()
    }
}

#[derive(Deserialize)]
pub struct ChatCompletionRequest {
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub stream: bool,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub max_tokens: Option<usize>,
    pub seed: Option<u64>,
    pub repeat_penalty: Option<f32>,
    pub direct: Option<bool>,
    pub block_tools: Option<bool>,
    pub reasoning_effort: Option<String>,
    pub thinking_mode: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    pub stream_options: Option<serde_json::Value>,
    #[serde(default)]
    #[allow(dead_code)]
    pub response_format: Option<serde_json::Value>,
    pub tools: Option<serde_json::Value>,
    pub tool_choice: Option<serde_json::Value>,
}

fn deserialize_double_option<'de, T, D>(deserializer: D) -> Result<Option<Option<T>>, D::Error>
where
    T: Deserialize<'de>,
    D: serde::Deserializer<'de>,
{
    Option::<T>::deserialize(deserializer).map(Some)
}

#[derive(Deserialize)]
pub struct LoadRequest {
    pub model_path: Option<String>,
    pub max_ctx: Option<usize>,
    pub thinking_mode: Option<String>,
    pub block_tools: Option<bool>,
    pub temp: Option<f32>,
    pub top_p: Option<f32>,
    pub repeat_penalty: Option<f32>,
    #[serde(default, deserialize_with = "deserialize_double_option")]
    pub max_tokens: Option<Option<usize>>,
}

#[derive(Deserialize)]
pub struct PresetSaveRequest {
    pub name: String,
    pub max_ctx: Option<usize>,
    pub thinking_mode: String,
    pub block_tools: bool,
    pub temp: f32,
    pub top_p: f32,
    pub repeat_penalty: f32,
    #[serde(default)]
    pub max_tokens: Option<usize>,
}

#[derive(Deserialize)]
pub struct PresetDeleteRequest {
    pub name: String,
}

#[derive(Deserialize)]
pub struct BudgetQuery {
    pub model: Option<String>,
    pub max_ctx: Option<usize>,
}

#[derive(Serialize)]
struct ErrorBody {
    error: ErrorDetail,
}
#[derive(Serialize)]
struct ErrorDetail {
    message: String,
    #[serde(rename = "type")]
    kind: &'static str,
}

fn json_err(code: StatusCode, kind: &'static str, msg: impl Into<String>) -> Response {
    (
        code,
        Json(ErrorBody {
            error: ErrorDetail {
                message: msg.into(),
                kind,
            },
        }),
    )
        .into_response()
}

fn bad_req(msg: impl Into<String>) -> Response {
    json_err(StatusCode::BAD_REQUEST, "invalid_request_error", msg)
}

fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn push_log(logs: &Mutex<VecDeque<LogEntry>>, entry: LogEntry) {
    if let Ok(mut q) = logs.lock() {
        if q.len() >= MAX_LOGS {
            q.pop_front();
        }
        q.push_back(entry);
    }
}

pub fn thinking_mode_to_tekken(mode: &str) -> Result<(bool, Effort), String> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "off" | "direct" => Ok((true, Effort::Low)),
        "low" => Ok((false, Effort::Low)),
        "high" => Ok((false, Effort::High)),
        "max" => Ok((false, Effort::Max)),
        other => Err(format!(
            "invalid thinking_mode '{other}'; expected off, low, high, or max"
        )),
    }
}

pub fn cpu_brand_string() -> String {
    #[cfg(target_arch = "x86_64")]
    {
        let mut bytes = [0u8; 48];
        for (i, leaf) in [0x8000_0002u32, 0x8000_0003, 0x8000_0004]
            .into_iter()
            .enumerate()
        {
            let res = std::arch::x86_64::__cpuid(leaf);
            let off = i * 16;
            bytes[off..off + 4].copy_from_slice(&res.eax.to_le_bytes());
            bytes[off + 4..off + 8].copy_from_slice(&res.ebx.to_le_bytes());
            bytes[off + 8..off + 12].copy_from_slice(&res.ecx.to_le_bytes());
            bytes[off + 12..off + 16].copy_from_slice(&res.edx.to_le_bytes());
        }
        let s = String::from_utf8_lossy(&bytes)
            .trim_matches('\0')
            .trim()
            .to_string();
        if !s.is_empty() {
            return s;
        }
    }
    std::env::consts::ARCH.to_string()
}

fn query_os_ram() -> (u64, u64, i32, String) {
    #[cfg(windows)]
    {
        let (total, free, _disk, rocm_ver, lock_priv) = crate::doctor::win::info();
        let lock_str = if lock_priv == "enabled" {
            "enabled".to_string()
        } else {
            format!("unlocked ({lock_priv})")
        };
        (total, free, rocm_ver, lock_str)
    }
    #[cfg(target_os = "linux")]
    {
        let mut total = 0u64;
        let mut avail = 0u64;
        if let Ok(txt) = std::fs::read_to_string("/proc/meminfo") {
            for line in txt.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    if let Some(kb) = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<u64>().ok())
                    {
                        total = kb * 1024;
                    }
                } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                    if let Some(kb) = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<u64>().ok())
                    {
                        avail = kb * 1024;
                    }
                }
            }
        }
        (total, avail, 0, "best-effort mlock".to_string())
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        (0, 0, 0, "n/a".to_string())
    }
}

pub fn query_system_info() -> SystemInfo {
    let (gpu_name, total_prop, _) = init_device().unwrap_or_else(|_| ("unknown".into(), 0, 0));
    let arch = gpu_arch().unwrap_or_else(|_| "unknown".into());
    let (vram_free, vram_total_live) = mem_get_info().unwrap_or((0, total_prop));
    let worker_cores = detect_worker_cpus();
    let physical_cores = worker_cores.len() + 1;
    let has_avx512_vnni = is_x86_feature_detected!("avx512vnni")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("f16c");
    let (ram_total_bytes, ram_avail_bytes, rocm_version, virtual_lock_status) = query_os_ram();
    SystemInfo {
        gpu_name,
        gpu_arch: arch,
        vram_total_bytes: vram_total_live.max(total_prop),
        vram_free_bytes: vram_free,
        cpu_name: cpu_brand_string(),
        physical_cores,
        worker_cores,
        has_avx512_vnni,
        ram_total_bytes,
        ram_avail_bytes,
        os_name: format!("{} {}", std::env::consts::OS, std::env::consts::ARCH),
        virtual_lock_status,
        rocm_version,
    }
}

pub fn compute_budget(
    header: &NchonkHeader,
    model_path: &str,
    max_ctx: usize,
    vram_total_bytes: u64,
    vram_free_bytes: u64,
    vram_reclaimable_bytes: u64,
    ram_total_bytes: u64,
    ram_avail_bytes: u64,
) -> BudgetResponse {
    let expert_stride = if header.version == 3 {
        1_179_648u64 + 98_304u64
    } else {
        1_572_864u64 + 98_304u64
    };
    let hot_vram_bytes =
        (header.num_moe_layers as u64) * (header.hot_per_layer as u64) * 2 * expert_stride;
    let dense_vram_bytes = header.vram_weight_bytes.saturating_sub(hot_vram_bytes);
    let mqa_scores_bytes = (max_ctx as u64) * MQA_SCORES_BYTES_PER_TOK;
    let scratch_vram_bytes = GDP_PERSISTENT_BYTES + PREFILL_SCRATCH_BYTES + mqa_scores_bytes;
    let kv_and_dsa_vram_bytes = (max_ctx as u64) * KV_DSA_BYTES_PER_TOK;
    let estimated_total_vram_bytes =
        dense_vram_bytes + hot_vram_bytes + kv_and_dsa_vram_bytes + scratch_vram_bytes;
    let vram_available_for_load_bytes = vram_free_bytes
        .saturating_add(vram_reclaimable_bytes)
        .min(vram_total_bytes);
    let cold_ram_bytes = header.cold_bank_bytes() as u64;

    let mut recommended_max_ctx = CTX_PRESETS[0];
    for &p in &CTX_PRESETS {
        let est = dense_vram_bytes
            + hot_vram_bytes
            + (p as u64) * CTX_BYTES_PER_TOK
            + GDP_PERSISTENT_BYTES
            + PREFILL_SCRATCH_BYTES;
        if est.saturating_add(WDDM_HEADROOM_BYTES) <= vram_available_for_load_bytes {
            recommended_max_ctx = p;
        }
    }
    let fit_status = if estimated_total_vram_bytes > vram_available_for_load_bytes {
        "oom"
    } else if estimated_total_vram_bytes.saturating_add(WDDM_HEADROOM_BYTES)
        > vram_available_for_load_bytes
    {
        "tight"
    } else {
        "ok"
    };

    BudgetResponse {
        model_path: model_path.to_string(),
        max_ctx,
        dense_vram_bytes,
        hot_vram_bytes,
        kv_and_dsa_vram_bytes,
        scratch_vram_bytes,
        estimated_total_vram_bytes,
        vram_total_bytes,
        vram_free_bytes,
        vram_available_for_load_bytes,
        cold_ram_bytes,
        ram_total_bytes,
        ram_avail_bytes,
        recommended_max_ctx,
        fit_status,
    }
}

pub fn should_enable_tools(
    tools: Option<&serde_json::Value>,
    tool_choice: Option<&serde_json::Value>,
    block_tools: bool,
) -> bool {
    if block_tools {
        return false;
    }
    let has_tools = tools
        .and_then(|v| v.as_array())
        .map(|a| !a.is_empty())
        .unwrap_or(false);
    if !has_tools {
        return false;
    }
    if let Some(tc) = tool_choice {
        if tc
            .as_str()
            .map(|s| s.eq_ignore_ascii_case("none"))
            .unwrap_or(false)
        {
            return false;
        }
    }
    true
}

pub fn validate_request(req: &ChatCompletionRequest, max_ctx: usize) -> Result<(), String> {
    if req.messages.is_empty() {
        return Err("messages must not be empty".into());
    }
    if let Some(mt) = req.max_tokens {
        if mt == 0 || mt >= max_ctx {
            return Err(format!("max_tokens must be in 1..{max_ctx}"));
        }
    }
    if let Some(t) = req.temperature {
        if !t.is_finite() || t < 0.0 {
            return Err("temperature must be a finite non-negative number".into());
        }
    }
    if let Some(p) = req.top_p {
        if !p.is_finite() || p <= 0.0 || p > 1.0 {
            return Err("top_p must be in (0, 1]".into());
        }
    }
    if req.seed == Some(0) {
        return Err("seed must be nonzero".into());
    }
    Ok(())
}

fn gen_call_id(idx: usize) -> String {
    let ts = unix_ts() % 1_000_000;
    format!("call_{ts:06}{idx:03}")
}

fn extract_balanced_json(s: &str) -> Option<(&str, &str)> {
    let trimmed = s.trim_start();
    let start_offset = s.len() - trimmed.len();
    let first = trimmed.chars().next()?;
    if first != '{' && first != '[' {
        return None;
    }
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    for (i, ch) in trimmed.char_indices() {
        if in_str {
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '{' | '[' => depth += 1,
            '}' | ']' => {
                depth -= 1;
                if depth == 0 {
                    let end = start_offset + i + ch.len_utf8();
                    return Some((&s[start_offset..end], &s[end..]));
                }
            }
            _ => {}
        }
    }
    None
}

fn call_deltas(index: usize, call: &OpenAIToolCall) -> Vec<serde_json::Value> {
    let mut args = call.function.arguments.as_str();
    let mut result = Vec::new();
    while !args.is_empty() {
        let mut end = args.len().min(512);
        while !args.is_char_boundary(end) {
            end -= 1
        }
        let (part, rest) = args.split_at(end);
        let mut delta = serde_json::json!({"index":index,"function":{"arguments":part}});
        if result.is_empty() {
            delta["id"] = call.id.clone().into();
            delta["type"] = "function".into();
            delta["function"]["name"] = call.function.name.clone().into();
        }
        result.push(delta);
        args = rest;
    }
    result
}

fn valid_name(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"_.-".contains(&c))
}

fn valid_args(s: &str) -> bool {
    matches!(
        serde_json::from_str::<serde_json::Value>(s),
        Ok(serde_json::Value::Object(_) | serde_json::Value::Array(_))
    )
}

fn tool_head(head: &str) -> (&str, &str) {
    if let Some((name, id)) = head.split_once("[CALL_ID]") {
        return (name.trim(), id.trim());
    }
    if let Some((name, digits)) = head.rsplit_once("egcall_") {
        if !name.is_empty() && !digits.is_empty() && digits.bytes().all(|x| x.is_ascii_digit()) {
            return (name.trim(), &head[name.len()..]);
        }
    }
    (head.trim(), "")
}

pub fn parse_tool_calls(raw: &str) -> (Option<String>, Vec<OpenAIToolCall>) {
    let Some(first_idx) = raw.find("[TOOL_CALLS]") else {
        return (Some(raw.to_string()), Vec::new());
    };
    let prefix = raw[..first_idx].trim();
    let mut rest = &raw[first_idx..];
    let mut calls = Vec::new();
    let mut call_idx = 0usize;

    while let Some(pos) = rest.find("[TOOL_CALLS]") {
        let after = &rest[pos + "[TOOL_CALLS]".len()..];
        let trimmed = after.trim_start();

        // Format C: JSON array or object right after [TOOL_CALLS]
        if trimmed.starts_with('[') || trimmed.starts_with('{') {
            if let Some((json_slice, tail)) = extract_balanced_json(after) {
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(json_slice) {
                    let items: Vec<&serde_json::Value> = match val.as_array() {
                        Some(arr) => arr.iter().collect(),
                        None => vec![&val],
                    };
                    for item in items {
                        let name = item
                            .get("name")
                            .or_else(|| item.get("function").and_then(|f| f.get("name")))
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        if !valid_name(&name) {
                            continue;
                        }
                        let args_val = item
                            .get("arguments")
                            .or_else(|| item.get("function").and_then(|f| f.get("arguments")));
                        let arguments = match args_val {
                            Some(serde_json::Value::String(s)) => s.clone(),
                            Some(v) => v.to_string(),
                            None => "{}".to_string(),
                        };
                        if !valid_args(&arguments) {
                            continue;
                        }
                        let id = item
                            .get("id")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                            .map(|s| s.to_string())
                            .unwrap_or_else(|| gen_call_id(call_idx));
                        calls.push(OpenAIToolCall {
                            id,
                            kind: "function".to_string(),
                            function: OpenAIFunctionCall { name, arguments },
                        });
                        call_idx += 1;
                    }
                    rest = tail;
                    continue;
                }
            }
            break;
        }

        let next = after.find("[TOOL_CALLS]").unwrap_or(after.len());
        let seg = &after[..next];
        rest = &after[next..];
        let split = seg
            .find("[ARGS]")
            .filter(|&i| !seg[..i].contains('{'))
            .map(|i| {
                let after = &seg[i + 6..];
                if let Some(digits) = after.strip_prefix("egcall_") {
                    if let Some((n, _)) = digits.split_once("[ARGS]") {
                        if !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit()) {
                            return i + 13 + n.len();
                        }
                    }
                }
                i
            });
        let Some(end) = split.or_else(|| seg.find('{')) else {
            continue;
        };
        let mut head = seg[..end].trim();
        if let Some((name, raw_id)) = head.split_once("[ARGS]") {
            if !raw_id.starts_with("egcall_") {
                continue;
            }
            head = name;
        }
        let (name, id) = tool_head(head);
        if !valid_name(name) {
            continue;
        }
        let args = &after[end + if split.is_some() { 6 } else { 0 }..];
        let Some((json, tail)) = extract_balanced_json(args) else {
            continue;
        };
        if !valid_args(json) {
            continue;
        }
        calls.push(OpenAIToolCall {
            id: if id.is_empty() {
                gen_call_id(call_idx)
            } else {
                id.to_owned()
            },
            kind: "function".into(),
            function: OpenAIFunctionCall {
                name: name.into(),
                arguments: json.into(),
            },
        });
        call_idx += 1;
        rest = tail;
    }

    if calls.is_empty() {
        return (Some(prefix.to_string()), Vec::new());
    }
    let clean_content = if prefix.is_empty() {
        None
    } else {
        Some(prefix.to_string())
    };
    (clean_content, calls)
}

pub fn build_prompt_ids_with_tools(
    tok: &TekkenTokenizer,
    messages: &[ChatMessage],
    effort: Effort,
    direct: bool,
    tools: Option<&serde_json::Value>,
) -> Result<Vec<u32>, String> {
    let mut sys_prefix = String::new();
    let mut ids = Vec::new();
    let mut started = false;
    let mut has_user = false;
    let tools_json = tools
        .filter(|v| v.as_array().map(|a| !a.is_empty()).unwrap_or(false))
        .map(|v| serde_json::to_string(v).unwrap_or_default());

    let push_header = |ids: &mut Vec<u32>, sys: &str| -> Result<(), String> {
        let level = match effort {
            Effort::Low => "low",
            Effort::High => "high",
            Effort::Max => "max",
        };
        ids.extend([BOS_ID, SETTINGS_ID]);
        ids.extend(
            tok.encode_literal_ids(&format!(r#"{{"reasoning_effort": "{level}"}}"#))
                .map_err(|e| e.to_string())?,
        );
        ids.push(END_SETTINGS_ID);
        if let Some(ref tj) = tools_json {
            if !sys.is_empty() {
                ids.push(SYSTEM_PROMPT_ID);
                ids.extend(tok.encode_literal_ids(sys).map_err(|e| e.to_string())?);
                ids.push(END_SYSTEM_PROMPT_ID);
            }
            ids.push(AVAILABLE_TOOLS_ID);
            ids.extend(tok.encode_literal_ids(tj).map_err(|e| e.to_string())?);
            ids.push(END_AVAILABLE_TOOLS_ID);
        }
        Ok(())
    };

    for msg in messages {
        match msg.role.as_str() {
            "system" | "developer" => {
                let txt = msg.text();
                if !txt.trim().is_empty() {
                    if !sys_prefix.is_empty() {
                        sys_prefix.push_str("\n\n");
                    }
                    sys_prefix.push_str(txt.trim());
                }
            }
            "user" => {
                let user_text = msg.text();
                if !started {
                    if tools_json.is_some() {
                        push_header(&mut ids, &sys_prefix)?;
                        ids.push(INST_ID);
                        ids.extend(
                            tok.encode_literal_ids(&user_text)
                                .map_err(|e| e.to_string())?,
                        );
                        ids.push(END_INST_ID);
                    } else {
                        let text = if !sys_prefix.is_empty() {
                            format!("{sys_prefix}\n\n{user_text}")
                        } else {
                            user_text
                        };
                        ids.extend(
                            tok.user_turn(&text, true, effort)
                                .map_err(|e| e.to_string())?,
                        );
                    }
                    started = true;
                } else {
                    ids.push(INST_ID);
                    ids.extend(
                        tok.encode_literal_ids(&user_text)
                            .map_err(|e| e.to_string())?,
                    );
                    ids.push(END_INST_ID);
                }
                has_user = true;
            }
            "assistant" => {
                if !started {
                    push_header(&mut ids, &sys_prefix)?;
                    started = true;
                }
                let txt = msg.text();
                if !txt.is_empty() {
                    ids.extend(tok.encode(&txt, false));
                }
                if let Some(ref tcs) = msg.tool_calls {
                    for tc in tcs {
                        ids.push(TOOL_CALLS_ID);
                        ids.extend(
                            tok.encode_literal_ids(&tc.function.name)
                                .map_err(|e| e.to_string())?,
                        );
                        // Tekken v15 inherits v13: IDs live only on the API wire.
                        ids.push(ARGS_ID);
                        let args_str = if tc.function.arguments.trim().is_empty() {
                            "{}"
                        } else {
                            tc.function.arguments.trim()
                        };
                        ids.extend(
                            tok.encode_literal_ids(args_str)
                                .map_err(|e| e.to_string())?,
                        );
                    }
                }
                ids.push(EOS_ID);
            }
            "tool" => {
                if !started {
                    push_header(&mut ids, &sys_prefix)?;
                    started = true;
                }
                ids.push(TOOL_RESULTS_ID);
                ids.extend(
                    tok.encode_literal_ids(&msg.text())
                        .map_err(|e| e.to_string())?,
                );
                ids.push(END_TOOL_RESULTS_ID);
            }
            other => {
                let _ = other;
                // Gracefully treat unknown roles as user text rather than breaking clients with HTTP 400.
                let txt = msg.text();
                if !txt.is_empty() {
                    if !started {
                        push_header(&mut ids, &sys_prefix)?;
                        started = true;
                    }
                    ids.push(INST_ID);
                    ids.extend(tok.encode_literal_ids(&txt).map_err(|e| e.to_string())?);
                    ids.push(END_INST_ID);
                    has_user = true;
                }
            }
        }
    }
    if !has_user && !started {
        return Err("at least one message with content is required".into());
    }
    if direct {
        ids.extend([THINK_ID, END_THINK_ID]);
    }
    Ok(ids)
}

#[allow(dead_code)]
pub fn build_prompt_ids(
    tok: &TekkenTokenizer,
    messages: &[ChatMessage],
    effort: Effort,
    direct: bool,
) -> Result<Vec<u32>, String> {
    build_prompt_ids_with_tools(tok, messages, effort, direct, None)
}

pub fn utf8_stream_delta(tok: &TekkenTokenizer, all_ids: &[u32], prev_len: &mut usize) -> String {
    let full = tok.decode(all_ids).unwrap_or_default();
    if full.ends_with('\u{FFFD}') {
        return String::new();
    }
    if full.len() > *prev_len && full.is_char_boundary(*prev_len) {
        let delta = full[*prev_len..].to_string();
        *prev_len = full.len();
        delta
    } else {
        String::new()
    }
}

fn read_nchonk_header(path: &Path) -> Result<NchonkHeader, String> {
    let mut f = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut hdr_buf = [0u8; NchonkHeader::SIZE];
    f.read_exact(&mut hdr_buf).map_err(|e| e.to_string())?;
    NchonkHeader::from_bytes(&hdr_buf)
        .ok_or_else(|| format!("invalid .nchonk header: {}", path.display()))
}

fn inspect_nchonk_file(path: &Path) -> Option<serde_json::Value> {
    let meta = std::fs::metadata(path).ok()?;
    let h = read_nchonk_header(path).ok()?;
    let layout = if h.version == 3 {
        "cptc-v3"
    } else if h.cold_layout == 2 {
        "fwht64-lm"
    } else if h.cold_layout == 1 {
        "ternary-col-tiled"
    } else {
        "ternary-row-major"
    };
    let filename = path.file_name()?.to_string_lossy().into_owned();
    Some(serde_json::json!({
        "path": path.display().to_string(),
        "filename": filename,
        "size_bytes": meta.len(),
        "version": h.version,
        "layout": layout,
        "hot_per_layer": h.hot_per_layer,
        "cold_per_layer": h.cold_per_layer,
        "vram_weight_bytes": h.vram_weight_bytes,
        "ram_cold_bytes": h.cold_bank_bytes(),
    }))
}

fn scan_models(active_path: &str) -> Vec<serde_json::Value> {
    let mut seen = std::collections::BTreeSet::new();
    let mut out = Vec::new();
    let mut dirs: Vec<PathBuf> = vec![PathBuf::from("models")];
    if let Some(p) = Path::new(active_path).parent() {
        dirs.push(p.to_path_buf());
    }
    for dir in dirs {
        if let Ok(rd) = std::fs::read_dir(&dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.extension().and_then(|s| s.to_str()) == Some("nchonk") {
                    let canon = std::fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
                    if seen.insert(canon) {
                        if let Some(info) = inspect_nchonk_file(&p) {
                            out.push(info);
                        }
                    }
                }
            }
        }
    }
    out.sort_by(|a, b| {
        a.get("filename")
            .and_then(|v| v.as_str())
            .cmp(&b.get("filename").and_then(|v| v.as_str()))
    });
    out
}

async fn index_handler() -> Html<&'static str> {
    Html(INDEX_HTML)
}

async fn api_system_handler() -> Json<SystemInfo> {
    Json(query_system_info())
}

fn canonical_model(raw: &str) -> Result<String, &'static str> {
    let p = Path::new(raw);
    let valid = |p: &Path| {
        p.extension()
            .is_some_and(|s| s.eq_ignore_ascii_case("nchonk"))
    };
    if !valid(p)
        || p.components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
        || raw.starts_with(['\\', '/']) && cfg!(windows)
        || raw
            .split(['\\', '/'])
            .enumerate()
            .any(|(i, c)| c.contains(':') && !(i == 0 && c.len() == 2 && c.ends_with(':')))
    {
        return Err("invalid model path");
    }
    let canonical = p.canonicalize().map_err(|_| "model not found")?;
    if !canonical.is_file() || !valid(&canonical) {
        return Err("invalid model file");
    }
    let value = canonical.to_str().ok_or("invalid path encoding")?;
    if value.starts_with(r"\\?\UNC\") {
        return Err("network paths disabled");
    }
    Ok(value.strip_prefix(r"\\?\").unwrap_or(value).to_string())
}

async fn api_budget_handler(
    State(state): State<Arc<AppState>>,
    Query(q): Query<BudgetQuery>,
) -> Response {
    let (default_model, default_ctx) = state
        .cfg
        .lock()
        .map(|c| (c.model_path.clone(), c.max_ctx))
        .unwrap_or_default();
    let model_path = match canonical_model(&q.model.unwrap_or(default_model)) {
        Ok(p) => p,
        Err(e) => return bad_req(e),
    };
    let max_ctx = q
        .max_ctx
        .unwrap_or(default_ctx)
        .clamp(1024, MAX_SUPPORTED_CTX);
    let header = match read_nchonk_header(Path::new(&model_path)) {
        Ok(h) => h,
        Err(e) => return bad_req(e),
    };
    let (vram_free, vram_total) = mem_get_info().unwrap_or((0, state.telemetry.vram_total_bytes));
    let (ram_total, ram_avail, _, _) = query_os_ram();
    let reclaimable_vram = device_bytes() as u64;
    let reclaimable_ram = state.telemetry.ram_cold_bytes.load(Ordering::Relaxed);
    let resp = compute_budget(
        &header,
        &model_path,
        max_ctx,
        vram_total.max(state.telemetry.vram_total_bytes),
        vram_free,
        reclaimable_vram,
        ram_total,
        ram_avail.saturating_add(reclaimable_ram),
    );
    Json(resp).into_response()
}

async fn health_handler(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let (model_name, max_ctx, engine_state) = state
        .cfg
        .lock()
        .map(|c| (c.model_name.clone(), c.max_ctx, c.state.clone()))
        .unwrap_or_else(|_| ("unknown".into(), 0, "error".into()));
    Json(serde_json::json!({
        "status": if engine_state == "error" { "error" } else { "ok" },
        "state": engine_state,
        "model": model_name,
        "max_ctx": max_ctx,
        "busy": state.telemetry.busy.load(Ordering::Relaxed),
        "vram_bytes": device_bytes() as u64,
        "ram_cold_bytes": state.telemetry.ram_cold_bytes.load(Ordering::Relaxed),
    }))
}

async fn api_models_handler(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let active = state
        .cfg
        .lock()
        .map(|c| c.model_path.clone())
        .unwrap_or_default();
    Json(serde_json::json!({ "models": scan_models(&active), "active": active }))
}

async fn api_config_handler(State(state): State<Arc<AppState>>) -> Response {
    match state.cfg.lock() {
        Ok(c) => Json(c.clone()).into_response(),
        Err(_) => json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "config lock",
        ),
    }
}

async fn api_logs_handler(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let list: Vec<LogEntry> = state
        .logs
        .lock()
        .map(|q| q.iter().cloned().collect())
        .unwrap_or_default();
    Json(serde_json::json!({ "logs": list }))
}

fn validate_tuning_fields(
    thinking_mode: &str,
    temp: f32,
    top_p: f32,
    repeat_penalty: f32,
    max_tokens: Option<usize>,
    max_ctx: Option<usize>,
) -> Result<String, String> {
    thinking_mode_to_tekken(thinking_mode)?;
    if !temp.is_finite() || temp < 0.0 {
        return Err("temp must be finite and >= 0".into());
    }
    if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
        return Err("top_p must be in (0, 1]".into());
    }
    if !repeat_penalty.is_finite() || repeat_penalty < 1.0 {
        return Err("repeat_penalty must be >= 1.0".into());
    }
    if let Some(mt) = max_tokens {
        if mt == 0 || mt > MAX_SUPPORTED_CTX {
            return Err(format!("max_tokens must be in 1..={MAX_SUPPORTED_CTX}"));
        }
    }
    if let Some(ctx) = max_ctx {
        if !(1024..=MAX_SUPPORTED_CTX).contains(&ctx) {
            return Err(format!("max_ctx must be in 1024..={MAX_SUPPORTED_CTX}"));
        }
    }
    Ok(thinking_mode.trim().to_ascii_lowercase())
}

async fn api_save_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<LoadRequest>,
) -> Response {
    let saved_res = {
        let Ok(mut c) = state.cfg.lock() else {
            return json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "config lock",
            );
        };
        let next_path = if let Some(ref raw) = req.model_path {
            match canonical_model(raw) {
                Ok(p) => p,
                Err(e) => return bad_req(e),
            }
        } else {
            c.model_path.clone()
        };
        let next_ctx = req.max_ctx.unwrap_or(c.max_ctx);
        let next_tm = req.thinking_mode.as_deref().unwrap_or(&c.thinking_mode);
        let next_temp = req.temp.unwrap_or(c.temp);
        let next_top_p = req.top_p.unwrap_or(c.top_p);
        let next_rp = req.repeat_penalty.unwrap_or(c.repeat_penalty);
        let next_mt = req.max_tokens.unwrap_or(c.max_tokens);
        let norm_tm = match validate_tuning_fields(
            next_tm,
            next_temp,
            next_top_p,
            next_rp,
            next_mt,
            Some(next_ctx),
        ) {
            Ok(v) => v,
            Err(e) => return bad_req(e),
        };
        let mut to_save = c.clone();
        to_save.model_path = next_path;
        to_save.max_ctx = next_ctx;
        to_save.thinking_mode = norm_tm.clone();
        if let Some(bt) = req.block_tools {
            to_save.block_tools = bt;
            c.block_tools = bt;
        }
        to_save.temp = next_temp;
        to_save.top_p = next_top_p;
        to_save.repeat_penalty = next_rp;
        to_save.max_tokens = next_mt;
        // Apply non-reload sampling/mode fields live; preserve loaded model_path/max_ctx until LOAD/APPLY.
        c.thinking_mode = norm_tm;
        c.temp = next_temp;
        c.top_p = next_top_p;
        c.repeat_penalty = next_rp;
        c.max_tokens = next_mt;
        save_settings(&settings_path(), &to_save)
    };
    match saved_res {
        Ok(()) => {
            push_log(
                &state.logs,
                LogEntry {
                    ts: unix_ts(),
                    level: "INFO",
                    endpoint: "/api/save",
                    prompt_tok: 0,
                    gen_tok: 0,
                    prefill_tok_s: None,
                    decode_tok_s: None,
                    status: "200".into(),
                    message: "Settings saved to models/serve_settings.json".into(),
                },
            );
            api_config_handler(State(state)).await
        }
        Err(e) => json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "io_error",
            format!("save failed: {e}"),
        ),
    }
}

async fn api_presets_handler(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let mut all = builtin_presets();
    if let Ok(custom) = state.presets.lock() {
        all.extend(custom.iter().cloned());
    }
    Json(serde_json::json!({ "presets": all }))
}

async fn api_presets_save_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<PresetSaveRequest>,
) -> Response {
    let name = req.name.trim().to_string();
    if name.is_empty() || name.len() > 64 {
        return bad_req("preset name must be 1..=64 chars");
    }
    if builtin_presets()
        .iter()
        .any(|p| p.name.eq_ignore_ascii_case(&name))
    {
        return bad_req("cannot overwrite built-in preset name");
    }
    let norm_tm = match validate_tuning_fields(
        &req.thinking_mode,
        req.temp,
        req.top_p,
        req.repeat_penalty,
        req.max_tokens,
        req.max_ctx,
    ) {
        Ok(v) => v,
        Err(e) => return bad_req(e),
    };
    let entry = PresetEntry {
        name: name.clone(),
        builtin: false,
        max_ctx: req.max_ctx,
        thinking_mode: norm_tm,
        block_tools: req.block_tools,
        temp: req.temp,
        top_p: req.top_p,
        repeat_penalty: req.repeat_penalty,
        max_tokens: req.max_tokens,
    };
    let save_res = {
        let Ok(mut list) = state.presets.lock() else {
            return json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "presets lock",
            );
        };
        if let Some(existing) = list
            .iter_mut()
            .find(|p| p.name.eq_ignore_ascii_case(&name))
        {
            *existing = entry;
        } else {
            list.push(entry);
        }
        save_custom_presets(&presets_path(), &list)
    };
    match save_res {
        Ok(()) => api_presets_handler(State(state)).await.into_response(),
        Err(e) => json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "io_error",
            format!("preset save failed: {e}"),
        ),
    }
}

async fn api_presets_delete_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<PresetDeleteRequest>,
) -> Response {
    let target = req.name.trim();
    if target.is_empty() {
        return bad_req("preset name required");
    }
    if builtin_presets()
        .iter()
        .any(|p| p.name.eq_ignore_ascii_case(target))
    {
        return bad_req("cannot delete built-in preset");
    }
    let res = {
        let Ok(mut list) = state.presets.lock() else {
            return json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "presets lock",
            );
        };
        let before = list.len();
        list.retain(|p| !p.name.eq_ignore_ascii_case(target));
        if list.len() == before {
            return bad_req("preset not found");
        }
        save_custom_presets(&presets_path(), &list)
    };
    match res {
        Ok(()) => api_presets_handler(State(state)).await.into_response(),
        Err(e) => json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "io_error",
            format!("preset delete failed: {e}"),
        ),
    }
}

async fn api_history_handler(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let items: Vec<HistoryEntry> = state
        .history
        .lock()
        .map(|q| q.iter().cloned().collect())
        .unwrap_or_default();
    Json(serde_json::json!({ "history": items }))
}

async fn api_history_clear_handler(State(state): State<Arc<AppState>>) -> Response {
    let res = if let Ok(mut q) = state.history.lock() {
        q.clear();
        save_history(&history_path(), &q)
    } else {
        return json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "history lock",
        );
    };
    match res {
        Ok(()) => Json(serde_json::json!({ "ok": true })).into_response(),
        Err(e) => json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "io_error",
            format!("history clear failed: {e}"),
        ),
    }
}

async fn api_unload_handler(State(state): State<Arc<AppState>>) -> Response {
    {
        let Ok(c) = state.cfg.lock() else {
            return json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "config lock",
            );
        };
        if c.state == "busy" || c.state == "loading" {
            return json_err(
                StatusCode::CONFLICT,
                "conflict",
                format!("cannot unload while state is '{}'", c.state),
            );
        }
    }
    let (otx, orx) = oneshot::channel();
    if state.job_tx.send(EngineCmd::Unload { reply: otx }).is_err() {
        return json_err(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "engine down",
        );
    }
    match orx.await {
        Ok(Ok(())) => {
            if let Ok(mut c) = state.cfg.lock() {
                c.state = "idle".into();
                c.last_error = None;
            }
            push_log(
                &state.logs,
                LogEntry {
                    ts: unix_ts(),
                    level: "INFO",
                    endpoint: "/api/unload",
                    prompt_tok: 0,
                    gen_tok: 0,
                    prefill_tok_s: None,
                    decode_tok_s: None,
                    status: "200".into(),
                    message: "Model unloaded; VRAM and host cold bank released".into(),
                },
            );
            Json(serde_json::json!({ "ok": true, "state": "idle" })).into_response()
        }
        Ok(Err(e)) => json_err(StatusCode::CONFLICT, "conflict", e),
        Err(_) => json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "unload dropped",
        ),
    }
}

async fn api_load_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<LoadRequest>,
) -> Response {
    let (need_reload, target_path, target_ctx) = {
        let Ok(mut c) = state.cfg.lock() else {
            return json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "config lock",
            );
        };
        if c.state == "busy" || c.state == "loading" {
            return json_err(
                StatusCode::CONFLICT,
                "conflict",
                format!("cannot load while state is '{}'", c.state),
            );
        }
        let next_path = match canonical_model(req.model_path.as_deref().unwrap_or(&c.model_path)) {
            Ok(p) => p,
            Err(e) => return bad_req(e),
        };
        if let Some(ref tm) = req.thinking_mode {
            if let Err(err) = thinking_mode_to_tekken(tm) {
                return bad_req(err);
            }
            c.thinking_mode = tm.trim().to_ascii_lowercase();
        }
        if let Some(bt) = req.block_tools {
            c.block_tools = bt;
        }
        if let Some(t) = req.temp {
            if !t.is_finite() || t < 0.0 {
                return bad_req("temp must be finite and >= 0");
            }
            c.temp = t;
        }
        if let Some(p) = req.top_p {
            if !p.is_finite() || p <= 0.0 || p > 1.0 {
                return bad_req("top_p must be in (0, 1]");
            }
            c.top_p = p;
        }
        if let Some(rp) = req.repeat_penalty {
            if !rp.is_finite() || rp < 1.0 {
                return bad_req("repeat_penalty must be >= 1.0");
            }
            c.repeat_penalty = rp;
        }
        if let Some(mt_opt) = req.max_tokens {
            if let Some(mt) = mt_opt {
                if mt == 0 || mt > MAX_SUPPORTED_CTX {
                    return bad_req(format!("max_tokens must be in 1..={MAX_SUPPORTED_CTX}"));
                }
            }
            c.max_tokens = mt_opt;
        }

        let next_ctx = req.max_ctx.unwrap_or(c.max_ctx);
        if !(1024..=MAX_SUPPORTED_CTX).contains(&next_ctx) {
            return bad_req(format!("max_ctx must be in 1024..={MAX_SUPPORTED_CTX}"));
        }
        let p = Path::new(&next_path);
        if !p.is_file() || p.extension().and_then(|s| s.to_str()) != Some("nchonk") {
            return bad_req(format!("invalid or missing .nchonk file: {next_path}"));
        }
        let reload = c.state == "idle"
            || c.state == "error"
            || next_path != c.model_path
            || next_ctx != c.max_ctx;
        if reload {
            c.state = "loading".into();
            c.last_error = None;
        }
        (reload, next_path, next_ctx)
    };

    if !need_reload {
        let save_res = state
            .cfg
            .lock()
            .ok()
            .map(|c| save_settings(&settings_path(), &c));
        let msg = match save_res {
            Some(Ok(())) => {
                "Default server parameters updated & saved (no reload needed)".to_string()
            }
            Some(Err(e)) => {
                format!("Default server parameters updated; save failed: {e}")
            }
            None => "Default server parameters updated (no reload needed)".to_string(),
        };
        push_log(
            &state.logs,
            LogEntry {
                ts: unix_ts(),
                level: "INFO",
                endpoint: "/api/load",
                prompt_tok: 0,
                gen_tok: 0,
                prefill_tok_s: None,
                decode_tok_s: None,
                status: "200".into(),
                message: msg,
            },
        );
        return api_config_handler(State(state)).await;
    }

    let (otx, orx) = oneshot::channel();
    if state
        .job_tx
        .send(EngineCmd::Load {
            model_path: target_path.clone(),
            max_ctx: target_ctx,
            reply: otx,
        })
        .is_err()
    {
        return json_err(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "engine down",
        );
    }
    match orx.await {
        Ok(Ok(name)) => {
            let save_res = if let Ok(mut c) = state.cfg.lock() {
                c.model_path = target_path.clone();
                c.model_name = name.clone();
                c.max_ctx = target_ctx;
                c.state = "ready".into();
                c.last_error = None;
                Some(save_settings(&settings_path(), &c))
            } else {
                None
            };
            let msg = match save_res {
                Some(Ok(())) => format!("Loaded {name} (max_ctx={target_ctx}, saved)"),
                Some(Err(e)) => format!("Loaded {name} (max_ctx={target_ctx}; save failed: {e})"),
                None => format!("Loaded {name} (max_ctx={target_ctx})"),
            };
            push_log(
                &state.logs,
                LogEntry {
                    ts: unix_ts(),
                    level: "INFO",
                    endpoint: "/api/load",
                    prompt_tok: 0,
                    gen_tok: 0,
                    prefill_tok_s: None,
                    decode_tok_s: None,
                    status: "200".into(),
                    message: msg,
                },
            );
            api_config_handler(State(state)).await
        }
        Ok(Err(e)) => {
            if let Ok(mut c) = state.cfg.lock() {
                c.state = "error".into();
                c.last_error = Some(e.clone());
            }
            push_log(
                &state.logs,
                LogEntry {
                    ts: unix_ts(),
                    level: "ERROR",
                    endpoint: "/api/load",
                    prompt_tok: 0,
                    gen_tok: 0,
                    prefill_tok_s: None,
                    decode_tok_s: None,
                    status: "500".into(),
                    message: e.clone(),
                },
            );
            json_err(StatusCode::INTERNAL_SERVER_ERROR, "load_error", e)
        }
        Err(_) => json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "load dropped",
        ),
    }
}

async fn cancel_handler(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    state.telemetry.cancel_flag.store(true, Ordering::Release);
    Json(serde_json::json!({ "cancelled": true }))
}

async fn metrics_handler(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let t = &state.telemetry;
    let (model_name, max_ctx, engine_state) = state
        .cfg
        .lock()
        .map(|c| (c.model_name.clone(), c.max_ctx, c.state.clone()))
        .unwrap_or_else(|_| ("unknown".into(), 0, "error".into()));
    let loaded = engine_state != "idle" && engine_state != "error";
    let vram_used = device_bytes() as u64;
    let ram_cold = t.ram_cold_bytes.load(Ordering::Relaxed);
    Json(serde_json::json!({
        "model_name": model_name,
        "state": engine_state,
        "uptime_s": t.start.elapsed().as_secs_f64(),
        "busy": t.busy.load(Ordering::Relaxed),
        "requests_served": t.requests_served.load(Ordering::Relaxed),
        "gdp_rollbacks": t.gdp_rollbacks.load(Ordering::Relaxed),
        "ctx_used": if loaded { Some(t.ctx_used.load(Ordering::Relaxed)) } else { None },
        "max_ctx": max_ctx,
        "prefill_tok_s": if t.has_prefill.load(Ordering::Relaxed) { Some(f64::from_bits(t.prefill_tok_s_bits.load(Ordering::Relaxed))) } else { None },
        "decode_tok_s": if t.has_decode.load(Ordering::Relaxed) { Some(f64::from_bits(t.decode_tok_s_bits.load(Ordering::Relaxed))) } else { None },
        "hot_hit_pct": if t.has_hit.load(Ordering::Relaxed) { Some(f64::from_bits(t.hot_hit_pct_bits.load(Ordering::Relaxed))) } else { None },
        "cpu_zero_skip_pct": if t.has_zero_skip.load(Ordering::Relaxed) { Some(f64::from_bits(t.cpu_zero_skip_pct_bits.load(Ordering::Relaxed))) } else { None },
        "vram_bytes": if loaded || vram_used > 0 { Some(vram_used) } else { None },
        "vram_total_bytes": t.vram_total_bytes,
        "ram_cold_bytes": if loaded || ram_cold > 0 { Some(ram_cold) } else { None },
        "process_faults": if t.has_faults.load(Ordering::Relaxed) { Some(t.last_faults.load(Ordering::Relaxed)) } else { None },
        "virtual_lock": t.virtual_lock,
    }))
}

async fn models_handler(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let model_name = state
        .cfg
        .lock()
        .map(|c| c.model_name.clone())
        .unwrap_or_else(|_| "unknown".into());
    Json(serde_json::json!({
        "object": "list",
        "data": [{
            "id": model_name,
            "object": "model",
            "created": unix_ts(),
            "owned_by": "nemochonk-engine",
        }]
    }))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StreamState {
    Normal,
    InThink,
    InTool,
}

/// Splits Tekken v15 `[THINK]...[/THINK]` and `[TOOL_CALLS]...` token streams
/// so clients receive pure text/JSON in `content`, reasoning in `reasoning_content`,
/// and never see literal `[THINK]`, `[/THINK]`, or `[TOOL_CALLS]` tags.
pub struct StreamSplitter {
    state: StreamState,
    tools_active: bool,
    trim_leading_ws: bool,
    think_ids: Vec<u32>,
    think_emitted: usize,
    content_ids: Vec<u32>,
    content_emitted: usize,
    tool_ids: Vec<u32>,
}

impl StreamSplitter {
    pub fn new(tools_active: bool) -> Self {
        Self {
            state: StreamState::Normal,
            tools_active,
            trim_leading_ws: false,
            think_ids: Vec::new(),
            think_emitted: 0,
            content_ids: Vec::new(),
            content_emitted: 0,
            tool_ids: Vec::new(),
        }
    }

    pub fn in_tool(&self) -> bool {
        self.state == StreamState::InTool
    }

    pub fn push_token(&mut self, id: u32, tok: &TekkenTokenizer) -> (String, String) {
        if id == THINK_ID {
            self.state = StreamState::InThink;
            return (String::new(), String::new());
        }
        if id == END_THINK_ID {
            if self.state == StreamState::InThink {
                self.state = StreamState::Normal;
                self.trim_leading_ws = true;
            }
            return (String::new(), String::new());
        }
        if self.tools_active && id == TOOL_CALLS_ID {
            self.state = StreamState::InTool;
            self.tool_ids.push(id);
            return (String::new(), String::new());
        }
        match self.state {
            StreamState::InThink => {
                self.think_ids.push(id);
                let delta = utf8_stream_delta(tok, &self.think_ids, &mut self.think_emitted);
                (delta, String::new())
            }
            StreamState::Normal => {
                self.content_ids.push(id);
                let mut delta =
                    utf8_stream_delta(tok, &self.content_ids, &mut self.content_emitted);
                if self.trim_leading_ws && !delta.is_empty() {
                    let trimmed = delta.trim_start();
                    if trimmed.is_empty() {
                        return (String::new(), String::new());
                    }
                    delta = trimmed.to_string();
                    self.trim_leading_ws = false;
                }
                (String::new(), delta)
            }
            StreamState::InTool => {
                self.tool_ids.push(id);
                (String::new(), String::new())
            }
        }
    }

    pub fn flush_remaining(&mut self, tok: &TekkenTokenizer) -> (String, String) {
        let mut r_rem = String::new();
        let full_r = tok.decode(&self.think_ids).unwrap_or_default();
        if self.think_emitted < full_r.len() && full_r.is_char_boundary(self.think_emitted) {
            r_rem = full_r[self.think_emitted..].to_string();
            self.think_emitted = full_r.len();
        }
        let mut c_rem = String::new();
        let full_c = tok.decode(&self.content_ids).unwrap_or_default();
        if self.content_emitted < full_c.len() && full_c.is_char_boundary(self.content_emitted) {
            let slice = &full_c[self.content_emitted..];
            c_rem = if self.trim_leading_ws {
                slice.trim_start().to_string()
            } else {
                slice.to_string()
            };
            self.content_emitted = full_c.len();
        }
        (r_rem, c_rem)
    }

    // A native marker followed by undecodable arguments is not an ordinary answer.
    fn validate_stop(&self, calls: &[OpenAIToolCall]) -> Result<(), EngineError> {
        if !self.tool_ids.is_empty() && calls.is_empty() {
            return Err(EngineError::Invalid("Malformed native tool call".into()));
        }
        Ok(())
    }

    pub fn finalize(
        &self,
        tok: &TekkenTokenizer,
    ) -> (Option<String>, Option<String>, Vec<OpenAIToolCall>) {
        let think_raw = tok.decode(&self.think_ids).unwrap_or_default();
        let content_raw = tok.decode(&self.content_ids).unwrap_or_default();
        let tool_raw = tok.decode(&self.tool_ids).unwrap_or_default();
        let (fallback_r, fallback_c, mut calls) =
            split_think_and_tools(&content_raw, self.tools_active);
        if !tool_raw.is_empty() && self.tools_active {
            let (_, parsed_calls) = parse_tool_calls(&tool_raw);
            calls.extend(parsed_calls);
        }
        let mut reasoning = think_raw.trim().to_string();
        if let Some(fr) = fallback_r {
            if !fr.is_empty() {
                if !reasoning.is_empty() {
                    reasoning.push('\n');
                }
                reasoning.push_str(&fr);
            }
        }
        let reasoning_opt = if reasoning.is_empty() {
            None
        } else {
            Some(reasoning)
        };
        let content_clean = fallback_c.unwrap_or_default().trim().to_string();
        let content_opt = if !calls.is_empty() && content_clean.is_empty() {
            None
        } else {
            Some(content_clean)
        };
        (reasoning_opt, content_opt, calls)
    }
}

/// String-level fallback splitter in case a client/model emits literal `[THINK]...[/THINK]` tags.
pub fn split_think_and_tools(
    raw: &str,
    tools_active: bool,
) -> (Option<String>, Option<String>, Vec<OpenAIToolCall>) {
    let mut reasoning_parts = Vec::new();
    let mut remainder = raw;
    while let Some(start) = remainder.find("[THINK]") {
        let after = &remainder[start + "[THINK]".len()..];
        if let Some(end) = after.find("[/THINK]") {
            let r = after[..end].trim();
            if !r.is_empty() {
                reasoning_parts.push(r.to_string());
            }
            remainder = &after[end + "[/THINK]".len()..];
        } else {
            let r = after.trim();
            if !r.is_empty() {
                reasoning_parts.push(r.to_string());
            }
            remainder = "";
            break;
        }
    }
    let reasoning_opt = if reasoning_parts.is_empty() {
        None
    } else {
        Some(reasoning_parts.join("\n"))
    };
    let clean = remainder.replace("[/THINK]", "").trim_start().to_string();
    let (content_opt, calls) = if tools_active {
        parse_tool_calls(&clean)
    } else {
        (Some(clean), Vec::new())
    };
    (reasoning_opt, content_opt, calls)
}

// Direct generation appends an empty THINK span which is absent from
// assistant history. Save the last completed block before that suffix.
// Never label a later GDP state with an earlier token offset.
fn checkpoint_boundary(prompt: &[u32], pos: usize, next_width: usize) -> bool {
    let end = if prompt.ends_with(&[THINK_ID, END_THINK_ID]) {
        prompt.len() - 2
    } else {
        prompt.len()
    };
    pos >= 16 && pos <= end && (pos == end || next_width > end - pos)
}

#[test]
fn direct_checkpoint_excludes_transient_suffix() {
    let mut ids = vec![INST_ID; 5737];
    ids.extend([THINK_ID, END_THINK_ID]);
    assert!(checkpoint_boundary(&ids, 5728, 11));
    assert!(!checkpoint_boundary(&ids, 4096, 1632));
    assert!(!checkpoint_boundary(&ids, 5739, 0));
    assert!(checkpoint_boundary(&ids[..5737], 5737, 0));
}

// The last token must be evaluated to recover logits.
fn longest_checkpoint<T>(ckpts: &[(Vec<u32>, T)], prompt: &[u32]) -> Option<(usize, usize)> {
    ckpts
        .iter()
        .enumerate()
        .filter(|(_, (ids, _))| ids.len() < prompt.len() && prompt.starts_with(ids))
        .map(|(i, (ids, _))| (i, ids.len()))
        .max_by_key(|&(_, n)| n)
}

#[allow(clippy::too_many_arguments)]
fn generate_blocking(
    model: &mut LoadedModel,
    tok: &TekkenTokenizer,
    prompt_ids: &[u32],
    chat_cfg: &ChatConfig,
    tools_active: bool,
    seed: Option<u64>,
    telemetry: &LiveTelemetry,
    ckpts: &mut Vec<(Vec<u32>, GdpCheckpoint)>,
    stream_tx: Option<&mpsc::UnboundedSender<Result<Event, Infallible>>>,
    req_id: &str,
    model_name: &str,
) -> Result<
    (
        Option<String>,
        Option<String>,
        Vec<OpenAIToolCall>,
        usize,
        &'static str,
        Option<f64>,
        Option<f64>,
        usize,
    ),
    EngineError,
> {
    telemetry.cancel_flag.store(false, Ordering::Release);
    let f0 = faults();
    let t_pre = Instant::now();

    let best_match = longest_checkpoint(ckpts, prompt_ids);
    let mut pos = 0usize;
    if let Some((idx, plen)) = best_match {
        model.restore_gdp(&ckpts[idx].1)?;
        pos = plen;
        telemetry.gdp_rollbacks.fetch_add(1, Ordering::Relaxed);
    } else {
        model.reset_state()?;
    }

    let mut greedy = 0u32;
    // Only the recurrent state is snapshotted. KV lives in one mutable arena.
    let cached_tokens = pos;
    ckpts.retain(|(ids, _)| ids.len() <= pos && prompt_ids.starts_with(ids));
    let remaining = &prompt_ids[pos..];
    let mut pre_done = 0usize;
    let pre_total = remaining.len();
    let mut rem_slice = remaining;
    while !rem_slice.is_empty() {
        if telemetry.cancel_flag.load(Ordering::Acquire)
            || stream_tx.is_some_and(|tx| tx.is_closed())
        {
            return Ok((
                None,
                Some(String::new()),
                Vec::new(),
                0,
                "stop",
                None,
                None,
                cached_tokens,
            ));
        }
        let (top, step_len) = crate::prefill_step(model, rem_slice, pos, chat_cfg.use_graph)?;
        greedy = top;
        pos += step_len;
        pre_done += step_len;
        rem_slice = &rem_slice[step_len..];
        let next_width = crate::prefill_width(
            rem_slice.len(), chat_cfg.use_graph, model.has_window(), model.has_pair_window(),
        );
        if checkpoint_boundary(prompt_ids, pos, next_width) {
            if let Ok(snap) = model.snapshot_gdp(pos) {
                if ckpts.len() >= 4 {
                    ckpts.remove(0);
                }
                ckpts.push((prompt_ids[..pos].to_vec(), snap));
            }
        }
        if let Some(tx) = stream_tx {
            if pre_total >= 64 && (pre_done % 32 == 0 || pre_done == pre_total) {
                let el = t_pre.elapsed().as_secs_f64().max(1e-3);
                let tps = pre_done as f64 / el;
                let eta_s = (pre_total - pre_done) as f64 / tps.max(1e-3);
                let ev = serde_json::json!({
                    "id":req_id, "object":"chat.completion.chunk", "created":unix_ts(),
                    "model":model_name, "choices":[],
                    "prefill": { "done": pre_done, "total": pre_total, "tok_s": tps, "eta_s": eta_s }
                });
                let _ = tx.send(Ok(Event::default().data(ev.to_string())));
            }
        }
    }
    let pre_s = t_pre.elapsed().as_secs_f64().max(1e-6);
    let pre_tps_opt = if pre_total > 0 {
        let v = pre_total as f64 / pre_s;
        telemetry
            .prefill_tok_s_bits
            .store(v.to_bits(), Ordering::Relaxed);
        telemetry.has_prefill.store(true, Ordering::Relaxed);
        Some(v)
    } else {
        None
    };
    telemetry.ctx_used.store(pos, Ordering::Relaxed);

    let mut rng = match seed {
        Some(s) => Rng::from_seed(s),
        None => Rng::from_clock(),
    };
    let mut recent = prompt_ids.to_vec();
    let mut logits = vec![0.0f32; tok.vocab_size()];
    let mut probs = Vec::with_capacity(256);
    let mut next = sample_next(
        model,
        chat_cfg,
        &recent,
        greedy,
        &mut rng,
        &mut logits,
        &mut probs,
    )?;

    let t_dec = Instant::now();
    let limit = chat_cfg.max_new.min(model.max_ctx.saturating_sub(pos + 1));
    let mut gen_ids = Vec::with_capacity(limit.min(4096));
    let mut splitter = StreamSplitter::new(tools_active);
    let created = unix_ts();
    let mut sent = 0;
    let mut emit_calls = |calls: &[OpenAIToolCall]| {
        let Some(tx) = stream_tx else { return };
        for (index, call) in calls.iter().enumerate().skip(sent) {
            for part in call_deltas(index, call) {
                let event = serde_json::json!({"id":req_id,"object":"chat.completion.chunk","created":created,
                    "model":model_name,"choices":[{"index":0,"delta":{"tool_calls":[part]},"finish_reason":null}]});
                let _ = tx.send(Ok(Event::default().data(event.to_string())));
            }
            sent += 1;
        }
    };
    let mut finish_reason: &'static str = "length";

    for _ in 0..limit {
        if telemetry.cancel_flag.load(Ordering::Acquire)
            || stream_tx.is_some_and(|tx| tx.is_closed())
        {
            finish_reason = "stop";
            break;
        }
        if next == EOS_ID {
            finish_reason = "stop";
            break;
        }
        if chat_cfg.block_tools && next == TOOL_CALLS {
            finish_reason = "stop";
            break;
        }
        gen_ids.push(next);
        recent.push(next);
        let (r_delta, c_delta) = splitter.push_token(next, tok);
        if stream_tx.is_some()
            && splitter.in_tool()
            && tok.decode(&[next]).is_ok_and(|s| s.contains(['}', ']']))
        {
            // Release each validated call immediately, even while later calls are generated.
            let raw = tok.decode(&splitter.tool_ids).unwrap_or_default();
            emit_calls(&parse_tool_calls(&raw).1);
        }
        if let Some(tx) = stream_tx {
            if !r_delta.is_empty() {
                let chunk = serde_json::json!({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "delta": { "reasoning_content": r_delta },
                        "finish_reason": serde_json::Value::Null,
                    }]
                });
                let _ = tx.send(Ok(Event::default().data(chunk.to_string())));
            }
            if !c_delta.is_empty() {
                let chunk = serde_json::json!({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "delta": { "content": c_delta },
                        "finish_reason": serde_json::Value::Null,
                    }]
                });
                let _ = tx.send(Ok(Event::default().data(chunk.to_string())));
            }
        }
        let g = if chat_cfg.use_graph {
            model.step_token_graph(next, pos, true)?
        } else {
            model.step_token(next, pos, true)?
        };
        pos += 1;
        next = sample_next(
            model,
            chat_cfg,
            &recent,
            g,
            &mut rng,
            &mut logits,
            &mut probs,
        )?;
    }

    let dec_s = t_dec.elapsed().as_secs_f64().max(1e-6);
    let dec_tps_opt = if !gen_ids.is_empty() {
        let v = gen_ids.len() as f64 / dec_s;
        telemetry
            .decode_tok_s_bits
            .store(v.to_bits(), Ordering::Relaxed);
        telemetry.has_decode.store(true, Ordering::Relaxed);
        Some(v)
    } else {
        None
    };
    if model.zipf.total_hot + model.zipf.total_cold > 0 {
        telemetry
            .hot_hit_pct_bits
            .store(model.zipf.hit_rate_pct().to_bits(), Ordering::Relaxed);
        telemetry.has_hit.store(true, Ordering::Relaxed);
    }
    if model.cpu_pool.total_neurons.load(Ordering::Relaxed) > 0 {
        telemetry
            .cpu_zero_skip_pct_bits
            .store(model.cpu_sparsity_pct().to_bits(), Ordering::Relaxed);
        telemetry.has_zero_skip.store(true, Ordering::Relaxed);
    }
    telemetry.ctx_used.store(pos, Ordering::Relaxed);
    telemetry
        .last_faults
        .store(faults().wrapping_sub(f0) as u64, Ordering::Relaxed);
    telemetry.has_faults.store(true, Ordering::Relaxed);

    let (r_rem, c_rem) = splitter.flush_remaining(tok);
    let (reasoning_opt, content_opt, tool_calls) = splitter.finalize(tok);
    if finish_reason == "stop" && !telemetry.cancel_flag.load(Ordering::Acquire) {
        if let Err(err) = splitter.validate_stop(&tool_calls) {
            if let Some(tx) = stream_tx {
                let error = serde_json::json!({"error":{
                    "message":err.to_string(),"type":"invalid_tool_call"
                }});
                let _ = tx.send(Ok(Event::default().data(error.to_string())));
                let _ = tx.send(Ok(Event::default().data("[DONE]")));
            }
            return Err(err);
        }
    }
    if !tool_calls.is_empty() {
        finish_reason = "tool_calls";
    }

    if let Some(tx) = stream_tx {
        if !r_rem.is_empty() {
            let chunk = serde_json::json!({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "delta": { "reasoning_content": r_rem },
                    "finish_reason": serde_json::Value::Null,
                }]
            });
            let _ = tx.send(Ok(Event::default().data(chunk.to_string())));
        }
        if !c_rem.is_empty() && !splitter.in_tool() {
            let chunk = serde_json::json!({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "delta": { "content": c_rem },
                    "finish_reason": serde_json::Value::Null,
                }]
            });
            let _ = tx.send(Ok(Event::default().data(chunk.to_string())));
        }
        emit_calls(&tool_calls);
        let end_chunk = serde_json::json!({
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": finish_reason,
            }],
            "usage": {
                "prompt_tokens": prompt_ids.len(),
                "prompt_tokens_details":{"cached_tokens":cached_tokens},
                "completion_tokens": gen_ids.len(),
                "total_tokens": prompt_ids.len() + gen_ids.len(),
            }
        });
        let _ = tx.send(Ok(Event::default().data(end_chunk.to_string())));
        let _ = tx.send(Ok(Event::default().data("[DONE]")));
    }
    Ok((
        reasoning_opt,
        content_opt,
        tool_calls,
        gen_ids.len(),
        finish_reason,
        pre_tps_opt,
        dec_tps_opt,
        cached_tokens,
    ))
}

async fn chat_completions_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    let snap = match state.cfg.lock() {
        Ok(c) => c.clone(),
        Err(_) => {
            return json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "config lock",
            )
        }
    };
    if snap.state == "idle" {
        return json_err(
            StatusCode::SERVICE_UNAVAILABLE,
            "model_not_loaded",
            "No model loaded. Use the Control Center or POST /api/load first.",
        );
    }
    if let Err(e) = validate_request(&req, snap.max_ctx) {
        return bad_req(e);
    }
    let (default_direct, default_effort) =
        thinking_mode_to_tekken(&snap.thinking_mode).unwrap_or((false, Effort::High));
    let (direct, effort) = if let Some(ref tm) = req.thinking_mode {
        match thinking_mode_to_tekken(tm) {
            Ok(pair) => pair,
            Err(e) => return bad_req(e),
        }
    } else if let Some(ref re) = req.reasoning_effort {
        match re.parse::<Effort>() {
            Ok(e) => (req.direct.unwrap_or(false), e),
            Err(err) => return bad_req(err.to_string()),
        }
    } else {
        (req.direct.unwrap_or(default_direct), default_effort)
    };
    let req_block_tools = req.block_tools.unwrap_or(snap.block_tools);
    let tools_active = should_enable_tools(
        req.tools.as_ref(),
        req.tool_choice.as_ref(),
        req_block_tools,
    );
    let tools_payload = if tools_active {
        req.tools.clone()
    } else {
        None
    };
    // Default max_tokens = None runs cleanly until EOS or max_ctx boundary.
    let max_new = req.max_tokens.or(snap.max_tokens).unwrap_or(snap.max_ctx);
    let chat_cfg = ChatConfig {
        metrics: false,
        block_tools: if tools_active { false } else { req_block_tools },
        think_budget: None,
        show_think: false,
        temp: req.temperature.unwrap_or(snap.temp),
        top_p: req.top_p.unwrap_or(snap.top_p),
        repeat_penalty: req.repeat_penalty.unwrap_or(snap.repeat_penalty),
        max_new,
        direct,
        effort,
        seed: req.seed,
        use_graph: state.use_graph,
    };
    let req_id = format!(
        "chatcmpl-{}",
        state
            .telemetry
            .requests_served
            .fetch_add(1, Ordering::Relaxed)
            + 1
    );
    let model_name = req.model.unwrap_or_else(|| snap.model_name.clone());

    if req.stream {
        let (tx, rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
        let cmd = EngineCmd::Complete {
            req_id,
            model_name,
            messages: req.messages,
            tools: tools_payload,
            chat_cfg,
            seed: req.seed,
            effort,
            direct,
            kind: JobKind::Stream(tx),
        };
        if state.job_tx.send(cmd).is_err() {
            return json_err(
                StatusCode::SERVICE_UNAVAILABLE,
                "server_error",
                "engine down",
            );
        }
        Sse::new(UnboundedReceiverStream::new(rx))
            .keep_alive(KeepAlive::default().interval(std::time::Duration::from_secs(2)))
            .into_response()
    } else {
        let (otx, orx) = oneshot::channel();
        let cmd = EngineCmd::Complete {
            req_id: req_id.clone(),
            model_name: model_name.clone(),
            messages: req.messages,
            tools: tools_payload,
            chat_cfg,
            seed: req.seed,
            effort,
            direct,
            kind: JobKind::Once(otx),
        };
        if state.job_tx.send(cmd).is_err() {
            return json_err(
                StatusCode::SERVICE_UNAVAILABLE,
                "server_error",
                "engine down",
            );
        }
        match orx.await {
            Ok(Ok(out)) => {
                let mut msg = serde_json::json!({
                    "role": "assistant",
                    "content": out.text,
                });
                if let Some(ref rc) = out.reasoning_content {
                    if !rc.is_empty() {
                        msg["reasoning_content"] = serde_json::Value::String(rc.clone());
                    }
                }
                if !out.tool_calls.is_empty() {
                    msg["tool_calls"] = serde_json::to_value(&out.tool_calls).unwrap_or_default();
                }
                Json(serde_json::json!({
                    "id": req_id,
                    "object": "chat.completion",
                    "created": unix_ts(),
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "message": msg,
                        "finish_reason": out.finish_reason,
                    }],
                    "usage": {
                        "prompt_tokens": out.prompt_tokens,
                        "prompt_tokens_details":{"cached_tokens":out.cached_tokens},
                        "completion_tokens": out.completion_tokens,
                        "total_tokens": out.prompt_tokens + out.completion_tokens,
                    }
                }))
                .into_response()
            }
            Ok(Err((code, e))) => json_err(code, "invalid_request_error", e),
            Err(_) => json_err(StatusCode::INTERNAL_SERVER_ERROR, "server_error", "dropped"),
        }
    }
}

pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/", get(index_handler))
        .route("/health", get(health_handler))
        .route("/api/system", get(api_system_handler))
        .route("/api/budget", get(api_budget_handler))
        .route("/api/models", get(api_models_handler))
        .route("/api/config", get(api_config_handler))
        .route("/api/save", post(api_save_handler))
        .route("/api/load", post(api_load_handler))
        .route("/api/unload", post(api_unload_handler))
        .route("/api/presets", get(api_presets_handler).post(api_presets_save_handler))
        .route("/api/presets/delete", post(api_presets_delete_handler))
        .route("/api/history", get(api_history_handler))
        .route("/api/history/clear", post(api_history_clear_handler))
        .route("/api/logs", get(api_logs_handler))
        .route("/api/metrics", get(metrics_handler))
        .route("/api/cancel", post(cancel_handler))
        .route("/v1/models", get(models_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .with_state(state)
}

pub fn run_server(
    initial_model: LoadedModel,
    tok: TekkenTokenizer,
    cfg: ServeConfig,
) -> Result<(), Box<dyn std::error::Error>> {
    let sys = query_system_info();
    let ram_cold = initial_model.weights.header.cold_bank_bytes() as u64;
    let max_ctx = initial_model.max_ctx;
    let use_graph = cfg.use_graph;
    let graph_segments = cfg.graph_segments.max(1);
    let addr: SocketAddr = format!("{}:{}", cfg.host, cfg.port).parse()?;
    let telemetry = Arc::new(LiveTelemetry {
        start: Instant::now(),
        vram_total_bytes: sys.vram_total_bytes,
        ram_cold_bytes: AtomicU64::new(ram_cold),
        virtual_lock: sys.virtual_lock_status.clone(),
        busy: AtomicBool::new(false),
        cancel_flag: AtomicBool::new(false),
        requests_served: AtomicU64::new(0),
        gdp_rollbacks: AtomicU64::new(0),
        ctx_used: AtomicUsize::new(0),
        has_prefill: AtomicBool::new(false),
        prefill_tok_s_bits: AtomicU64::new(0),
        has_decode: AtomicBool::new(false),
        decode_tok_s_bits: AtomicU64::new(0),
        has_hit: AtomicBool::new(false),
        hot_hit_pct_bits: AtomicU64::new(0),
        has_zero_skip: AtomicBool::new(false),
        cpu_zero_skip_pct_bits: AtomicU64::new(0),
        has_faults: AtomicBool::new(false),
        last_faults: AtomicU64::new(0),
    });
    let rcfg = RuntimeConfig {
        model_path: cfg.model_path.clone(),
        model_name: cfg.model_name.clone(),
        max_ctx,
        thinking_mode: cfg.thinking_mode.clone(),
        block_tools: cfg.block_tools,
        temp: cfg.temp,
        top_p: cfg.top_p,
        repeat_penalty: cfg.repeat_penalty,
        max_tokens: cfg.max_tokens,
        host: cfg.host.clone(),
        port: cfg.port,
        state: "ready".into(),
        last_error: None,
    };
    let logs = Mutex::new(VecDeque::with_capacity(MAX_LOGS));
    push_log(
        &logs,
        LogEntry {
            ts: unix_ts(),
            level: "INFO",
            endpoint: "startup",
            prompt_tok: 0,
            gen_tok: 0,
            prefill_tok_s: None,
            decode_tok_s: None,
            status: "ready".into(),
            message: format!("Loaded {} (max_ctx={max_ctx})", cfg.model_name),
        },
    );
    let (job_tx, job_rx) = std::sync::mpsc::channel::<EngineCmd>();
    let state = Arc::new(AppState {
        job_tx,
        cfg: Mutex::new(rcfg),
        logs,
        presets: Mutex::new(load_custom_presets(&presets_path())),
        history: Mutex::new(load_history(&history_path())),
        telemetry: Arc::clone(&telemetry),
        use_graph,
    });
    let state_worker = Arc::clone(&state);

    let http_thread = std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("tokio runtime");
        rt.block_on(async move {
            let app = build_router(state);
            let listener = tokio::net::TcpListener::bind(addr)
                .await
                .expect("bind serve port");
            println!("=== NemoChonk Control Console Ready ===");
            println!("  Control UI : http://{addr}/");
            println!("  OpenAI API : http://{addr}/v1");
            println!("  System API : http://{addr}/api/system");
            println!("  Budget API : http://{addr}/api/budget");
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    let _ = tokio::signal::ctrl_c().await;
                })
                .await;
        });
    });

    let mut model_opt: Option<LoadedModel> = Some(initial_model);
    let mut ckpts: Vec<(Vec<u32>, GdpCheckpoint)> = Vec::new();
    while let Ok(cmd) = job_rx.recv() {
        match cmd {
            EngineCmd::Unload { reply } => {
                ckpts.clear();
                model_opt = None;
                telemetry.ram_cold_bytes.store(0, Ordering::Relaxed);
                telemetry.ctx_used.store(0, Ordering::Relaxed);
                let _ = reply.send(Ok(()));
            }
            EngineCmd::Load {
                model_path,
                max_ctx,
                reply,
            } => {
                ckpts.clear();
                model_opt = None;
                telemetry.ram_cold_bytes.store(0, Ordering::Relaxed);
                let res = (|| -> Result<String, String> {
                    let mut m =
                        LoadedModel::load_prefill(Path::new(&model_path), max_ctx, use_graph)
                            .map_err(|e| e.to_string())?;
                    if use_graph {
                        m.capture_graphs(graph_segments)
                            .map_err(|e| e.to_string())?;
                        m.capture_prefill(graph_segments)
                            .map_err(|e| e.to_string())?;
                        let _ = m.enable_window();
                        m.stream.sync().map_err(|e| e.to_string())?;
                    }
                    let name = Path::new(&model_path)
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("unknown")
                        .to_string();
                    telemetry
                        .ram_cold_bytes
                        .store(m.weights.header.cold_bank_bytes() as u64, Ordering::Relaxed);
                    telemetry.ctx_used.store(0, Ordering::Relaxed);
                    model_opt = Some(m);
                    Ok(name)
                })();
                let _ = reply.send(res);
            }
            EngineCmd::Complete {
                req_id,
                model_name,
                messages,
                tools,
                chat_cfg,
                seed,
                effort,
                direct,
                kind,
            } => {
                let Some(ref mut model) = model_opt else {
                    match kind {
                        JobKind::Stream(tx) => {
                            let _ = tx.send(Ok(Event::default().data(
                                serde_json::json!({"error":{"message":"no model loaded"}})
                                    .to_string(),
                            )));
                            let _ = tx.send(Ok(Event::default().data("[DONE]")));
                        }
                        JobKind::Once(otx) => {
                            let _ = otx.send(Err((
                                StatusCode::SERVICE_UNAVAILABLE,
                                "no model loaded".into(),
                            )));
                        }
                    }
                    continue;
                };
                telemetry.busy.store(true, Ordering::Relaxed);
                if let Ok(mut c) = state_worker.cfg.lock() {
                    c.state = "busy".into();
                }
                let tools_active = tools.is_some();
                let prompt_res =
                    build_prompt_ids_with_tools(&tok, &messages, effort, direct, tools.as_ref())
                        .and_then(|p| {
                            if p.len() + 2 >= model.max_ctx {
                                Err("prompt exceeds max_ctx".into())
                            } else {
                                Ok(p)
                            }
                        });
                match (prompt_res, kind) {
                    (Ok(prompt_ids), JobKind::Stream(tx)) => {
                        let p_len = prompt_ids.len();
                        match generate_blocking(
                            model,
                            &tok,
                            &prompt_ids,
                            &chat_cfg,
                            tools_active,
                            seed,
                            &telemetry,
                            &mut ckpts,
                            Some(&tx),
                            &req_id,
                            &model_name,
                        ) {
                            Ok((_, _, _, c_len, finish, pre_tps, dec_tps, cached_tokens)) => {
                                let mode_lbl = if direct {
                                    "off".to_string()
                                } else {
                                    format!("{effort:?}").to_ascii_lowercase()
                                };
                                push_history(
                                    &state_worker.history,
                                    HistoryEntry {
                                        ts: unix_ts(),
                                        req_id: req_id.clone(),
                                        model_name: model_name.clone(),
                                        max_ctx: model.max_ctx,
                                        thinking_mode: mode_lbl,
                                        prompt_tok: p_len,
                                        gen_tok: c_len,
                                        cached_tokens,
                                        prefill_tok_s: pre_tps,
                                        decode_tok_s: dec_tps,
                                        hot_hit_pct: telemetry
                                            .has_hit
                                            .load(Ordering::Relaxed)
                                            .then(|| {
                                                f64::from_bits(
                                                    telemetry
                                                        .hot_hit_pct_bits
                                                        .load(Ordering::Relaxed),
                                                )
                                            }),
                                        cpu_zero_skip_pct: telemetry
                                            .has_zero_skip
                                            .load(Ordering::Relaxed)
                                            .then(|| {
                                                f64::from_bits(
                                                    telemetry
                                                        .cpu_zero_skip_pct_bits
                                                        .load(Ordering::Relaxed),
                                                )
                                            }),
                                        faults: telemetry
                                            .has_faults
                                            .load(Ordering::Relaxed)
                                            .then(|| {
                                                telemetry.last_faults.load(Ordering::Relaxed)
                                            }),
                                        finish_reason: finish.into(),
                                        stream: true,
                                    },
                                );
                                push_log(
                                    &state_worker.logs,
                                    LogEntry {
                                        ts: unix_ts(),
                                        level: "INFO",
                                        endpoint: "/v1/chat/completions (SSE)",
                                        prompt_tok: p_len,
                                        gen_tok: c_len,
                                        prefill_tok_s: pre_tps,
                                        decode_tok_s: dec_tps,
                                        status: finish.into(),
                                        message: format!("{req_id} ok"),
                                    },
                                );
                            }
                            Err(e) => {
                                push_log(
                                    &state_worker.logs,
                                    LogEntry {
                                        ts: unix_ts(),
                                        level: "ERROR",
                                        endpoint: "/v1/chat/completions (SSE)",
                                        prompt_tok: p_len,
                                        gen_tok: 0,
                                        prefill_tok_s: None,
                                        decode_tok_s: None,
                                        status: "error".into(),
                                        message: e.to_string(),
                                    },
                                );
                            }
                        }
                    }
                    (Err(e), JobKind::Stream(tx)) => {
                        let _ = tx.send(Ok(Event::default()
                            .data(serde_json::json!({"error":{"message": e}}).to_string())));
                        let _ = tx.send(Ok(Event::default().data("[DONE]")));
                    }
                    (Ok(prompt_ids), JobKind::Once(otx)) => {
                        let p_len = prompt_ids.len();
                        match generate_blocking(
                            model,
                            &tok,
                            &prompt_ids,
                            &chat_cfg,
                            tools_active,
                            seed,
                            &telemetry,
                            &mut ckpts,
                            None,
                            &req_id,
                            &model_name,
                        ) {
                            Ok((
                                reasoning_content,
                                text,
                                tool_calls,
                                c_len,
                                finish,
                                pre_tps,
                                dec_tps,
                                cached_tokens,
                            )) => {
                                let mode_lbl = if direct {
                                    "off".to_string()
                                } else {
                                    format!("{effort:?}").to_ascii_lowercase()
                                };
                                push_history(
                                    &state_worker.history,
                                    HistoryEntry {
                                        ts: unix_ts(),
                                        req_id: req_id.clone(),
                                        model_name: model_name.clone(),
                                        max_ctx: model.max_ctx,
                                        thinking_mode: mode_lbl,
                                        prompt_tok: p_len,
                                        gen_tok: c_len,
                                        cached_tokens,
                                        prefill_tok_s: pre_tps,
                                        decode_tok_s: dec_tps,
                                        hot_hit_pct: telemetry
                                            .has_hit
                                            .load(Ordering::Relaxed)
                                            .then(|| {
                                                f64::from_bits(
                                                    telemetry
                                                        .hot_hit_pct_bits
                                                        .load(Ordering::Relaxed),
                                                )
                                            }),
                                        cpu_zero_skip_pct: telemetry
                                            .has_zero_skip
                                            .load(Ordering::Relaxed)
                                            .then(|| {
                                                f64::from_bits(
                                                    telemetry
                                                        .cpu_zero_skip_pct_bits
                                                        .load(Ordering::Relaxed),
                                                )
                                            }),
                                        faults: telemetry
                                            .has_faults
                                            .load(Ordering::Relaxed)
                                            .then(|| {
                                                telemetry.last_faults.load(Ordering::Relaxed)
                                            }),
                                        finish_reason: finish.into(),
                                        stream: false,
                                    },
                                );
                                push_log(
                                    &state_worker.logs,
                                    LogEntry {
                                        ts: unix_ts(),
                                        level: "INFO",
                                        endpoint: "/v1/chat/completions",
                                        prompt_tok: p_len,
                                        gen_tok: c_len,
                                        prefill_tok_s: pre_tps,
                                        decode_tok_s: dec_tps,
                                        status: finish.into(),
                                        message: format!("{req_id} ok"),
                                    },
                                );
                                let _ = otx.send(Ok(CompletionOutcome {
                                    prompt_tokens: p_len,
                                    reasoning_content,
                                    text,
                                    tool_calls,
                                    cached_tokens,
                                    completion_tokens: c_len,
                                    finish_reason: finish,
                                }));
                            }
                            Err(e) => {
                                push_log(
                                    &state_worker.logs,
                                    LogEntry {
                                        ts: unix_ts(),
                                        level: "ERROR",
                                        endpoint: "/v1/chat/completions",
                                        prompt_tok: p_len,
                                        gen_tok: 0,
                                        prefill_tok_s: None,
                                        decode_tok_s: None,
                                        status: "error".into(),
                                        message: e.to_string(),
                                    },
                                );
                                let _ = otx
                                    .send(Err((StatusCode::INTERNAL_SERVER_ERROR, e.to_string())));
                            }
                        }
                    }
                    (Err(e), JobKind::Once(otx)) => {
                        let _ = otx.send(Err((StatusCode::BAD_REQUEST, e)));
                    }
                }
                telemetry.busy.store(false, Ordering::Relaxed);
                if let Ok(mut c) = state_worker.cfg.lock() {
                    if c.state == "busy" {
                        c.state = "ready".into();
                    }
                }
            }
        }
    }
    let _ = http_thread.join();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thinking_mode_maps_cleanly_to_tekken_v15() {
        assert!(matches!(
            thinking_mode_to_tekken("off"),
            Ok((true, Effort::Low))
        ));
        assert!(matches!(
            thinking_mode_to_tekken("low"),
            Ok((false, Effort::Low))
        ));
        assert!(matches!(
            thinking_mode_to_tekken("high"),
            Ok((false, Effort::High))
        ));
        assert!(matches!(
            thinking_mode_to_tekken("max"),
            Ok((false, Effort::Max))
        ));
        assert!(thinking_mode_to_tekken("bogus").is_err());
    }

    #[test]
    fn budget_calculator_scales_kv_exactly() {
        let h = NchonkHeader {
            magic: *b"NCHONK01",
            version: 2,
            cold_layout: 2,
            hot_per_layer: 157,
            cold_per_layer: 355,
            num_moe_layers: 28,
            num_experts: 512,
            num_entries: 0,
            routing_table_offset: 0,
            routing_table_bytes: 0,
            dir_offset: 0,
            dir_bytes: 0,
            data_offset: 0,
            total_bytes: 0,
            vram_weight_bytes: 17_459_229_964,
            ram_cold_bytes: 17_588_551_680,
            lm_head_is_q8: 0,
            reserved: [0; 5],
        };
        let b8 = compute_budget(
            &h,
            "m",
            8192,
            21_458_059_264,
            21_000_000_000,
            0,
            34_000_000_000,
            24_000_000_000,
        );
        let b256 = compute_budget(
            &h,
            "m",
            262144,
            21_458_059_264,
            21_000_000_000,
            0,
            34_000_000_000,
            24_000_000_000,
        );
        let b1m = compute_budget(
            &h,
            "m",
            1048576,
            21_458_059_264,
            21_000_000_000,
            0,
            34_000_000_000,
            24_000_000_000,
        );
        assert_eq!(
            b256.kv_and_dsa_vram_bytes - b8.kv_and_dsa_vram_bytes,
            (262144 - 8192) as u64 * KV_DSA_BYTES_PER_TOK
        );
        assert_eq!(
            b256.estimated_total_vram_bytes - b8.estimated_total_vram_bytes,
            (262144 - 8192) as u64 * CTX_BYTES_PER_TOK
        );
        assert_eq!(b8.hot_vram_bytes, 14_692_909_056);
        assert_eq!(b256.fit_status, "ok");
        assert_eq!(b8.recommended_max_ctx, 262144);
        assert_eq!(b1m.fit_status, "oom");
        let boom = compute_budget(
            &h,
            "m",
            131072,
            16_000_000_000,
            15_500_000_000,
            0,
            34_000_000_000,
            24_000_000_000,
        );
        assert_eq!(boom.fit_status, "oom");
    }

    #[test]
    fn validate_request_rejects_bad_inputs() {
        let empty = ChatCompletionRequest {
            model: None,
            messages: vec![],
            stream: false,
            temperature: None,
            top_p: None,
            max_tokens: None,
            seed: None,
            repeat_penalty: None,
            direct: None,
            block_tools: None,
            reasoning_effort: None,
            thinking_mode: None,
            stream_options: None,
            response_format: None,
            tools: None,
            tool_choice: None,
        };
        assert!(validate_request(&empty, 4096).is_err());
        let ok = ChatCompletionRequest {
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some(MessageContent::Text("hi".into())),
                tool_calls: None,
                tool_call_id: None,
                name: None,
                reasoning_content: None,
            }],
            tools: Some(
                serde_json::json!([{"type":"function","function":{"name":"get_weather","parameters":{}}}]),
            ),
            tool_choice: Some(serde_json::json!("auto")),
            max_tokens: None,
            ..empty
        };
        assert!(validate_request(&ok, 4096).is_ok());
    }

    #[test]
    fn tools_ignored_gracefully_when_blocked_or_none() {
        let tools = serde_json::json!([{"type":"function","function":{"name":"get_weather","parameters":{}}}]);
        assert!(should_enable_tools(Some(&tools), None, false));
        assert!(should_enable_tools(
            Some(&tools),
            Some(&serde_json::json!("auto")),
            false
        ));
        assert!(should_enable_tools(
            Some(&tools),
            Some(&serde_json::json!("required")),
            false
        ));
        assert!(!should_enable_tools(
            Some(&tools),
            Some(&serde_json::json!("none")),
            false
        ));
        assert!(!should_enable_tools(Some(&tools), None, true));
        assert!(!should_enable_tools(
            Some(&serde_json::json!([])),
            None,
            false
        ));
        assert!(!should_enable_tools(None, None, false));
    }

    #[test]
    fn cache_uses_longest_valid_checkpoint() {
        let c = vec![
            (vec![1, 2], ()),
            (vec![1, 2, 3], ()),
            (vec![1, 2, 4, 5], ()),
        ];
        assert_eq!(longest_checkpoint(&c, &[1, 2, 3, 7]), Some((1, 3)));
        assert_eq!(longest_checkpoint(&c, &[1, 2, 3]), Some((0, 2)));
        assert_eq!(longest_checkpoint(&c, &[2, 3, 4]), None);
    }

    #[test]
    fn tool_regressions() {
        let args = r#"{"file_path": "kalkulator.html", "offset": 270, "limit": 145}"#;
        for sep in ["[CALL_ID]", ""] {
            let raw = format!(
                "[TOOL_CALLS]read{sep}egcall_295214000[ARGS]{args}[TOOL_CALLS]write[ARGS][1,2]"
            );
            let (_, calls) = parse_tool_calls(&raw);
            assert_eq!(calls.len(), 2);
            assert_eq!(calls[0].function.name, "read");
            assert_eq!(calls[0].id, "egcall_295214000");
            assert_eq!(calls[0].function.arguments, args);
            assert_eq!(calls[1].function.arguments, "[1,2]");
        }
        let repeated = format!("[TOOL_CALLS]read[ARGS]egcall_295214000[ARGS]{args}");
        assert_eq!(parse_tool_calls(&repeated).1[0].function.arguments, args);
        for bad in [
            "bad name[ARGS]{}",
            "read[ARGS]{",
            "read[ARGS]{bad}",
            r#"{"name":"read","arguments":"bad"}"#,
        ] {
            assert!(parse_tool_calls(&format!("[TOOL_CALLS]{bad}")).1.is_empty());
        }
        let args = serde_json::json!({"data":"ą💡".repeat(900)}).to_string();
        let raw = format!("[TOOL_CALLS]write[ARGS]{args}");
        assert!(parse_tool_calls(&raw[..raw.len() - 1]).1.is_empty());
        let parts = call_deltas(0, &parse_tool_calls(&raw).1[0]);
        assert!(parts.len() > 2);
        assert_eq!(
            parts
                .iter()
                .map(|p| p["function"]["arguments"].as_str().unwrap())
                .collect::<String>(),
            args
        );
        assert!(parts[1].get("id").is_none());
    }

    #[test]
    fn rejects_bad_model_paths() {
        for raw in [
            "models/../bad.nchonk",
            "README.md",
            "models",
            "file.nchonk:bad.nchonk",
        ] {
            assert!(canonical_model(raw).is_err());
        }
    }

    #[test]
    fn parse_tool_calls_supports_v15_and_json_variants() {
        let (c1, tc1) =
            parse_tool_calls(r#"[TOOL_CALLS]get_weather[CALL_ID]abc123[ARGS]{"city":"Warsaw"}"#);
        assert_eq!(c1, None);
        assert_eq!(tc1.len(), 1);
        assert_eq!(tc1[0].id, "abc123");
        assert_eq!(tc1[0].function.name, "get_weather");
        assert_eq!(tc1[0].function.arguments, r#"{"city":"Warsaw"}"#);

        let (c2, tc2) =
            parse_tool_calls(r#"Checking...[TOOL_CALLS]get_weather[ARGS]{"city":"Gdansk"}"#);
        assert_eq!(c2.as_deref(), Some("Checking..."));
        assert_eq!(tc2.len(), 1);
        assert_eq!(tc2[0].function.name, "get_weather");
        assert_eq!(tc2[0].function.arguments, r#"{"city":"Gdansk"}"#);

        let (c3, tc3) = parse_tool_calls(
            r#"[TOOL_CALLS][{"name":"get_weather","arguments":{"city":"Krakow"},"id":"z9"}]"#,
        );
        assert_eq!(c3, None);
        assert_eq!(tc3.len(), 1);
        assert_eq!(tc3[0].id, "z9");
        assert_eq!(tc3[0].function.arguments, r#"{"city":"Krakow"}"#);

        let (c4, tc4) = parse_tool_calls("witaj!");
        assert_eq!(c4.as_deref(), Some("witaj!"));
        assert!(tc4.is_empty());

        let (_, tc5) = parse_tool_calls(
            r#"[TOOL_CALLS]function? No, need proper syntax?[TOOL_CALLS]get_weather[ARGS]{"city": "Warsaw"}"#,
        );
        assert_eq!(tc5.len(), 1);
        assert_eq!(tc5[0].function.name, "get_weather");
        assert_eq!(tc5[0].function.arguments, r#"{"city": "Warsaw"}"#);
    }

    #[test]
    fn content_parts_and_tool_role_deserialize() {
        let raw = r#"{
            "messages": [
                {"role":"user","content":[{"type":"text","text":"hel"},{"type":"text","text":"lo"}]},
                {"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]},
                {"role":"tool","tool_call_id":"c1","name":"f","content":"{\"ok\":true}"}
            ]
        }"#;
        let req: ChatCompletionRequest = serde_json::from_str(raw).expect("deserialize");
        assert_eq!(req.messages[0].text(), "hello");
        assert_eq!(req.messages[1].text(), "");
        assert_eq!(req.messages[1].tool_calls.as_ref().unwrap()[0].id, "c1");
        assert_eq!(req.messages[2].role, "tool");
        assert_eq!(req.messages[2].text(), "{\"ok\":true}");
    }

    #[test]
    fn tekken_v15_tool_prompt_and_result_history() {
        let p = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/tekken.json"));
        let tok = TekkenTokenizer::from_file(p).expect("load tekken");
        let tools = serde_json::json!([{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]);
        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: Some(MessageContent::Text("Weather in Warsaw?".into())),
                tool_calls: None,
                tool_call_id: None,
                name: None,
                reasoning_content: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: None,
                tool_calls: Some(vec![OpenAIToolCall {
                    id: "c1".into(),
                    kind: "function".into(),
                    function: OpenAIFunctionCall {
                        name: "get_weather".into(),
                        arguments: r#"{"city":"Warsaw"}"#.into(),
                    },
                }]),
                tool_call_id: None,
                name: None,
                reasoning_content: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: Some(MessageContent::Text(r#"{"temp_c":2}"#.into())),
                tool_calls: None,
                tool_call_id: Some("c1".into()),
                name: Some("get_weather".into()),
                reasoning_content: None,
            },
        ];
        let ids = build_prompt_ids_with_tools(&tok, &msgs, Effort::High, true, Some(&tools))
            .expect("build");
        assert_eq!(ids[0], BOS_ID);
        assert!(ids.contains(&AVAILABLE_TOOLS_ID));
        assert!(ids.contains(&END_AVAILABLE_TOOLS_ID));
        assert!(ids.contains(&TOOL_CALLS_ID));
        assert!(!ids.contains(&nemochonk_tokenizer::CALL_ID_ID));
        let start = ids.iter().position(|&id| id == TOOL_CALLS_ID).unwrap();
        let end = ids.iter().position(|&id| id == END_TOOL_RESULTS_ID).unwrap();
        let mut expected = vec![TOOL_CALLS_ID];
        expected.extend(tok.encode_literal_ids("get_weather").unwrap());
        expected.push(ARGS_ID);
        expected.extend(tok.encode_literal_ids(r#"{"city":"Warsaw"}"#).unwrap());
        expected.extend([EOS_ID, TOOL_RESULTS_ID]);
        expected.extend(tok.encode_literal_ids(r#"{"temp_c":2}"#).unwrap());
        expected.push(END_TOOL_RESULTS_ID);
        assert_eq!(&ids[start..=end], expected.as_slice());
        assert!(ids.contains(&ARGS_ID));
        assert!(ids.contains(&TOOL_RESULTS_ID));
        assert!(ids.contains(&END_TOOL_RESULTS_ID));
    }

    #[test]
    fn plan_followed_by_malformed_native_call_cannot_finish_as_stop() {
        let p = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/tekken.json"));
        let tok = TekkenTokenizer::from_file(p).expect("load tekken");
        let mut sp = StreamSplitter::new(true);
        for id in tok.encode_literal_ids("I will inspect the directory.").unwrap() {
            sp.push_token(id, &tok);
        }
        assert!(sp.validate_stop(&sp.finalize(&tok).2).is_ok());
        sp.push_token(TOOL_CALLS_ID, &tok);
        for id in tok.encode_literal_ids("glob").unwrap() {
            sp.push_token(id, &tok);
        }
        sp.push_token(ARGS_ID, &tok);
        for id in tok.encode_literal_ids(r#"{"pattern":"**/*""#).unwrap() {
            sp.push_token(id, &tok);
        }
        assert!(sp.validate_stop(&sp.finalize(&tok).2).is_err());
        for id in tok.encode_literal_ids("}").unwrap() {
            sp.push_token(id, &tok);
        }
        let calls = sp.finalize(&tok).2;
        assert_eq!(calls.len(), 1);
        assert!(sp.validate_stop(&calls).is_ok());
    }

    #[test]
    fn stream_splitter_isolates_think_and_json_content() {
        let p = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/tekken.json"));
        let tok = TekkenTokenizer::from_file(p).expect("load tekken");
        let mut seq = vec![THINK_ID];
        seq.extend(tok.encode_literal_ids("abc reasoning").unwrap());
        seq.push(END_THINK_ID);
        seq.extend(tok.encode_literal_ids("\n{\"ok\":true}").unwrap());

        let mut sp = StreamSplitter::new(true);
        let mut r_stream = String::new();
        let mut c_stream = String::new();
        for id in seq {
            let (r, c) = sp.push_token(id, &tok);
            r_stream.push_str(&r);
            c_stream.push_str(&c);
        }
        let (r_rem, c_rem) = sp.flush_remaining(&tok);
        r_stream.push_str(&r_rem);
        c_stream.push_str(&c_rem);

        assert_eq!(r_stream, "abc reasoning");
        assert!(!r_stream.contains("[THINK]") && !r_stream.contains("[/THINK]"));
        assert_eq!(c_stream, r#"{"ok":true}"#);
        let parsed: serde_json::Value = serde_json::from_str(&c_stream).expect("valid JSON");
        assert_eq!(parsed["ok"], true);

        let (fr, fc, calls) = sp.finalize(&tok);
        assert_eq!(fr.as_deref(), Some("abc reasoning"));
        assert_eq!(fc.as_deref(), Some(r#"{"ok":true}"#));
        assert!(calls.is_empty());
    }

    #[test]
    fn split_think_and_tools_handles_fallback_tags() {
        let (r, c, tc) =
            split_think_and_tools("[THINK]check safe[/THINK]\n{\"approved\":true}", true);
        assert_eq!(r.as_deref(), Some("check safe"));
        assert_eq!(c.as_deref(), Some("{\"approved\":true}"));
        assert!(tc.is_empty());
        let parsed: serde_json::Value =
            serde_json::from_str(c.unwrap().as_str()).expect("valid JSON");
        assert_eq!(parsed["approved"], true);

        let (r2, c2, tc2) = split_think_and_tools(
            "[THINK]plan[/THINK][TOOL_CALLS]ls[ARGS]{\"path\":\".\"}",
            true,
        );
        assert_eq!(r2.as_deref(), Some("plan"));
        assert_eq!(c2, None);
        assert_eq!(tc2.len(), 1);
        assert_eq!(tc2[0].function.name, "ls");
    }

    #[test]
    fn embedded_control_center_is_zero_slop() {
        for banned in [
            "7900",
            "17.59",
            "18.26",
            "21.46",
            "#0f172a",
            "#1e293b",
            "#38bdf8",
            "#06b6d4",
            "sandboxFrame",
            "chatList",
        ] {
            assert!(
                !INDEX_HTML.contains(banned),
                "found banned string in web/index.html: {banned}"
            );
        }
        assert!(INDEX_HTML.contains("/api/system"));
        assert!(INDEX_HTML.contains("/api/budget"));
        assert!(INDEX_HTML.contains("/api/config"));
        assert!(INDEX_HTML.contains("/api/metrics"));
        assert!(INDEX_HTML.contains("/api/logs"));
        assert!(INDEX_HTML.contains("#FF4D00") || INDEX_HTML.contains("#ff4d00"));
    }

    #[test]
    fn load_request_distinguishes_omitted_vs_null_max_tokens() {
        let omitted: LoadRequest = serde_json::from_str("{}").expect("omitted");
        assert_eq!(omitted.max_tokens, None);
        let cleared: LoadRequest = serde_json::from_str(r#"{"max_tokens":null}"#).expect("null");
        assert_eq!(cleared.max_tokens, Some(None));
        let set_val: LoadRequest = serde_json::from_str(r#"{"max_tokens":512}"#).expect("value");
        assert_eq!(set_val.max_tokens, Some(Some(512)));
    }

    #[test]
    fn saved_settings_roundtrip() {
        let path = std::env::temp_dir().join(format!(
            "nemochonk_serve_settings_test_{}.json",
            std::process::id()
        ));
        let cfg = RuntimeConfig {
            model_path: "models/nemochonk-nano-95b-fwht64.nchonk".into(),
            model_name: "nemochonk-nano-95b-fwht64".into(),
            max_ctx: 262_144,
            thinking_mode: "max".into(),
            block_tools: true,
            temp: 0.4,
            top_p: 0.9,
            repeat_penalty: 1.08,
            max_tokens: Some(4096),
            host: "127.0.0.1".into(),
            port: 8080,
            state: "ready".into(),
            last_error: None,
        };
        save_settings(&path, &cfg).expect("save settings");
        let loaded = load_saved_settings(&path).expect("load settings");
        let _ = std::fs::remove_file(&path);
        assert_eq!(loaded, SavedSettings::from_runtime(&cfg));
    }

    #[test]
    fn presets_and_history_roundtrip() {
        let p_path = std::env::temp_dir().join(format!(
            "nemochonk_presets_test_{}.json",
            std::process::id()
        ));
        let h_path = std::env::temp_dir().join(format!(
            "nemochonk_history_test_{}.json",
            std::process::id()
        ));
        let presets = vec![PresetEntry {
            name: "My Polish Coding".into(),
            builtin: false,
            max_ctx: Some(262_144),
            thinking_mode: "high".into(),
            block_tools: false,
            temp: 0.15,
            top_p: 0.92,
            repeat_penalty: 1.04,
            max_tokens: None,
        }];
        save_custom_presets(&p_path, &presets).expect("save presets");
        let loaded_p = load_custom_presets(&p_path);
        let _ = std::fs::remove_file(&p_path);
        assert_eq!(loaded_p, presets);

        let mut hist = VecDeque::new();
        hist.push_back(HistoryEntry {
            ts: 123,
            req_id: "chatcmpl-1".into(),
            model_name: "nemochonk".into(),
            max_ctx: 131_072,
            thinking_mode: "high".into(),
            prompt_tok: 40,
            gen_tok: 20,
            cached_tokens: 0,
            prefill_tok_s: Some(120.5),
            decode_tok_s: Some(58.3),
            hot_hit_pct: Some(81.2),
            cpu_zero_skip_pct: Some(79.4),
            faults: Some(0),
            finish_reason: "stop".into(),
            stream: true,
        });
        save_history(&h_path, &hist).expect("save history");
        let loaded_h = load_history(&h_path);
        let _ = std::fs::remove_file(&h_path);
        assert_eq!(loaded_h, hist);
    }
}
