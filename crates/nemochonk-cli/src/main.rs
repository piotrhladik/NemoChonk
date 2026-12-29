mod chat;
mod prefill_bench;
mod serve;
mod quality;
mod inspect;
mod doctor;
mod stage3c;
use nemochonk_engine::{
    elevate_current_thread_priority, ffi::init_device, pin_current_thread_to_cpu, EngineError,
    LoadedModel,
};
use nemochonk_tokenizer::{TekkenTokenizer, EOS_ID};
use std::fs;
use std::path::Path;
use std::time::Instant;

fn get_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn prefill_width(left: usize, graph: bool, window: bool, pair: bool) -> usize {
    if !graph {
        return left.min(1);
    }
    match left {
        4096.. if window && pair => 4096,
        2048.. if window => 2048,
        // A 1K+ tail otherwise takes 32 to 63 full chunk replays.
        1024.. if window && pair => left / 32 * 32,
        _ => left.min(32),
    }
}

/// Process one cancellable block of the uncached suffix.
fn prefill_step(
    model: &mut LoadedModel,
    ids: &[u32],
    pos: usize,
    graph: bool,
) -> Result<(u32, usize), EngineError> {
    let n = prefill_width(ids.len(), graph, model.has_window(), model.has_pair_window());
    let top = match n {
        0 => return Err(EngineError::Invalid("empty prefill step".into())),
        4096 => model.prefill_pair(&ids[..2048], &ids[2048..4096], pos)?,
        1024..=2048 => model.prefill_window(&ids[..n], pos)?,
        _ if graph => model.prefill_chunk(&ids[..n], pos)?,
        _ => model.step_token(ids[0], pos, false)?,
    };
    Ok((top, n))
}

#[test]
fn mixed_prefill_covers_uncached_suffix() {
    let mut left = 6179;
    for want in [4096, 2048, 32, 3] {
        let n = prefill_width(left, true, true, true);
        assert_eq!(n, want);
        left -= n;
    }
    assert_eq!(left, 0);
    assert_eq!(prefill_width(1643, true, true, true), 1632);
    assert_eq!(prefill_width(1643, true, true, false), 32);
    assert_eq!(prefill_width(512, true, true, true), 32);
    assert_eq!(prefill_width(4096, true, true, false), 2048);
    assert_eq!(prefill_width(4096, true, false, true), 32);
    assert_eq!(prefill_width(4096, false, true, true), 1);
}

fn run_prompt(
    model: &mut LoadedModel,
    tok: &TekkenTokenizer,
    prompt: &str,
    max_new: usize,
    track_stats: bool,
    show_top5: bool,
    use_graph: bool,
) -> Result<(String, Vec<u32>, Vec<f64>), EngineError> {
    model.reset_state()?;
    let ids = tok.encode(prompt, true);
    if show_top5 {
        println!("  [ids len={}] {:?}", ids.len(), ids);
    }
    let mut pos = 0usize;
    let mut next = 0u32;
    while pos < ids.len() {
        let (top, used) = prefill_step(model, &ids[pos..], pos, use_graph)?;
        next = top;
        pos += used;
    }
    if show_top5 {
        let top5 = model.topk_logits(5)?;
        print!("  [top-5 logits] ");
        for (id, val) in top5 {
            let piece = tok.decode_token_piece(id).unwrap_or_else(|_| "?".into());
            print!("{piece:?}({id}):{val:.2}  ");
        }
        println!();
    }

    let mut gen_ids = Vec::with_capacity(max_new);
    let mut lat_ms = Vec::with_capacity(max_new);
    let faults = stage3c::faults();
    for _ in 0..max_new {
        if next == EOS_ID {
            break;
        }
        gen_ids.push(next);
        let t0 = Instant::now();
        next = if use_graph {
            model.step_token_graph(next, pos, track_stats)?
        } else {
            model.step_token(next, pos, track_stats)?
        };
        lat_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        pos += 1;
    }
    model.decode_faults = stage3c::faults().wrapping_sub(faults);
    let text = tok.decode(&gen_ids).unwrap_or_default();
    Ok((text, gen_ids, lat_ms))
}

fn print_latency_stats(label: &str, mut lats: Vec<f64>) {
    if lats.is_empty() {
        return;
    }
    lats.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let min = lats[0];
    let mean = lats.iter().sum::<f64>() / lats.len() as f64;
    let med = (lats[lats.len() / 2] + lats[(lats.len() - 1) / 2]) * 0.5;
    let p95 = lats[(lats.len() * 95).div_ceil(100) - 1];
    println!(
        "  [{label}] n={} tok | min={min:.2} ms | med={med:.2} ms ({:.2} tok/s) | p95={p95:.2} ms | mean={mean:.2} ms ({:.2} tok/s)",
        lats.len(),
        1000.0 / med,
        1000.0 / mean
    );
}

fn needle_check(
    m: &LoadedModel,
    pos: usize,
    args: &[String],
) -> Result<(), Box<dyn std::error::Error>> {
    let path = format!("target/needle-{pos}.bin");
    if !args
        .iter()
        .any(|s| s == "--save-reference" || s == "--check-reference")
    {
        return Ok(());
    }
    let y = m.logits_d2h()?;
    if args.iter().any(|s| s == "--save-reference") {
        std::fs::write(
            path,
            y.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
        )?;
    } else {
        let bytes = std::fs::read(path)?;
        let x: Vec<_> = bytes
            .chunks_exact(4)
            .map(|p| f32::from_le_bytes(p.try_into().unwrap()))
            .collect();
        assert_eq!(x.len(), y.len());
        let dot = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(&l, &r)| l as f64 * r as f64)
                .sum::<f64>()
        };
        let cos = dot(&x, &y) / (dot(&x, &x) * dot(&y, &y)).sqrt();
        let top = |a: &[f32]| (0..a.len()).max_by(|&i, &j| a[i].total_cmp(&a[j])).unwrap();
        let err = x
            .iter()
            .zip(&y)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        println!(
            "[measured] needle n={pos} cosine={cos:.10} max_abs={err:e} top1={}/{} pass={}",
            top(&x),
            top(&y),
            cos >= 0.9999 && top(&x) == top(&y)
        );
        if !(cos >= 0.9999 && top(&x) == top(&y)) {
            return Err(format!("needle parity failed at {pos}").into());
        }
    }
    Ok(())
}

fn generation_limit(args: &[String], chat: bool) -> Result<usize, &'static str> {
    if !args.iter().any(|a| a == "--max-new") {
        return Ok(if chat { 4096 } else { 32 });
    }
    get_arg(args, "--max-new")
        .and_then(|s| s.parse().ok())
        .filter(|&n| n > 0)
        .ok_or("--max-new requires a positive integer")
}

#[test]
fn direct_and_native_share_chat_limit() {
    for mut args in [vec!["--chat".into()], vec!["--chat".into(), "--direct".into()]] {
        assert_eq!(generation_limit(&args, true), Ok(4096));
        args.push("--max-new".into());
        assert!(generation_limit(&args, true).is_err());
        args.push("512".into());
        assert_eq!(generation_limit(&args, true), Ok(512));
    }
    assert_eq!(generation_limit(&[], false), Ok(32));
}

fn resolve_tokenizer_path(model_path: &str, explicit: Option<String>) -> String {
    if let Some(p) = explicit {
        return p;
    }
    let mp = Path::new(model_path);
    let mut cands = Vec::new();
    if let Some(parent) = mp.parent() {
        cands.push(parent.join("tekken.json"));
    }
    cands.push(Path::new("models/tekken.json").to_path_buf());
    cands.push(Path::new("nemochonk_raw/tekken.json").to_path_buf());
    cands.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/tekken.json"));
    cands.push(Path::new(r"G:\nemochonk_raw\tekken.json").to_path_buf());
    for c in cands {
        if c.is_file() {
            return c.display().to_string();
        }
    }
    "models/tekken.json".to_string()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    nemochonk_engine::ffi::configure_rocm_env();
    let args: Vec<String> = std::env::args().collect();
    if args.len() == 1 || args.iter().any(|a| matches!(a.as_str(), "-h" | "--help")) {
        println!(
            "NemoChonk | local inference on gfx1100

  serve                      Start OpenAI-compatible API + embedded Web GUI (127.0.0.1:8080)
  --host IP --port N         Bind address for serve (default 127.0.0.1:8080)
  --chat                     Start a stateful v15 text session
  --reasoning-effort LEVEL   low, high (default), max
  --think                    Display generated reasoning
  --think-budget N           Close an open THINK block at N generated tokens
  --direct                   Add an empty THINK prefix (nonstandard)
  --seed N                   Reproducible nonzero u64 sampling seed
  --temp N --top-p N --repeat-penalty N --max-new N (chat default 4096)
  --model FILE --tokenizer FILE --max-ctx N --graph-segments N
  --no-batch                 Single-token prefill with graph decode
  --bench-prefill            Measure fixed prompt lengths and check greedy parity
  --debug-sync               Synchronous reference path
  --chat-smoke               Check two Polish turns and replay their history
  --quality-ab DIR           Compare original cold MXFP4 and loaded production weights
  --inspect                  Read pack header only [--vram-mib N --ram-mib N]
  doctor, --doctor           Check local hardware, runtime and model header
  --turn-metrics             Emit JSON per turn to stderr (no prompt or answer text)
  --block-tools              Exclude Tekken TOOL_CALLS control ID in text chat
  --needle-4k --ctx-sweep    Retrieval and synthetic context diagnostics

Interactive commands: /reset, /stats, /load FILE, /quit
For the hardware setup and diagnostic flags see README.md and docs/."
        );
        return Ok(());
    }
    for opt in [
        "--seed",
        "--reasoning-effort",
        "--quality-ab",
        "--model",
        "--tokenizer",
    ] {
        if args.iter().any(|s| s == opt) && get_arg(&args, opt).is_none_or(|v| v.starts_with("--"))
        {
            return Err(format!("missing value for {opt}").into());
        }
    }
    let model_path = get_arg(&args, "--model").unwrap_or_else(|| {
        let local = Path::new("models/nemochonk-nano-95b-fwht64.nchonk");
        if local.is_file() {
            local.display().to_string()
        } else {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../..")
                .join(local)
                .display()
                .to_string()
        }
    });
    if matches!(args[1].as_str(),"doctor"|"--doctor") {
        return doctor::run(Path::new(&model_path));
    }
    if args.iter().any(|a| a == "--inspect") {
        return inspect::run(Path::new(&model_path), &args);
    }
    let serve_mode =
        matches!(args[1].as_str(), "serve" | "--serve") || args.iter().any(|a| a == "--serve");
    let saved_serve = if serve_mode {
        serve::load_saved_settings(&serve::settings_path())
    } else {
        None
    };
    let explicit_model = args.iter().any(|a| a == "--model");
    let model_path = if !explicit_model {
        saved_serve
            .as_ref()
            .and_then(|s| s.model_path.as_deref())
            .filter(|p| Path::new(p).is_file())
            .map(ToOwned::to_owned)
            .unwrap_or(model_path)
    } else {
        model_path
    };
    let tok_path = resolve_tokenizer_path(&model_path, get_arg(&args, "--tokenizer"));
    let chat_mode = args.iter().any(|a| a == "--chat");
    let chat_smoke = args.iter().any(|a| a == "--chat-smoke");
    let effort = get_arg(&args, "--reasoning-effort")
        .as_deref()
        .unwrap_or("high")
        .parse()?;
    let seed = get_arg(&args, "--seed")
        .map(|s| s.parse::<u64>())
        .transpose()?;
    if seed == Some(0) {
        return Err("seed must be nonzero".into());
    }
    let direct = args.iter().any(|s| s == "--direct");
    let think_budget = get_arg(&args, "--think-budget")
        .map(|s| s.parse::<usize>())
        .transpose()?;
    if direct && args.iter().any(|s| s == "--think") {
        return Err("choose --direct or --think".into());
    }
    let explicit_max_ctx = args.iter().any(|a| a == "--max-ctx");
    let max_ctx: usize = get_arg(&args, "--max-ctx")
        .and_then(|s| s.parse().ok())
        .or_else(|| {
            if serve_mode && !explicit_max_ctx {
                saved_serve
                    .as_ref()
                    .and_then(|s| s.max_ctx)
                    .filter(|&n| (1024..=1_048_576).contains(&n))
            } else {
                None
            }
        })
        .unwrap_or(if chat_mode || chat_smoke || serve_mode {
            131072
        } else {
            4096
        });
    let max_new = generation_limit(&args, chat_mode || chat_smoke || serve_mode)?;
    let debug_sync = args.iter().any(|a| a == "--debug-sync");
    if args.iter().any(|a| a == "--think-budget")
        && think_budget.is_none_or(|n| direct || n == 0 || n.saturating_add(1) >= max_new)
    {
        return Err(
            "use a positive --think-budget leaving space for the answer, without --direct".into(),
        );
    }
    let graph_segments: usize = get_arg(&args, "--graph-segments")
        .and_then(|s| s.parse().ok())
        .unwrap_or(if debug_sync { 0 } else { 4 });
    let use_graph = !debug_sync && graph_segments > 0;

    let pinned = pin_current_thread_to_cpu(0);
    let elevated = elevate_current_thread_priority();
    let (gpu_name, total_mem, wall_clk) = init_device()?;
    println!("=== NemoChonk-Nano-95B Stage 3C Engine ===");
    println!(
        "GPU: {gpu_name} | VRAM={:.2} GiB | wallClk={wall_clk} kHz | Core0(pin={pinned}, prio={elevated}) | mode={}",
        total_mem as f64 / (1024.0 * 1024.0 * 1024.0),
        if use_graph { format!("Graph(N={graph_segments})+Async5C") } else { "debug-sync".into() }
    );

    let tok = TekkenTokenizer::from_file(Path::new(&tok_path))?;
    println!(
        "Tokenizer loaded: {} (vocab={})",
        tok_path,
        tok.vocab_size()
    );
    if args.iter().any(|a| a == "--save-reference")
        && (use_graph || args.iter().any(|a| a == "--check-reference"))
    {
        return Err("reference generation requires --debug-sync and no --check-reference".into());
    }
    let batch = use_graph
        && (chat_smoke || chat_mode || serve_mode || args.iter().any(|a|
            matches!(a.as_str(), "--needle-4k" | "--bench-prefill" | "--prompt")))
        && !args.iter().any(|a| a == "--no-batch" || a == "--dense-w2");
    let mut model = LoadedModel::load_prefill(Path::new(&model_path), max_ctx, batch)?;
    if let Some(root) = get_arg(&args, "--heldout-ppl") {
        return quality::run_heldout_ppl(&mut model, &tok, Path::new(&root)).map_err(Into::into);
    }
    if let Some(root) = get_arg(&args, "--quality-ab") {
        quality::run(&mut model, &tok, Path::new(&root))?;
        if let Some(out)=get_arg(&args,"--write-cptc-v3") {
            if !args.iter().any(|a|a=="--verify") || doctor::win::info().2<42_000_000_000 {
                return Err("v3 requires --verify and >=42 GB free on C:".into());
            }
            nemochonk_engine::pack3::write_verified(&model,Path::new(&model_path),Path::new(&out))?;
        }
        return Ok(());
    }
    if args.iter().any(|a| a == "--dense-w2") {
        model.set_fast_path(true, false)?;
    }
    if use_graph {
        let tg = Instant::now();
        model.capture_graphs(graph_segments)?;
        if batch {
            model.capture_prefill(graph_segments)?;
        }
        model.stream.sync()?;
        println!(
            "[graph] Captured {} segments ({} total MoE seqs) in {:.2} ms",
            model.graph_segs.len(),
            model.graph_segs.last().map(|x| x.2).unwrap_or(0),
            tg.elapsed().as_secs_f64() * 1e3
        );
    }

    if args.iter().any(|a| a == "--bench-prefill") {
        return prefill_bench::run(&mut model, &tok, batch).map_err(Into::into);
    }

    if batch && (serve_mode || model.has_pair_window()) {
        let enabled = model.enable_window()?;
        println!("[prefill] window={enabled} paired={}", enabled && model.has_pair_window());
    }
    if serve_mode {
        let host = get_arg(&args, "--host").unwrap_or_else(|| "127.0.0.1".into());
        let port: u16 = get_arg(&args, "--port")
            .and_then(|s| s.parse().ok())
            .unwrap_or(8080);
        let model_name = Path::new(&model_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("nemochonk-nano-95b")
            .to_string();
        let explicit_thinking = direct || args.iter().any(|a| a == "--reasoning-effort");
        let thinking_mode = if explicit_thinking {
            if direct {
                "off".to_string()
            } else {
                match effort {
                    nemochonk_tokenizer::Effort::Low => "low",
                    nemochonk_tokenizer::Effort::High => "high",
                    nemochonk_tokenizer::Effort::Max => "max",
                }
                .to_string()
            }
        } else {
            saved_serve
                .as_ref()
                .and_then(|s| s.thinking_mode.as_deref())
                .filter(|tm| serve::thinking_mode_to_tekken(tm).is_ok())
                .map(|tm| tm.trim().to_ascii_lowercase())
                .unwrap_or_else(|| "high".to_string())
        };
        let block_tools = if args.iter().any(|a| a == "--block-tools") {
            true
        } else {
            saved_serve
                .as_ref()
                .and_then(|s| s.block_tools)
                .unwrap_or(false)
        };
        let temp = saved_serve
            .as_ref()
            .and_then(|s| s.temp)
            .filter(|t| t.is_finite() && *t >= 0.0)
            .unwrap_or(0.2);
        let top_p = saved_serve
            .as_ref()
            .and_then(|s| s.top_p)
            .filter(|p| p.is_finite() && *p > 0.0 && *p <= 1.0)
            .unwrap_or(0.95);
        let repeat_penalty = saved_serve
            .as_ref()
            .and_then(|s| s.repeat_penalty)
            .filter(|rp| rp.is_finite() && *rp >= 1.0)
            .unwrap_or(1.05);
        let max_tokens = saved_serve
            .as_ref()
            .and_then(|s| s.max_tokens)
            .filter(|&mt| (1..=1_048_576).contains(&mt));
        if saved_serve.is_some() {
            println!(
                "[serve] Loaded saved settings from {} (max_ctx={max_ctx}, thinking={thinking_mode}, temp={temp})",
                serve::settings_path().display(),
            );
        }
        let scfg = serve::ServeConfig {
            host,
            port,
            model_path: model_path.clone(),
            model_name,
            graph_segments,
            block_tools,
            thinking_mode,
            temp,
            top_p,
            repeat_penalty,
            max_tokens,
            use_graph,
        };
        return serve::run_server(model, tok, scfg);
    }

    let full = args.iter().any(|a| a == "--stage3c");
    if full || args.iter().any(|a| a == "--profile-components") {
        stage3c::evaluate(&mut model, &tok, full)?;
    }
    if args.iter().any(|a| a == "--verify-graph-parity") {
        println!("\n=== [PARITY] debug-sync vs Graph(N={graph_segments}) greedy token IDs ===");
        let p = "The capital of France is";
        let (t_ref, ids_ref, l_ref) = run_prompt(&mut model, &tok, p, 16, false, false, false)?;
        let (t_grp, ids_grp, l_grp) = run_prompt(&mut model, &tok, p, 16, false, false, true)?;
        let match_ok = ids_ref == ids_grp;
        println!("  debug-sync : {ids_ref:?} -> {t_ref:?}");
        println!("  graph N={graph_segments}  : {ids_grp:?} -> {t_grp:?}");
        println!(
            "  PARITY     : {}",
            if match_ok {
                "PASS (100% EXACT TOKEN MATCH)"
            } else {
                "DIFF"
            }
        );
        print_latency_stats("PARITY debug-sync", l_ref);
        print_latency_stats(&format!("PARITY Graph N={graph_segments}"), l_grp);
    }

    if args.iter().any(|a| a == "--sanity") {
        println!("\n=== [SANITY] GREEDY (temp=0) DIAGNOSTIC PROMPTS ===");
        let prompts = [
            "The capital of France is",
            "Solve for x: 3x + 7 = 22. Step by step:",
            "Write a Rust function to compute the nth Fibonacci number:\n```rust\n",
        ];
        let mut all_lats = Vec::new();
        for p in prompts {
            println!("\nPrompt: {p:?}");
            let (out, _ids, lats) =
                run_prompt(&mut model, &tok, p, max_new, true, true, use_graph)?;
            println!("  Output: {out:?}");
            all_lats.extend(lats);
        }
        print_latency_stats("SANITY RAW decode", all_lats);
        println!(
            "  [Telemetry] hit_rate={:.2}% | real_ReLU2_sparsity={:.2}%",
            model.zipf.hit_rate_pct(),
            model.cpu_sparsity_pct()
        );
    }

    if let Some(n_tok_s) = get_arg(&args, "--bench-decode") {
        let n_tok: usize = n_tok_s.parse().unwrap_or(128);
        println!("\n=== [BENCH-DECODE] {n_tok} coherent tokens ===");
        let p = "Explain how Gated DeltaProduct linear attention works compared to sparse top-k attention:";
        let (_out, _ids, lats) = run_prompt(&mut model, &tok, p, n_tok, true, false, use_graph)?;
        print_latency_stats(
            &if use_graph {
                format!("Graph N={graph_segments}")
            } else {
                "debug-sync".into()
            },
            lats,
        );
        let mut cpt = model.zipf.cold_per_token.clone();
        cpt.sort();
        let avg_c = if cpt.is_empty() {
            0.0
        } else {
            (cpt.iter().sum::<usize>() as f64 / cpt.len() as f64) / 28.0
        };
        let p95_c = if cpt.is_empty() {
            0
        } else {
            cpt[((cpt.len() as f64 * 0.95).ceil() as usize).min(cpt.len() - 1)]
        };
        println!(
            "  [Bench Telemetry] hit_rate={:.2}% | avg_cold/layer={avg_c:.2}/10 | p95_cold/tok={p95_c}/280 | real_ReLU2_sparsity={:.2}%",
            model.zipf.hit_rate_pct(),
            model.cpu_sparsity_pct()
        );
    }

    if let Some(out_json) = get_arg(&args, "--profile-zipf") {
        println!("\n=== [PROFILE-ZIPF] Collecting activation histogram & sparsity ===");
        model.zipf = Default::default();
        model
            .cpu_pool
            .total_neurons
            .store(0, std::sync::atomic::Ordering::Relaxed);
        model
            .cpu_pool
            .zero_neurons
            .store(0, std::sync::atomic::Ordering::Relaxed);
        let prompts = [
            "Write a short story about an old clockmaker and his mysterious ledger. Include dialogue and a surprise ending.",
            "Napisz artykuł popularnonaukowy o tym, jak powstają chmury i dlaczego czasami pada grad. Zacznij od przykładu.",
            "Implement an iterator over a binary tree in Rust using an explicit stack and include tests.\n```rust\n",
            "A Python tutorial on parsing a CSV file and grouping sales by city, with a working example:\n```python\n",
            "Implement a thread safe queue using a mutex and a condition variable in modern C++.\n```cpp\n",
            "Show two independent proofs that the sum of the first n odd integers equals n squared. First proof:",
            "Write SQL queries to calculate monthly customer retention from a purchases table and explain each step.\n```sql\n",
            "An example JSON catalog describing six library books with titles, authors, years, and subjects:\n```json\n",
            "How do migrating birds navigate at night? Give a detailed answer with examples.",
            "Describe three practical problems encountered by engineers in the early railway age, using examples.",
            "Przygotuj trzydniowy plan zwiedzania Krakowa z opisami zabytków i przerwami na posiłki. Dzień pierwszy",
            "A bag contains five green balls and four red balls. Draw three without replacement. Derive the full probability distribution step by step.",
            "Explain how a compiler transforms a loop into machine code using an example and a diagram.",
            "Describe a controlled experiment for comparing the water absorption of different soils. Materials and methods:",
            "Write a dialogue in which a violin teacher explains rhythm to a beginner. Teacher:",
            "A detailed guide to debugging CSS layout with examples of grid and flexbox. Section one:",
        ];
        let mut all_lats = Vec::new();
        let start = Instant::now();
        for (i, p) in prompts.iter().enumerate() {
            let (out, ids, lats) = run_prompt(
                &mut model,
                &tok,
                &format!("[INST]{p}[/INST][THINK][/THINK]"),
                140,
                true,
                false,
                use_graph,
            )?;
            all_lats.extend(lats);
            println!("[P{}] n={} {:?} -> {:?}", i + 1, ids.len(), p, out);
            println!(
                "progress={}/2240 rate={:.2} tok/s",
                all_lats.len(),
                all_lats.len() as f64 / start.elapsed().as_secs_f64()
            );
        }
        if !(1800..=2400).contains(&all_lats.len())
            || model.zipf.total_hot + model.zipf.total_cold != (all_lats.len() * 280) as u64
        {
            return Err("invalid Zipf sample size".into());
        }
        print_latency_stats("ZIPF PROFILE RAW decode", all_lats);

        let mut cpt = model.zipf.cold_per_token.clone();
        cpt.sort();
        let mean_cold_per_l = if cpt.is_empty() {
            0.0
        } else {
            (cpt.iter().sum::<usize>() as f64 / cpt.len() as f64) / 28.0
        };
        let p95_cold_tok = if cpt.is_empty() {
            0
        } else {
            cpt[((cpt.len() as f64 * 0.95).ceil() as usize).min(cpt.len() - 1)]
        };
        let hit_rate = model.zipf.hit_rate_pct();
        let sp = model.cpu_sparsity_pct();
        println!(
            "  [Zipf Telemetry] hot_hit_rate={hit_rate:.2}% | avg_cold/layer={mean_cold_per_l:.2}/10 | p95_cold/tok={p95_cold_tok}/280 | real_ReLU2_sparsity={sp:.2}%"
        );
        let json = serde_json::to_string_pretty(&model.zipf.to_json_map())?;
        fs::write(&out_json, json)?;
        println!("  Saved activation counts to {out_json}");
    }

    if args.iter().any(|a| a == "--mtp-probe") {
        println!("\n=== [STAGE 3A v3] Graphed MTP K=1 Probe + Sub-Profile (Zero Extra RAM) ===");
        let mut mtp =
            nemochonk_engine::MtpDrafter::load(Path::new(&model_path), 2048, &model.stream)?;
        if args.iter().any(|a| a == "--mtp-frspec16k") {
            mtp.frspec_n = 16384;
        }
        if let Some(hot_bin) = get_arg(&args, "--mtp-hot-bin") {
            mtp.load_hot_experts_bin(Path::new(&hot_bin), &model.stream)?;
            println!(
                "  [MTP] Loaded {} hot MXFP4 MTP experts from {hot_bin}",
                mtp.hot_count_loaded
            );
        }
        mtp.capture_graphs(&model)?;
        println!(
            "  [MTP] Captured static hipGraphs | frspec_n={} | dense={:.2} MB | hot={}/512 | device_alloc={} ({:.3} GB)",
            mtp.frspec_n,
            mtp.vram_bytes as f64 / 1e6,
            mtp.hot_count_loaded,
            nemochonk_engine::ffi::device_bytes(),
            nemochonk_engine::ffi::device_bytes() as f64 / 1e9,
        );
        mtp.sub_profile(&model)?;
        let probe_prompts = [
            ("Rocks", "Write a detailed field guide to identifying five common rocks, including texture, colour and one distinguishing feature for each."),
            ("Lighthouse", "Napisz długi reportaż o pracy załogi latarni morskiej podczas sztormu. Dodaj dialogi i opis poranka po burzy."),
            ("TypeScript", "Build a complete TypeScript implementation of a least recently used cache with examples, unit tests and complexity analysis."),
            ("RustFib", "Write a Rust function to compute the nth Fibonacci number."),
        ];
        let mut tot_steps = 0usize;
        let mut tot_acc = [0usize; 3];
        let mut tot_draft_ms = 0.0f64;
        for (name, p) in probe_prompts {
            model.reset_state()?;
            mtp.reset(&model.stream)?;
            let ids = tok.encode(&format!("[INST]{p}[/INST][THINK][/THINK]"), true);
            let mut pos = 0usize;
            let mut next = 0u32;
            for &tid in &ids {
                next = model.step_token_graph(tid, pos, false)?;
                let _ = mtp.step_graph(&model, tid, true, pos, false)?;
                pos += 1;
            }
            let n_gen = 96usize;
            let mut target_toks = Vec::with_capacity(n_gen + 3);
            let mut draft_preds: Vec<[u32; 3]> = Vec::with_capacity(n_gen);
            let mut cur_tok = next;
            let mut p_draft_ms = 0.0f64;
            for _step in 0..n_gen {
                target_toks.push(cur_tok);
                let t0 = Instant::now();
                let d1 = mtp.step_graph(&model, cur_tok, true, pos, true)?;
                let d2 = mtp.step_graph(&model, d1, false, pos + 1, false)?;
                let d3 = mtp.step_graph(&model, d2, false, pos + 2, false)?;
                p_draft_ms += t0.elapsed().as_secs_f64() * 1e3;
                draft_preds.push([d1, d2, d3]);
                cur_tok = model.step_token_graph(cur_tok, pos, false)?;
                pos += 1;
            }
            target_toks.push(cur_tok);
            let extra1 = model.step_token_graph(cur_tok, pos, false)?;
            target_toks.push(extra1);
            let extra2 = model.step_token_graph(extra1, pos + 1, false)?;
            target_toks.push(extra2);

            let mut acc = [0usize; 3];
            for i in 0..n_gen {
                let d = draft_preds[i];
                if d[0] == target_toks[i + 1] {
                    acc[0] += 1;
                    if d[1] == target_toks[i + 2] {
                        acc[1] += 1;
                        if d[2] == target_toks[i + 3] {
                            acc[2] += 1;
                        }
                    }
                }
            }
            let m1 = 1.0 + acc[0] as f64 / n_gen as f64;
            let m2 = m1 + acc[1] as f64 / n_gen as f64;
            let m3 = m2 + acc[2] as f64 / n_gen as f64;
            let dms = p_draft_ms / (n_gen * 3) as f64;
            println!(
                "  [MTP {name:10}] n={n_gen} | draft/step={dms:.3}ms | P(d1)={:.1}% P(d12)={:.1}% P(d123)={:.1}% | mean_tok/step K1={m1:.3} K2={m2:.3} K3={m3:.3}",
                100.0 * acc[0] as f64 / n_gen as f64,
                100.0 * acc[1] as f64 / n_gen as f64,
                100.0 * acc[2] as f64 / n_gen as f64,
            );
            tot_steps += n_gen;
            for k in 0..3 {
                tot_acc[k] += acc[k];
            }
            tot_draft_ms += p_draft_ms;
        }
        let m1 = 1.0 + tot_acc[0] as f64 / tot_steps as f64;
        let m2 = m1 + tot_acc[1] as f64 / tot_steps as f64;
        let m3 = m2 + tot_acc[2] as f64 / tot_steps as f64;
        let dms = tot_draft_ms / (tot_steps * 3) as f64;
        let hit_pct = if mtp.hot_route_total > 0 {
            100.0 * mtp.hot_route_hits as f64 / mtp.hot_route_total as f64
        } else {
            0.0
        };
        let mut ranked: Vec<(usize, u64)> = mtp.route_counts.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1));
        let top96: Vec<usize> = ranked.iter().take(96).map(|x| x.0).collect();
        let top96_sum: u64 = ranked.iter().take(96).map(|x| x.1).sum();
        let tot_sum: u64 = mtp.route_counts.iter().sum();
        println!(
            "  [MTP ROUTING   ] hot_hit={hit_pct:.2}% | top96_coverage={:.2}% ({top96_sum}/{tot_sum})",
            if tot_sum > 0 { 100.0 * top96_sum as f64 / tot_sum as f64 } else { 0.0 }
        );
        if let Some(out_ids) = get_arg(&args, "--mtp-dump-top96") {
            fs::write(&out_ids, serde_json::to_string(&top96)?)?;
            println!("  [MTP ROUTING   ] saved top-96 expert IDs to {out_ids}");
        }
        println!(
            "  [MTP TOTAL     ] n={tot_steps} | draft/step={dms:.3}ms | K1={m1:.3} K2={m2:.3} K3={m3:.3} | gate(K3>=1.80 & draft/step<=1.50ms)={}",
            if m3 >= 1.80 && dms <= 1.50 { "GO" } else { "KILL" }
        );
    }

    if args.iter().any(|a| a == "--needle-4k") {
        println!("\n=== [REALITY CHECK] 4K Needle-in-a-Haystack (DSA Top-2048 Active!) ===");
        let doc1 = include_str!("../../../docs/architecture_verified.md");
        let doc2 = include_str!("../../../docs/kernels_math_verified.md");
        let needle = "\n\nCRITICAL ARCHIVE RECORD: The secret lighthouse vault code for sector Baltic-7 is 8492-KRONOS-37.\n\n";
        let mut haystack = String::new();
        let mut inserted = false;
        while tok.encode(&haystack, true).len() < 3950 {
            haystack.push_str(doc1);
            if !inserted && tok.encode(&haystack, true).len() >= 300 {
                haystack.push_str(needle);
                inserted = true;
            }
            if tok.encode(&haystack, true).len() >= 3950 {
                break;
            }
            haystack.push_str(doc2);
        }
        let prompt = format!(
            "[INST]{haystack}\n\nBased strictly on the document above, what is the exact secret lighthouse vault code for sector Baltic-7? Reply with the exact code only.[/INST][THINK][/THINK]"
        );
        let p_ids = tok.encode(&prompt, true);
        println!(
            "  [NEEDLE] prompt_tokens={} | needle_near_tok=~300 | device_bytes={}",
            p_ids.len(),
            nemochonk_engine::ffi::device_bytes()
        );
        model.reset_state()?;
        let t_pre = Instant::now();
        let mut pos = 0usize;
        let mut next = 0u32;
        let mut verification = std::time::Duration::ZERO;
        for chunk in p_ids.chunks(32) {
            next = model.prefill_chunk(chunk, pos)?;
            pos += chunk.len();
            if pos == 128 || pos == p_ids.len() {
                let verify = Instant::now();
                needle_check(&model, pos, &args)?;
                verification += verify.elapsed();
            }
            if pos % 512 == 0 {
                let el = t_pre.elapsed().as_secs_f64();
                let r = pos as f64 / el.max(1e-3);
                let rem = (p_ids.len() - pos) as f64 / r.max(1e-3);
                println!("  [NEEDLE prefill ETA] {pos}/{} ({:.1} tok/s) | elapsed={el:.1}s | rem={rem:.1}s", p_ids.len(), r);
            }
        }
        let pre_s = (t_pre.elapsed() - verification).as_secs_f64();
        let mut gen_ids = Vec::with_capacity(64);
        let mut lats = Vec::with_capacity(64);
        for _ in 0..64 {
            if next == EOS_ID {
                break;
            }
            gen_ids.push(next);
            if pos > p_ids.len() {
                needle_check(&model, pos, &args)?;
            }
            let t0 = Instant::now();
            next = model.step_token_graph(next, pos, false)?;
            lats.push(t0.elapsed().as_secs_f64() * 1e3);
            pos += 1;
        }
        let out = tok.decode(&gen_ids).unwrap_or_default();
        println!(
            "  [NEEDLE] prefill_s={pre_s:.2} ({:.2} tok/s) | contains_exact_code={}",
            p_ids.len() as f64 / pre_s.max(1e-3),
            out.contains("8492-KRONOS-37")
        );
        println!("  [NEEDLE] output_untruncated={out:?}");
        print_latency_stats("NEEDLE-4K decode", lats);
        if out != "8492-KRONOS-37" {
            return Err("needle exact match failed".into());
        }
    }

    if args.iter().any(|a| a == "--layer-bisect") {
        println!("\n=== [LAYER BISECT] L00..L43 r0 diff (debug vs graph=4 vs graph=8) ===");
        let p = "[INST]Write a Rust function to compute the nth Fibonacci number.[/INST][THINK][/THINK]";
        let p_ids = tok.encode(p, true);
        let active_l: Vec<usize> = (0..72)
            .filter(|l| {
                [1, 3, 69, 71].contains(l)
                    || [0, 2, 4, 11, 20, 29, 38, 47, 56, 63, 68, 70].contains(l)
                    || [
                        7, 9, 14, 16, 18, 23, 25, 27, 32, 34, 36, 41, 43, 45, 50, 52, 54, 59, 61,
                        66,
                    ]
                    .contains(l)
                    || [5, 12, 21, 30, 39, 48, 57, 64].contains(l)
            })
            .collect();
        model.bisect_buf = Some(nemochonk_engine::ffi::DeviceBuf::alloc(44 * 3072 * 4)?);
        let mut dumps: Vec<Vec<f32>> = Vec::new();
        let mut outputs = Vec::new();
        let mut traces = Vec::new();
        for (label, gseg) in [
            ("debug", 0usize),
            ("graph=4", 4),
            ("graph=8", 8),
            ("repeat", 8),
        ] {
            let mut ids = Vec::new();
            if gseg > 0 {
                model.capture_graphs(gseg)?;
            }
            model.reset_state()?;
            let mut pos = 0usize;
            let mut next = 0u32;
            for &tid in &p_ids {
                model.bisect_buf.as_mut().unwrap().zero(&model.stream)?;
                next = if gseg > 0 {
                    model.step_token_graph(tid, pos, false)?
                } else {
                    model.step_token(tid, pos, false)?
                };
                pos += 1;
            }
            for step in 0..15 {
                ids.push(next);
                model.bisect_buf.as_mut().unwrap().zero(&model.stream)?;
                next = if gseg > 0 {
                    model.step_token_graph(next, pos, false)?
                } else {
                    model.step_token(next, pos, false)?
                };
                pos += 1;
                let _ = step;
            }
            model.bisect_buf.as_mut().unwrap().zero(&model.stream)?;
            let _ = if gseg > 0 {
                model.step_token_graph(next, pos, false)?
            } else {
                model.step_token(next, pos, false)?
            };
            model.stream.sync()?;
            let mut raw = vec![0u8; 44 * 3072 * 4];
            model.bisect_buf.as_ref().unwrap().copy_d2h(&mut raw)?;
            let vals: Vec<f32> = raw
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            let top5 = model.topk_logits(5)?;
            println!("  [{label}] pos=15 top5={top5:?}");
            dumps.push(vals);
            ids.push(next);
            traces.push(ids);
            outputs.push(model.logits_d2h()?);
        }
        model.bisect_buf = None;
        for (a, b) in [(2, 3), (1, 2), (0, 2)] {
            let diff = |x: &[f32], y: &[f32]| {
                x.iter().zip(y).fold((0usize, 0f32), |(n, d), (u, v)| {
                    assert!(u.is_finite() && v.is_finite());
                    (
                        n + usize::from(u.to_bits() != v.to_bits()),
                        d.max((u - v).abs()),
                    )
                })
            };
            println!(
                "[measured] pair={a}/{b} (bits_changed,max_abs) L11={:?} logits={:?} greedy={}/16",
                diff(&dumps[a][8 * 3072..9 * 3072], &dumps[b][8 * 3072..9 * 3072]),
                diff(&outputs[a], &outputs[b]),
                traces[a]
                    .iter()
                    .zip(&traces[b])
                    .filter(|(x, y)| x == y)
                    .count()
            );
        }
        for s in 0..44 {
            let l_idx = active_l[s];
            let mut d_g4 = 0.0f32;
            let mut d_g8 = 0.0f32;
            let mut g4_g8 = 0.0f32;
            for j in 0..3072 {
                let a = dumps[0][s * 3072 + j];
                let b = dumps[1][s * 3072 + j];
                let c = dumps[2][s * 3072 + j];
                d_g4 = d_g4.max((a - b).abs());
                d_g8 = d_g8.max((a - c).abs());
                g4_g8 = g4_g8.max((b - c).abs());
            }
            if d_g4 > 1e-4 || d_g8 > 1e-4 || g4_g8 > 1e-4 || s < 3 || s > 41 {
                println!("  [BISECT] slot={s:02} L{l_idx:02} | dbg-g4={d_g4:.6} dbg-g8={d_g8:.6} g4-g8={g4_g8:.6}");
            }
        }
    }

    if args.iter().any(|a| a == "--pos15-bisect") {
        println!("\n=== [BISECT] sanity=3 pos=15 (debug vs graph=4 vs graph=8) ===");
        let p = "[INST]Write a Rust function to compute the nth Fibonacci number.[/INST][THINK][/THINK]";
        let p_ids = tok.encode(p, true);
        for (label, gseg) in [("debug", 0usize), ("graph=4", 4), ("graph=8", 8)] {
            if gseg > 0 {
                model.capture_graphs(gseg)?;
            }
            model.reset_state()?;
            let mut pos = 0usize;
            let mut next = 0u32;
            for &tid in &p_ids {
                next = if gseg > 0 {
                    model.step_token_graph(tid, pos, false)?
                } else {
                    model.step_token(tid, pos, false)?
                };
                pos += 1;
            }
            let mut gen = Vec::with_capacity(16);
            for step in 0..16 {
                gen.push(next);
                let prev = next;
                next = if gseg > 0 {
                    model.step_token_graph(next, pos, false)?
                } else {
                    model.step_token(next, pos, false)?
                };
                if step == 14 {
                    let top5 = model.topk_logits(5)?;
                    println!("  [{label}] pos=15 (after tok={prev}) top5={top5:?}");
                }
                pos += 1;
            }
            println!("  [{label}] ids={gen:?}");
        }
    }

    if args.iter().any(|a| a == "--ctx-sweep") {
        println!(
            "\n=== [CTX SWEEP] Real Decode Latency across 2K -> 1M (max_ctx={}) ===",
            model.max_ctx
        );
        println!("pos | decode_med_ms | decode_tok_s | dsa_index_ms | mqa_attn_ms | vram_bytes | decode_faults | finite");
        for &target_pos in &[2048usize, 32768, 65536, 130000, 262000, 524000, 1048000] {
            if target_pos + 32 >= model.max_ctx {
                continue;
            }
            model.reset_state()?;
            model.seed_kv_for_sweep(target_pos)?;
            let f0 = stage3c::faults();
            let mut lats = Vec::with_capacity(32);
            let mut tok_id = 1u32;
            let mut finite = true;
            for i in 0..32 {
                let p = target_pos + i;
                let t0 = Instant::now();
                tok_id = model.step_token_graph(tok_id, p, false)?;
                lats.push(t0.elapsed().as_secs_f64() * 1e3);
                if tok_id >= 262_144 {
                    finite = false;
                }
            }
            let df = stage3c::faults().wrapping_sub(f0);
            let top1 = model.topk_logits(1)?;
            if top1.is_empty() || !top1[0].1.is_finite() {
                finite = false;
            }
            lats.sort_by(f64::total_cmp);
            let med = (lats[15] + lats[16]) * 0.5;
            let (dsa_ms, mqa_ms) = model.measure_mqa_at_pos(target_pos + 32)?;
            println!(
                "{target_pos:6} | {med:13.4} | {:12.2} | {dsa_ms:12.4} | {mqa_ms:11.4} | {} | {df:13} | {finite}",
                1000.0 / med,
                nemochonk_engine::ffi::device_bytes()
            );
        }
        // Boundary check at very last valid index (pos = max_ctx - 1 = 131071)
        let last_pos = model.max_ctx - 1;
        model.seed_kv_for_sweep(last_pos)?;
        let last_tok = model.step_token_graph(1, last_pos, false)?;
        let top1 = model.topk_logits(1)?;
        let ok = !top1.is_empty() && top1[0].1.is_finite() && last_tok < 262_144;
        println!(
            "[CTX BOUNDARY] pos={last_pos} tok={last_tok} top1_logit={:.4} ok={ok}",
            top1.first().map(|x| x.1).unwrap_or(f32::NAN)
        );
    }

    if chat_smoke || chat_mode {
        let cfg = chat::ChatConfig {
            metrics: args.iter().any(|a| a == "--turn-metrics"),
            block_tools: args.iter().any(|a| a == "--block-tools"),
            think_budget,
            show_think: args.iter().any(|s| s == "--think"),
            temp: get_arg(&args, "--temp")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.6),
            top_p: get_arg(&args, "--top-p")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.95),
            repeat_penalty: get_arg(&args, "--repeat-penalty")
                .and_then(|s| s.parse().ok())
                .unwrap_or(1.05),
            max_new,
            direct,
            effort,
            seed,
            use_graph,
        };
        if chat_smoke {
            chat::run_chat_smoke(&mut model, &tok, &cfg)?;
        }
        if chat_mode {
            chat::run_chat_loop(&mut model, &tok, &cfg)?;
        }
    }

    if let Some(prompt) = get_arg(&args, "--prompt") {
        let (out, _ids, lats) =
            run_prompt(&mut model, &tok, &prompt, max_new, false, true, use_graph)?;
        println!("Output:\n{out}");
        print_latency_stats("PROMPT RAW decode", lats);
    }

    Ok(())
}
