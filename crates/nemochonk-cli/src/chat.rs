use crate::stage3c::faults;
use nemochonk_engine::{ffi::device_bytes, EngineError, LoadedModel};
use nemochonk_tokenizer::{TekkenTokenizer, EOS_ID};
use std::fs;
use std::io::{self, BufRead, Write};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub struct ChatConfig {
    pub metrics: bool,
    pub block_tools: bool,
    pub think_budget: Option<usize>,
    pub show_think: bool,
    pub temp: f32,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub max_new: usize,
    pub direct: bool,
    pub effort: nemochonk_tokenizer::Effort,
    pub seed: Option<u64>,
    pub use_graph: bool,
}

pub(crate) struct Rng(u64);
impl Rng {
    pub(crate) fn from_clock() -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9E37_79B9_7F4A_7C15);
        Self(nanos ^ 0xA076_1D64_78BD_642F)
    }
    pub(crate) fn from_seed(seed: u64) -> Self {
        Self(if seed == 0 { 0xA076_1D64_78BD_642F } else { seed })
    }
    fn next_f32(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        ((x >> 40) as f32) / ((1u64 << 24) as f32)
    }
}

fn penalize(logits: &mut [f32], recent: &[u32], penalty: f32) {
    if penalty <= 1. {
        return;
    }
    let tail = &recent[recent.len().saturating_sub(64)..];
    for (j, &id) in tail.iter().enumerate() {
        if tail[..j].contains(&id) {
            continue;
        }
        if let Some(v) = logits.get_mut(id as usize) {
            if *v > 0. {
                *v /= penalty;
            } else {
                *v *= penalty;
            }
        }
    }
}

// Tekken v15 control ID. Ordinary text spelling the marker remains legal.
pub(crate) const TOOL_CALLS: u32 = 9;

fn text_fallback(logits: &mut [f32], greedy: u32, block: bool) -> u32 {
    if !block {
        return greedy;
    }
    logits[TOOL_CALLS as usize] = f32::NEG_INFINITY;
    if greedy != TOOL_CALLS {
        return greedy;
    }
    logits
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
        .map_or(EOS_ID, |(i, _)| i as u32)
}

#[test]
fn tool_control_is_optional_and_greedy_safe() {
    let mut scores = [0.; 12];
    scores[9] = 10.;
    scores[10] = 8.;
    assert_eq!(text_fallback(&mut scores, 9, false), 9);
    assert_eq!(scores[9], 10.);
    assert_eq!(text_fallback(&mut scores, 9, true), 10);
    assert_eq!(scores[9], f32::NEG_INFINITY);
    assert_eq!(text_fallback(&mut scores, EOS_ID, true), EOS_ID);
}

pub(crate) fn sample_next(
    model: &LoadedModel,
    cfg: &ChatConfig,
    recent: &[u32],
    greedy_id: u32,
    rng: &mut Rng,
    logits: &mut [f32],
    probs: &mut Vec<(u32, f32)>,
) -> Result<u32, EngineError> {
    if cfg.temp <= 0.0 && !(cfg.block_tools && greedy_id == TOOL_CALLS) {
        return Ok(greedy_id);
    }
    model.read_logits(logits)?;
    let greedy_id = text_fallback(logits, greedy_id, cfg.block_tools);
    if cfg.temp <= 0.0 {
        return Ok(greedy_id);
    }
    penalize(logits, recent, cfg.repeat_penalty);
    let inv_t = 1.0 / cfg.temp.max(1e-4);
    let mut max_l = f32::NEG_INFINITY;
    for v in logits.iter_mut() {
        *v *= inv_t;
        if *v > max_l {
            max_l = *v;
        }
    }
    probs.clear();
    let mut sum = 0.0f64;
    for (i, &v) in logits.iter().enumerate() {
        let d = v - max_l;
        if d > -15.0 {
            let p = d.exp();
            probs.push((i as u32, p));
            sum += p as f64;
        }
    }
    if probs.is_empty() || !sum.is_finite() || sum <= 0.0 {
        return Ok(greedy_id);
    }
    probs.sort_by(|a, b| b.1.total_cmp(&a.1));
    let inv_sum = 1.0 / sum;
    let mut cum = 0.0f64;
    let mut keep = 0usize;
    let top_p = cfg.top_p.clamp(0.01, 1.0) as f64;
    for &(_, p) in probs.iter() {
        cum += p as f64 * inv_sum;
        keep += 1;
        if cum >= top_p {
            break;
        }
    }
    let target = rng.next_f32() as f64 * cum;
    let mut acc = 0.0f64;
    for &(id, p) in &probs[..keep] {
        acc += p as f64 * inv_sum;
        if acc >= target {
            return Ok(id);
        }
    }
    Ok(probs[0].0)
}

pub fn run_turn(
    model: &mut LoadedModel,
    tok: &TekkenTokenizer,
    cfg: &ChatConfig,
    pos: &mut usize,
    first_turn: bool,
    user_msg: &str,
    recent: &mut Vec<u32>,
    rng: &mut Rng,
    stream_stdout: bool,
) -> Result<(String, f64, f64, u32), EngineError> {
    let mut p_ids = tok
        .user_turn(user_msg, first_turn, cfg.effort)
        .map_err(|e| EngineError::Invalid(e.to_string()))?;
    if cfg.direct {
        p_ids.extend([
            nemochonk_tokenizer::THINK_ID,
            nemochonk_tokenizer::END_THINK_ID,
        ]);
    }
    if *pos + p_ids.len() + 1 >= model.max_ctx {
        return Err(EngineError::Invalid(format!(
            "context full ({} + {} >= {}); use /reset",
            *pos,
            p_ids.len(),
            model.max_ctx
        )));
    }
    if cfg.metrics {
        model.stream.sync()?;
    }
    let f0 = faults();
    let t_pre = Instant::now();
    let mut greedy = 0u32;
    let mut processed = 0;
    for chunk in p_ids.chunks(if cfg.use_graph { 32 } else { 1 }) {
        greedy = if cfg.use_graph {
            model.prefill_chunk(chunk, *pos)?
        } else {
            model.step_token(chunk[0], *pos, false)?
        };
        *pos += chunk.len();
        processed += chunk.len();
        let i = processed - 1;
        if stream_stdout && p_ids.len() >= 256 && (i + 1) % 256 == 0 {
            let el = t_pre.elapsed().as_secs_f64();
            let rate = (i + 1) as f64 / el.max(1e-3);
            let rem = (p_ids.len() - (i + 1)) as f64 / rate.max(1e-3);
            eprint!(
                "\r  [prefill {}/{} | {:.1} tok/s | rem {:.1}s]  ",
                i + 1,
                p_ids.len(),
                rate,
                rem
            );
            let _ = io::stderr().flush();
        }
    }
    if stream_stdout && p_ids.len() >= 256 {
        eprintln!();
    }
    if cfg.metrics {
        model.stream.sync()?;
    }
    let pre_s = t_pre.elapsed().as_secs_f64();
    let pre_tps = p_ids.len() as f64 / pre_s.max(1e-6);

    let t_dec = Instant::now();
    let mut turn_ids = Vec::with_capacity(cfg.max_new.min(model.max_ctx - *pos));
    let mut answer = Vec::new();
    let mut thinking = false;
    let mut first_answer_ms = None;
    let mut forced_close = false;
    let mut emitted = 0usize;
    let mut probs = Vec::with_capacity(256);
    let mut logits = vec![0.; tok.vocab_size()];
    let mut next = sample_next(model, cfg, recent, greedy, rng, &mut logits, &mut probs)?;
    for _ in 0..cfg.max_new {
        if thinking
            && cfg.think_budget.is_some_and(|b| turn_ids.len() >= b)
            && next != nemochonk_tokenizer::END_THINK_ID
            && *pos + 1 < model.max_ctx
        {
            eprintln!(
                "[chat] closing THINK at generation budget {}",
                turn_ids.len()
            );
            next = nemochonk_tokenizer::END_THINK_ID;
            forced_close = true;
        }
        if next == EOS_ID || *pos + 1 >= model.max_ctx {
            break;
        }
        turn_ids.push(next);
        match next {
            nemochonk_tokenizer::THINK_ID => thinking = true,
            nemochonk_tokenizer::END_THINK_ID => thinking = false,
            _ if !thinking => {
                if cfg.metrics && answer.is_empty() {
                    model.stream.sync()?;
                    first_answer_ms = Some(t_pre.elapsed().as_secs_f64() * 1000.);
                }
                answer.push(next);
            }
            _ => {}
        }
        recent.push(next);
        if thinking && stream_stdout && !cfg.show_think && turn_ids.len() % 256 == 0 {
            eprintln!(
                "[chat] reasoning tokens generated={} max_new={}",
                turn_ids.len(),
                cfg.max_new
            );
        }
        if stream_stdout {
            let visible = if cfg.show_think { &turn_ids } else { &answer };
            if emitted < visible.len() {
                let bytes = tok
                    .decode_bytes(&visible[emitted..])
                    .map_err(|e| EngineError::Invalid(e.to_string()))?;
                if std::str::from_utf8(&bytes).is_ok() || bytes.len() > 8 {
                    print!("{}", String::from_utf8_lossy(&bytes));
                    io::stdout().flush()?;
                    emitted = visible.len();
                }
            }
        }
        greedy = if cfg.use_graph {
            model.step_token_graph(next, *pos, false)?
        } else {
            model.step_token(next, *pos, false)?
        };
        *pos += 1;
        next = sample_next(model, cfg, recent, greedy, rng, &mut logits, &mut probs)?;
    }
    // Reserve the final position for exactly one assistant delimiter.
    if next != EOS_ID {
        eprintln!("[chat] truncated at token or context limit");
    }
    if cfg.use_graph {
        model.step_token_graph(EOS_ID, *pos, false)?;
    } else {
        model.step_token(EOS_ID, *pos, false)?;
    }
    *pos += 1;
    let final_text = tok.decode(&answer).unwrap_or_default();
    if final_text.trim().is_empty() && stream_stdout {
        eprintln!("[chat] no final answer. Try --direct or increase --max-new.");
    }
    let visible = if cfg.show_think { &turn_ids } else { &answer };
    if stream_stdout && visible.len() > emitted {
        print!("{}", tok.decode(&visible[emitted..]).unwrap_or_default());
    }
    if stream_stdout {
        println!();
        let _ = io::stdout().flush();
    }
    if cfg.metrics {
        model.stream.sync()?;
    }
    let dec_s = t_dec.elapsed().as_secs_f64();
    let dec_tps = turn_ids.len() as f64 / dec_s.max(1e-6);
    let df = faults().wrapping_sub(f0);
    model.decode_faults = df;
    if cfg.metrics {
        eprintln!(
            "{}",
            serde_json::json!({
                "event":"turn", "ctx":*pos, "input":p_ids.len(), "generated":turn_ids.len(),
                "answer_tokens":answer.len(), "first_answer_token_ms":first_answer_ms,
                "prefill_ms":pre_s*1000., "decode_ms":dec_s*1000., "faults":df,
                "tool_id_9_count":turn_ids.iter().filter(|&&id| id == TOOL_CALLS).count(),
                "block_tools":cfg.block_tools, "forced_close":forced_close, "open_think":thinking,
                "empty":final_text.trim().is_empty(), "device_bytes":device_bytes(),
                "stop":if next == EOS_ID {"eos"} else if *pos == model.max_ctx {"context"} else {"length"}
            })
        );
    }
    Ok((final_text, pre_tps, dec_tps, df))
}

#[test]
fn repetition_is_applied_once_per_distinct_recent_id() {
    let mut scores = [4., -4., 5.];
    penalize(&mut scores, &[0, 0, 1, 1], 2.);
    assert_eq!(scores, [2., -8., 5.]);
}

pub fn run_chat_loop(
    model: &mut LoadedModel,
    tok: &TekkenTokenizer,
    cfg: &ChatConfig,
) -> Result<(), EngineError> {
    model.reset_state()?;
    let mut pos = 0usize;
    let mut first_turn = true;
    let mut recent = Vec::new();
    let mut rng = cfg.seed.map(Rng).unwrap_or_else(Rng::from_clock);
    let mut last_pre = 0.0f64;
    let mut last_dec = 0.0f64;
    let mut last_faults = 0u32;

    println!(
        "\n=== NemoChonk-Nano-95B Interactive Chat (ctx={}, temp={:.2}, top_p={:.2}, repeat={:.2}, direct={}, effort={:?}, seed={}) ===",
        model.max_ctx, cfg.temp, cfg.top_p, cfg.repeat_penalty, cfg.direct,cfg.effort,rng.0
    );
    println!("Commands: /stats | /load <path> | /reset | /quit\n");

    let stdin = io::stdin();
    let mut line = String::new();
    loop {
        print!("you> ");
        let _ = io::stdout().flush();
        line.clear();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        if input == "/quit" {
            break;
        }
        if input == "/reset" {
            model.reset_state()?;
            pos = 0;
            first_turn = true;
            recent.clear();
            if let Some(seed) = cfg.seed {
                rng = Rng(seed);
            }
            last_pre = 0.0;
            last_dec = 0.0;
            last_faults = 0;
            println!("[reset] KV/GDP state cleared.\n");
            continue;
        }
        if input == "/stats" {
            println!(
                "[stats] ctx={pos}/{} | prefill={last_pre:.2} tok/s | decode={last_dec:.2} tok/s | vram={} ({:.3} GB) | faults={last_faults}\n",
                model.max_ctx,
                device_bytes(),
                device_bytes() as f64 / 1e9,
            );
            continue;
        }
        let user_msg = if let Some(path) = input.strip_prefix("/load ") {
            let p = path.trim();
            match fs::read_to_string(p) {
                Ok(contents) => {
                    println!("[load] {p} ({} bytes)", contents.len());
                    contents
                }
                Err(e) => {
                    println!("[load] error reading {p}: {e}\n");
                    continue;
                }
            }
        } else {
            input.to_string()
        };

        print!("bot> ");
        let _ = io::stdout().flush();
        match run_turn(
            model,
            tok,
            cfg,
            &mut pos,
            first_turn,
            &user_msg,
            &mut recent,
            &mut rng,
            true,
        ) {
            Ok((_txt, pre, dec, df)) => {
                first_turn = false;
                last_pre = pre;
                last_dec = dec;
                last_faults = df;
                println!(
                    "  [ctx={pos}/{} | prefill={pre:.1} tok/s | decode={dec:.1} tok/s | faults={df}]\n",
                    model.max_ctx
                );
            }
            Err(e) => {
                println!("\n[error] {e}\n");
            }
        }
    }
    Ok(())
}

pub fn run_chat_smoke(
    model: &mut LoadedModel,
    tok: &TekkenTokenizer,
    cfg: &ChatConfig,
) -> Result<(), EngineError> {
    println!("\n=== [CHAT SMOKE] 2-Turn Stateful Polish Multi-Turn Test ===");
    model.reset_state()?;
    let mut pos = 0usize;
    let mut recent = Vec::new();
    let mut rng = Rng(cfg.seed.unwrap_or(0x1234_5678_9ABC_DEF0));
    let t1 = "Zapamiętaj: nazywam się Adam i mieszkam w Gdańsku. Odpowiedz krótko po polsku jednym zdaniem.";
    let t2 = "Jak mam na imię i w jakim mieście mieszkam? Odpowiedz krótko po polsku.";
    println!("you(1)> {t1}");
    print!("bot(1)> ");
    let (o1, p1, d1, f1) = run_turn(
        model,
        tok,
        cfg,
        &mut pos,
        true,
        t1,
        &mut recent,
        &mut rng,
        true,
    )?;
    println!(
        "  [turn1 ctx={pos}/{} pre={p1:.1} tok/s dec={d1:.1} tok/s faults={f1}]",
        model.max_ctx
    );
    let boundary = recent.len();
    println!("you(2)> {t2}");
    print!("bot(2)> ");
    let (o2, p2, d2, f2) = run_turn(
        model,
        tok,
        cfg,
        &mut pos,
        false,
        t2,
        &mut recent,
        &mut rng,
        true,
    )?;
    println!(
        "  [turn2 ctx={pos}/{} pre={p2:.1} tok/s dec={d2:.1} tok/s faults={f2}]",
        model.max_ctx
    );
    println!(
        "[CHAT SMOKE] remembered_name={} remembered_city={} | o1={o1:?} | o2={o2:?}",
        o2.contains("Adam"),
        o2.contains("Gdańsk")
    );
    if !o2.contains("Adam") || !o2.contains("Gdańsk") {
        return Err(EngineError::Invalid("chat smoke failed".into()));
    }
    // Independent replay with both EOS tokens, crossing the original chunk boundaries.
    let mut history = Vec::new();
    for (q, first, response) in [
        (t1, true, &recent[..boundary]),
        (t2, false, &recent[boundary..]),
    ] {
        history.extend(
            tok.user_turn(q, first, cfg.effort)
                .map_err(|e| EngineError::Invalid(e.to_string()))?,
        );
        if cfg.direct {
            history.extend([
                nemochonk_tokenizer::THINK_ID,
                nemochonk_tokenizer::END_THINK_ID,
            ]);
        }
        history.extend_from_slice(response);
        history.push(EOS_ID);
    }
    let expected = model.logits_d2h()?;
    model.reset_state()?;
    for (i, chunk) in history.chunks(32).enumerate() {
        model.prefill_chunk(chunk, i * 32)?;
    }
    let actual = model.logits_d2h()?;
    let changed = expected
        .iter()
        .zip(&actual)
        .filter(|(a, b)| !a.is_finite() || a.to_bits() != b.to_bits())
        .count();
    println!(
        "[measured] transcript replay tokens={} live={pos} EOS=2 differing_logits={changed}",
        history.len()
    );
    if history.len() != pos || changed != 0 {
        return Err(EngineError::Invalid("chat transcript mismatch".into()));
    }
    Ok(())
}
