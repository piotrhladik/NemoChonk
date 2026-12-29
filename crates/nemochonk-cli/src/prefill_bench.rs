use super::*;
use nemochonk_tokenizer::{Effort, END_THINK_ID, THINK_ID};

pub fn run(m: &mut LoadedModel, tok: &TekkenTokenizer, batch: bool) -> Result<(), EngineError> {
    if m.max_ctx < 8224 || m.graph_segs.is_empty() || (batch && !m.has_prefill_graph()) {
        return Err(EngineError::Invalid(
            "benchmark requires graph mode, supported pack and 8224+ context".into(),
        ));
    }
    let mut ids = tok
        .user_turn("Przeanalizuj kod w języku Rust.\n", true, Effort::Low)
        .map_err(|e| EngineError::Invalid(e.to_string()))?;
    let end = ids.pop().unwrap();
    let data = tok.encode(include_str!("chat.rs"), false);
    let tail = tok.encode(
        "\nIle wynosi wynik funkcji fn wynik() -> i32 { 6 * 7 }? Odpowiedz krótko po polsku.",
        false,
    );
    ids.extend(
        data.iter()
            .copied()
            .cycle()
            .take(256 - ids.len() - tail.len() - 3),
    );
    ids.extend(tail);
    ids.extend([end, THINK_ID, END_THINK_ID]);
    ids.extend(data.iter().copied().cycle().take(8192 - ids.len()));
    if let Some(dir) = std::env::var_os("NCE_R8_TRACE") {
        let window = batch && m.enable_window()?;
        if !window {
            return Err(EngineError::Invalid("r8 trace requires window mode".into()));
        }
        let dir = std::path::PathBuf::from(dir);
        std::fs::create_dir_all(&dir)
            .map_err(|e| EngineError::Invalid(format!("mkdir {}: {e}", dir.display())))?;
        let code_src = include_str!("../../nemochonk-engine/src/model.rs");
        let code_toks = tok.encode(code_src, false);
        if code_toks.len() < 8192 {
            return Err(EngineError::Invalid(format!("code8k only {} tokens", code_toks.len())));
        }
        let pl_path = std::env::var("NCE_PL8K_FILE")
            .unwrap_or_else(|_| "target/plan/r8/pl8k.txt".into());
        let pl_src = std::fs::read_to_string(&pl_path)
            .map_err(|e| EngineError::Invalid(format!("read {pl_path}: {e}")))?;
        let pl_toks = tok.encode(&pl_src, false);
        if pl_toks.len() < 8192 {
            return Err(EngineError::Invalid(format!("pl8k only {} tokens (<8192)", pl_toks.len())));
        }
        for (name, toks) in [("code8k", &code_toks[..8192]), ("pl8k", &pl_toks[..8192])] {
            let out_file = dir.join(format!("{name}.jsonl"));
            let _ = std::fs::remove_file(&out_file);
            std::env::set_var("NCE_R8_TRACE", &out_file);
            m.reset_state()?;
            for (wi, chunk) in toks.chunks_exact(2048).enumerate() {
                let _ = m.prefill_window(chunk, wi * 2048)?;
            }
            println!("[measured] r8_traced trace={name} tokens=8192 windows=4 file={}", out_file.display());
        }
        std::env::remove_var("NCE_R8_TRACE");
        return Ok(());
    }
    if std::env::var_os("NCE_BENCH_R6B").is_some() {
        let window = batch && m.enable_window()?;
        if !window {
            return Err(EngineError::Invalid("r6b bench requires window mode".into()));
        }
        for name in ["code2k", "pl2k"] {
            m.bench_r6b(name)?;
        }
        return Ok(());
    }
    if let Some(dir) = std::env::var_os("NCE_DUMP_ROUTES") {
        let window = batch && m.enable_window()?;
        if !window {
            return Err(EngineError::Invalid("route dump requires window mode".into()));
        }
        let dir = std::path::PathBuf::from(dir);
        let code_src = include_str!("../../nemochonk-engine/src/model.rs");
        let code_toks = tok.encode(code_src, false);
        let code_win: Vec<u32> = code_toks.iter().copied().take(2048).collect();
        if code_win.len() != 2048 {
            return Err(EngineError::Invalid("code trace < 2048 tokens".into()));
        }
        let pl_path = std::env::var("NCE_PL_FILE")
            .unwrap_or_else(|_| "target/plan/r6a/pl2k.txt".into());
        let pl_src = std::fs::read_to_string(&pl_path)
            .map_err(|e| EngineError::Invalid(format!("read pl file {pl_path}: {e}")))?;
        let pl_toks = tok.encode(&pl_src, false);
        if pl_toks.len() < 2048 {
            return Err(EngineError::Invalid(format!("pl trace only {} tokens (<2048)", pl_toks.len())));
        }
        let pl_win: Vec<u32> = pl_toks.iter().copied().take(2048).collect();
        for (name, win_ids) in [("code2k", &code_win), ("pl2k", &pl_win)] {
            let sub = dir.join(name);
            let _ = std::fs::remove_dir_all(&sub);
            std::fs::create_dir_all(&sub)
                .map_err(|e| EngineError::Invalid(format!("mkdir {}: {e}", sub.display())))?;
            std::env::set_var("NCE_DUMP_ROUTES", &sub);
            m.reset_state()?;
            let _ = m.prefill_window(win_ids, 0)?;
            println!("[measured] r6a_dumped trace={name} tokens={} dir={}", win_ids.len(), sub.display());
        }
        return Ok(());
    }
    if std::env::var_os("NCE_GREEDY_REPLAY").is_some() {
        return replay_greedy(m, &ids);
    }
    if std::env::var_os("NCE_DECODE_REPLAY").is_some() {
        if m.max_ctx < 8320 {
            return Err(EngineError::Invalid("decode replay needs 8320 positions".into()));
        }
        let window = batch && m.enable_window()?;
        for n in [512, 2048, 8192] {
            m.reset_state()?;
            let width = if window && n >= 2048 { 2048 } else { 32 };
            for (i, chunk) in ids[..n].chunks(width).enumerate() {
                if width == 32 {
                    m.prefill_chunk(chunk, i * width)?;
                } else {
                    m.prefill_window(chunk, i * width)?;
                }
            }
            let checkpoint = m.snapshot_gdp(n)?;
            let mut reference = Vec::new();
            for pass in 0..2 {
                if pass != 0 {
                    m.restore_gdp(&checkpoint)?;
                }
                let mut times = Vec::with_capacity(128);
                let mut tops = Vec::with_capacity(128);
                let cold = m.zipf.total_cold;
                m.stream.sync()?;
                let start = Instant::now();
                for (i, &id) in ids[..128].iter().enumerate() {
                    let t = Instant::now();
                    tops.push(m.step_token_graph(id, n + i, true)?);
                    times.push(t.elapsed().as_secs_f64() * 1000.);
                }
                m.stream.sync()?;
                let seconds = start.elapsed().as_secs_f64();
                if pass == 1 && reference != tops {
                    return Err(EngineError::Invalid("decode replay diverged".into()));
                }
                reference = tops;
                let early = times[..8].iter().sum::<f64>() / 8.;
                let steady = &mut times[8..];
                steady.sort_by(f64::total_cmp);
                println!("[measured] replay n={n} pass={pass} early_ms={early:.3} median_ms={:.3} p95_ms={:.3} rate={:.2} cold={}",
                    (steady[59]+steady[60])/2., steady[113], 128./seconds, m.zipf.total_cold-cold);
            }
        }
        return Ok(());
    }

    let bits = |m: &LoadedModel| {
        m.logits_d2h()
            .map(|x| x.into_iter().map(f32::to_bits).collect::<Vec<_>>())
    };
    let mut top = 0;
    m.reset_state()?;
    for (p, &id) in ids[..256].iter().enumerate() {
        top = m.step_token_graph(id, p, false)?;
    }
    let reference = bits(m)?;
    let checkpoint = m.snapshot_gdp(256)?;
    let greedy = |m: &mut LoadedModel, mut next| -> Result<Vec<u32>, EngineError> {
        let mut out = vec![];
        for p in 256..288 {
            if next == EOS_ID {
                break;
            }
            out.push(next);
            next = m.step_token_graph(next, p, false)?;
        }
        Ok(out)
    };
    let expected = greedy(m, top)?;
    let window = batch && m.enable_window()?;
    if std::env::var_os("NCE_PROFILE_WINDOW").is_some() {
        m.reset_state()?;
        m.prefill_window(&ids[..2048], 0)?;
        return Ok(());
    }
    if window {
        m.reset_state()?;
        let t = Instant::now();
        let got = m.prefill_window(&ids[..256], 0)?;
        let elapsed = t.elapsed().as_secs_f64();
        let logits = m.logits_d2h()?;
        let delta = logits
            .iter()
            .zip(&reference)
            .map(|(x, &b)| (x - f32::from_bits(b)).abs())
            .fold(0f32, f32::max);
        let saved = m.snapshot_gdp(256)?;
        let answer = greedy(m, got)?;
        m.restore_gdp(&saved)?;
        let replay = greedy(m, got)?;
        println!("[measured] stream256={elapsed:.3}s top={got}/{top} max_abs={delta:.6} greedy={answer:?}/{expected:?} rollback={}", answer==replay);
        if got != top
            || answer != expected
            || replay != answer
            || !logits.iter().all(|v| v.is_finite())
        {
            return Err(EngineError::Invalid("streamed prefill mismatch".into()));
        }
    }
    if batch {
        m.reset_state()?;
        let mut next = 0;
        for (i, chunk) in ids[..256].chunks(32).enumerate() {
            next = m.prefill_chunk(chunk, i * 32)?;
        }
        if next != top
            || bits(m)? != reference
            || m.snapshot_gdp(256)?.bytes != checkpoint.bytes
            || greedy(m, next)? != expected
        {
            return Err(EngineError::Invalid("batch parity mismatch".into()));
        }
        m.restore_gdp(&checkpoint)?;
        if greedy(m, top)? != expected {
            return Err(EngineError::Invalid("GDP rollback mismatch".into()));
        }
    }
    println!(
        "[measured] batch={batch} ctx={} device_bytes={} top={top} greedy={:?} text={:?}",
        m.max_ctx,
        nemochonk_engine::ffi::device_bytes(),
        expected,
        tok.decode(&expected)
    );
    let mut done = 0;
    let mut seconds = 0.;
    let mut report = Instant::now();
    let mut baseline = Vec::with_capacity(33);
    for n in [512, 2048, 8192] {
        m.reset_state()?;
        let workers = m.cpu_pool.prefill_workers;
        let start = Instant::now();
        let width = if window && n >= 2048 { 2048 } else { 32 };
        for (i, chunk) in ids[..n].chunks(width).enumerate() {
            top = if width == 32 {
                m.prefill_chunk(chunk, i * width)?
            } else {
                m.prefill_window(chunk, i * width)?
            };
            done += chunk.len();
            if report.elapsed().as_secs() >= 4 {
                println!(
                    "progress={done}/10752 rate={:.2} tok/s",
                    done as f64 / (seconds + start.elapsed().as_secs_f64())
                );
                report = Instant::now();
            }
        }
        m.stream.sync()?;
        let elapsed = start.elapsed().as_secs_f64();
        seconds += elapsed;
        let t = Instant::now();
        if n == 8192 { baseline.push(top); }
        for p in n..n + 32 {
            top = m.step_token_graph(top, p, false)?;
            if n == 8192 { baseline.push(top); }
        }
        m.stream.sync()?;
        let decode_s = t.elapsed().as_secs_f64();
        let busy = (m.cpu_pool.prefill_workers - workers).as_secs_f64();
        println!(
            "[measured] n={n} prefill={:.2} decode={:.2} last={top} batch_worker_ms_per_tok={:.3}",
            n as f64 / elapsed,
            32. / decode_s,
            1e3 * busy / n as f64
        );
    }
    if std::env::var("NCE_PAIR_JOBS").as_deref() == Ok("1") {
        if !window || !m.has_pair_window() {
            return Err(EngineError::Invalid("NCE_PAIR_JOBS requires pair window mode".into()));
        }
        // R8.2: Verify 4096 paired vs sequential A,B at pos=0 AND nonzero pos=128.
        for &base_pos in &[0usize, 128usize] {
            m.reset_state()?;
            if base_pos > 0 {
                for (i, ch) in ids[..base_pos].chunks(32).enumerate() {
                    m.prefill_chunk(ch, i * 32)?;
                }
            }
            let mut reference = m.prefill_window(&ids[..2048], base_pos)?;
            let boundary_a = reference;
            reference = m.prefill_window(&ids[2048..4096], base_pos + 2048)?;
            let mut control = vec![reference];
            for step in 0..32 {
                reference = m.step_token_graph(reference, base_pos + 4096 + step, false)?;
                control.push(reference);
            }
            m.reset_state()?;
            for (i, ch) in ids[..base_pos].chunks(32).enumerate() {
                m.prefill_chunk(ch, i * 32)?;
            }
            let tp = Instant::now();
            let top_p = m.prefill_pair(&ids[..2048], &ids[2048..4096], base_pos)?;
            let el_p = tp.elapsed().as_secs_f64();
            let snap = m.snapshot_gdp(base_pos + 4096)?;
            let mut g_p = vec![top_p];
            let mut nxt = top_p;
            for step in 0..32 {
                nxt = m.step_token_graph(nxt, base_pos + 4096 + step, false)?;
                g_p.push(nxt);
            }
            m.restore_gdp(&snap)?;
            let mut g_rb = vec![top_p];
            let mut nxt2 = top_p;
            for step in 0..32 {
                nxt2 = m.step_token_graph(nxt2, base_pos + 4096 + step, false)?;
                g_rb.push(nxt2);
            }
            assert_eq!(control, g_p, "single vs pair greedy at pos={base_pos}");
            println!("[measured] pos={base_pos} control_a={boundary_a} single_vs_pair={}/33", control.len());
            let rb_ok = g_p == g_rb;
            println!(
                "[measured] R8.2 pair4096 pos={base_pos} elapsed={el_p:.4}s rate={:.2} top={top_p} greedy33_head={:?} rollback_ok={rb_ok} device_bytes={}",
                4096.0 / el_p, &g_p[..4], nemochonk_engine::ffi::device_bytes()
            );
            assert!(rb_ok, "R8.2 rollback mismatch at pos={base_pos}");
        }
        // R8.3: Real 8192 prefill timing (2 pairs of 2048+2048) + 32 greedy decode tokens.
        m.reset_state()?;
        let t8 = Instant::now();
        let _ = m.prefill_pair(&ids[..2048], &ids[2048..4096], 0)?;
        let last_top = m.prefill_pair(&ids[4096..6144], &ids[6144..8192], 4096)?;
        let t_pair_8k = t8.elapsed().as_secs_f64();
        let td = Instant::now();
        let mut nxt = last_top;
        let mut candidate = vec![nxt];
        for step in 0..32 {
            nxt = m.step_token_graph(nxt, 8192 + step, false)?;
            candidate.push(nxt);
        }
        let d_el = td.elapsed().as_secs_f64();
        println!(
            "[measured] R8.3 pair8192 elapsed={t_pair_8k:.4}s prefill={:.2} tok/s decode={:.2} tok/s last={nxt} device_bytes={}",
            8192.0 / t_pair_8k, 32.0 / d_el, nemochonk_engine::ffi::device_bytes()
        );
        assert_eq!(baseline, candidate, "8K greedy mismatch");
    }
    Ok(())
}

// Preserve the first 32 greedy steps. Record only the selected
// IDs, then replay them after restoring GDP at the same KV cursor.
fn replay_greedy(m: &mut LoadedModel, ids: &[u32]) -> Result<(), EngineError> {
    let n = 8192;
    if m.max_ctx < n + 128 || !m.enable_window()? {
        return Err(EngineError::Invalid("greedy replay needs windows and 8320 positions".into()));
    }
    m.reset_state()?;
    let mut control = Vec::new();
    if std::env::var_os("NCE_COMPARE_SCHEDULE").is_some() {
        let start = Instant::now();
        let mut token = 0;
        for (i, chunk) in ids[..n].chunks_exact(2048).enumerate() {
            token = m.prefill_window_scheduled(chunk, i * 2048, false)?;
            println!("[measured] control tokens={} elapsed={:.4} top={token}",(i+1)*2048,start.elapsed().as_secs_f64());
        }
        control.push(token);
        for pos in n..n+32 {
            token = m.step_token_graph(token, pos, false)?;
            control.push(token);
        }
        m.reset_state()?;
    }
    let mut next = 0;
    let prefill_start = Instant::now();
    for (i, chunk) in ids[..n].chunks_exact(2048).enumerate() {
        next = m.prefill_window_scheduled(chunk, i * 2048, true)?;
        println!("[measured] tokens={} elapsed={:.4} top={next}",(i+1)*2048,prefill_start.elapsed().as_secs_f64());
    }
    let cp = m.snapshot_gdp(n)?;
    let mut trace = [0; 129];
    trace[0] = next;
    for pass in 0..2 {
        if pass == 1 {
            m.restore_gdp(&cp)?;
        }
        let mut ms = [0.; 128];
        m.stream.sync()?;
        let faults = stage3c::faults();
        for (i, time) in ms.iter_mut().enumerate() {
            let start = Instant::now();
            let id = m.step_token_graph(trace[i], n + i, false)?;
            *time = start.elapsed().as_secs_f64() * 1000.;
            if pass == 0 {
                trace[i+1] = id;
            } else if trace[i+1] != id {
                return Err(EngineError::Invalid(format!("replay mismatch at {i}")));
            }
        }
        m.stream.sync()?;
        let delta = stage3c::faults().wrapping_sub(faults);
        let rate = |x: &[f64]| x.len() as f64 * 1000. / x.iter().sum::<f64>();
        println!("[measured] pass={pass} first8={:.2} first32={:.2} tail96={:.2} all128={:.2} last32={} max_ms={:.3} faults={delta}",
            rate(&ms[..8]),rate(&ms[..32]),rate(&ms[32..]),rate(&ms),trace[32],ms.iter().copied().fold(0.,f64::max));
    }
    if !control.is_empty() {
        if control != trace[..33] {
            return Err(EngineError::Invalid("schedule mismatch".into()));
        }
        println!("[measured] greedy matches 33/33");
    }
    Ok(())
}
