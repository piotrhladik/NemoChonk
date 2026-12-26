use super::*;
use std::sync::atomic::Ordering;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    (v[v.len() / 2] + v[(v.len() - 1) / 2]) * 0.5
}

struct Profile {
    w2: f64,
    bits: usize,
    err: f32,
    samples: usize,
    graph: f64,
    tokens: Vec<u32>,
}
fn profile(
    m: &mut LoadedModel,
    t: &TekkenTokenizer,
    fast: bool,
    sparse: bool,
) -> Result<Profile, EngineError> {
    let base = if std::env::args().any(|a| a == "--profile-28k") {
        28_000
    } else {
        0
    };
    if m.max_ctx < base + 128 {
        return Err(EngineError::Invalid("profile context too small".into()));
    }
    m.set_fast_path(fast, sparse)?;
    let input=t.encode("[INST]Describe a controlled experiment for comparing the water absorption of different soils. Materials and methods:[/INST][THINK][/THINK]",true);
    m.reset_state()?;
    m.seed_kv_for_sweep(base)?;
    m.profiling = false;
    let mut ids = input;
    for i in 0..ids.len() + 16 {
        let next = m.step_token(ids[i], base + i, false)?;
        if i + 1 == ids.len() {
            ids.push(next);
        }
    }
    let warm = ids.len() - 17;
    let seq = &ids[..warm + 16];
    m.reset_state()?;
    m.seed_kv_for_sweep(base)?;
    m.components = [0.; 8];
    m.max_err = 0.;
    m.compared = 0;
    m.bit_diff = 0;
    m.hot_total = 0;
    m.hot_zeros = 0;
    let mut times = vec![];
    let mut reference = vec![];
    for (i, &id) in seq.iter().enumerate() {
        m.profiling = i >= warm;
        m.components = [0.; 8];
        reference.push(m.step_token(id, base + i, false)?);
        if m.profiling {
            times.push(m.components);
        }
    }
    m.profiling = false;
    let v: [f64; 8] = std::array::from_fn(|j| median(times.iter().map(|x| x[j]).collect()));
    let mut graph_times = [0.; 3];
    m.cpu_pool.samples.clear();
    m.cpu_pool.samples.reserve(seq.len() * 28);
    // Record the real per-token cold outputs. Replay either through the
    // normal CPU handshake or from 28 pre-acknowledged, read-only mailboxes.
    for pass in 0..3 {
        m.replay = pass == 2;
        m.cpu_pool.record = pass == 0;
        m.cpu_pool.playback = pass == 1;
        m.cpu_pool.cursor = 0;
        m.reset_state()?;
        m.seed_kv_for_sweep(base)?;
        m.capture_graphs(8)?;
        let mut lats = vec![];
        let mut f0 = 0;
        for (i, &id) in seq.iter().enumerate() {
            if m.replay {
                for (j, mb) in m.replay_boxes.iter().enumerate() {
                    mb.host_mut().y_cold = m.cpu_pool.samples[i * 28 + j];
                    mb.host_ref()
                        .ack_seq
                        .store((j + 1) as u32, Ordering::Release);
                }
            }
            m.stream.sync()?;
            if i == warm {
                f0 = faults();
            }
            let start = Instant::now();
            let next = m.step_token_graph(id, base + i, false)?;
            m.stream.sync()?;
            let dt = start.elapsed().as_secs_f64() * 1000.;
            if next != reference[i] {
                return Err(EngineError::Invalid(format!(
                    "replay mismatch fast={fast} sparse={sparse} pass={pass} pos={i} actual={next} expected={}",reference[i]
                )));
            }
            if i >= warm {
                lats.push(dt);
            }
        }
        graph_times[pass] = median(lats);
        println!(
            "[measured] synthetic base={base} pass={pass} 16_token_faults={}",
            faults().wrapping_sub(f0)
        );
    }
    m.replay = false;
    m.cpu_pool.record = false;
    m.cpu_pool.playback = false;
    let [real, ready, gpu] = graph_times;
    println!("[measured] fast={fast} sparse={sparse} isolated_ms dense_shared={:.4} GDP32={:.4} hot_w1={:.4} hot_w2={:.4} MQA8={:.4} CPU={:.4} routing_up={:.4} LM={:.4}",v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7]);
    println!("[measured] graph_ms={real:.4} ready_replay={ready:.4} gpu_only={gpu:.4} dev_wait_delta={:.4} exposed_cpu_stall_delta={:.4} hot_sparsity={:.4}% layer5_samples={} max_abs_err={:e} differing_bits_outputs={}",ready-gpu,real-ready,100.*m.hot_zeros as f64/m.hot_total as f64,m.compared,m.max_err,m.bit_diff);
    Ok(Profile {
        w2: v[3],
        bits: m.bit_diff,
        err: m.max_err,
        samples: m.compared,
        graph: real,
        tokens: reference,
    })
}

#[cfg(windows)]
pub(super) fn faults() -> u32 {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn K32GetProcessMemoryInfo(p: isize, stats: *mut u8, n: u32) -> i32;
    }
    let mut buf = [0usize; 9];
    unsafe {
        assert_ne!(
            K32GetProcessMemoryInfo(GetCurrentProcess(), buf.as_mut_ptr().cast(), 72),
            0
        );
    }
    (buf[0] >> 32) as u32
}
#[cfg(not(windows))]
pub(super) fn faults() -> u32 {
    0
}

#[cfg(windows)]
fn memory(bank: &[u8]) -> std::io::Result<(usize, usize, u32)> {
    #[repr(C)]
    struct Stats {
        size: u32,
        faults: u32,
        peak: usize,
        working: usize,
        rest: [usize; 6],
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn K32GetProcessMemoryInfo(p: isize, stats: *mut u8, n: u32) -> i32;
        fn K32QueryWorkingSetEx(p: isize, entries: *mut [usize; 2], n: u32) -> i32;
    }
    unsafe {
        let p = GetCurrentProcess();
        let mut stats: Stats = std::mem::zeroed();
        let mut pages = vec![[0usize; 2]; 8192];
        let mut count = 0;
        for chunk in bank.chunks(8192 * 4096) {
            let rows = &mut pages[..chunk.len().div_ceil(4096)];
            for (i, row) in rows.iter_mut().enumerate() {
                *row = [chunk.as_ptr().add(i * 4096) as usize, 0];
            }
            if K32QueryWorkingSetEx(p, rows.as_mut_ptr(), std::mem::size_of_val(rows) as u32) == 0 {
                return Err(std::io::Error::last_os_error());
            }
            count += rows.iter().filter(|row| row[1] & 1 != 0).count();
        }
        if K32GetProcessMemoryInfo(
            p,
            (&mut stats as *mut Stats).cast(),
            std::mem::size_of::<Stats>() as u32,
        ) == 0
        {
            return Err(std::io::Error::last_os_error());
        }
        Ok((count * 4096, stats.working, stats.faults))
    }
}
#[cfg(not(windows))]
fn memory(_bank: &[u8]) -> std::io::Result<(usize, usize, u32)> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "Windows working set measurement required",
    ))
}

fn verdict(name: &str, ok: bool) {
    println!("[measured] {name} {}", if ok { "PASS" } else { "KILL" });
}

pub fn evaluate(m: &mut LoadedModel, t: &TekkenTokenizer, full: bool) -> Result<(), EngineError> {
    if std::env::args().any(|a| a == "--profile-28k") {
        profile(m, t, true, true)?;
        let (dsa, attn) = m.measure_mqa_at_pos(28032)?;
        println!("[measured] isolated_dsa_ms={dsa:.4} isolated_attn_ms={attn:.4}");
        return Ok(());
    }
    let baseline = profile(m, t, false, false)?;
    let candidate = profile(m, t, true, true)?;
    let fused = profile(m, t, true, false)?;
    if baseline.tokens != candidate.tokens || baseline.tokens != fused.tokens {
        return Err(EngineError::Invalid(
            "profile token mismatch between paths".into(),
        ));
    }
    println!(
        "[measured] profile token parity across all paths PASS n={}",
        baseline.tokens.len()
    );
    let ratio = baseline.w2 / candidate.w2;
    println!("[measured] w2_speedup={ratio:.4}x");
    println!(
        "[measured] candidate_minus_fused_ms={:.4}",
        candidate.graph - fused.graph
    );
    // Evaluate the requested sparse implementation even when slower.
    let sparse = candidate.err <= 1e-5 && candidate.bits == 0 && candidate.samples == 16;
    println!("[measured] selected fast=true sparse={sparse}");
    m.set_fast_path(true, sparse)?;
    m.capture_graphs(8)?;
    if !full {
        return Ok(());
    }
    let mut parity = candidate.err <= 1e-5 && candidate.bits == 0 && candidate.samples == 16;
    let sanity = [
        "The capital of France is",
        "Solve for x: 3x + 7 = 22. Step by step:",
        "[INST]Write a Rust function to compute the nth Fibonacci number.[/INST][THINK][/THINK]",
    ];
    // Test the candidate itself, even when it loses the speed comparison.
    m.set_fast_path(true, true)?;
    for (i, p) in sanity.iter().enumerate() {
        let (_, ids, _) = run_prompt(m, t, p, 16, false, false, false)?;
        for n in [4, 8] {
            m.capture_graphs(n)?;
            let (_, g, _) = run_prompt(m, t, p, 16, false, false, true)?;
            let matched = ids.iter().zip(&g).filter(|(x, y)| x == y).count();
            println!(
                "[measured] sanity={} graph={n} matched={matched}/16 debug={ids:?} graph_ids={g:?}",
                i + 1
            );
            parity &= matched == 16;
        }
        let (out, _, _) = run_prompt(m, t, p, if i == 2 { 320 } else { 96 }, false, false, true)?;
        println!("[measured] sanity={} prompt={p:?} output={out:?}", i + 1);
        let clean = match i {
            0 => out.contains("Paris"),
            1 => out.replace(' ', "").contains("x=5"),
            _ => {
                out.contains("fn ")
                    && out.to_lowercase().contains("fib")
                    && out.contains('{')
                    && !out.contains("your code here")
                    && out.contains('+')
                    && out.contains('}')
            }
        };
        parity &= clean;
    }
    m.set_fast_path(true, sparse)?;
    m.capture_graphs(8)?;
    let vram = nemochonk_engine::ffi::device_bytes();
    let bank = m.weights.cold_bank.len();
    println!(
        "[measured] ctx={} device_allocations={vram} cold_bank={bank} load_s={:.3}",
        m.max_ctx, m.weights.load_secs
    );
    let mut stable = m.max_ctx == 131072 && vram <= 18_600_000_000 && bank <= 17_800_000_000;
    let mut speed = true;
    let mut all = vec![];
    for (i,p) in [
        "Write a detailed field guide to identifying five common rocks, including texture, colour and one distinguishing feature for each.",
        "Napisz długi reportaż o pracy załogi latarni morskiej podczas sztormu. Dodaj dialogi i opis poranka po burzy.",
        "Build a complete TypeScript implementation of a least recently used cache with examples, unit tests and complexity analysis."
    ].iter().enumerate(){
        m.zipf=Default::default();
        m.cpu_pool.total_neurons.store(0,Ordering::Relaxed);
        m.cpu_pool.zero_neurons.store(0,Ordering::Relaxed);
        let (before,_,f0)=memory(&m.weights.cold_bank)?;
        let (out,_,lat)=run_prompt(m,t,&format!("[INST]{p}[/INST][THINK][/THINK]"),128,true,false,true)?;
        let (resident,ws,f1)=memory(&m.weights.cold_bank)?;
        println!("[measured] unseen={} prompt={p:?} output={out:?}",i+1);
        let mut sorted=lat.clone();
        sorted.sort_by(f64::total_cmp);
        let n=lat.len();
        if n==0 {stable=false;speed=false;continue;}
        let med=median(lat.clone());
        let mean=lat.iter().sum::<f64>()/n as f64;
        let p95=sorted[(n*95).div_ceil(100)-1];
        let stalls=lat.iter().filter(|&&d|d>50.).count();
        println!("[measured] unseen={} n={n} resident_before={before} resident_after={resident} process_ws={ws} process_fault_delta={} decode_faults={} hit={:.3}% cold/L={:.4} cpu_zero={:.3}% min={:.4} med={med:.4} p95={p95:.4} mean={mean:.4} tok_s={:.3} mean_tok_s={:.3} p95_med={:.4} over50={stalls}",i+1,f1.wrapping_sub(f0),m.decode_faults,m.zipf.hit_rate_pct(),m.zipf.total_cold as f64/(n*28) as f64,m.cpu_sparsity_pct(),sorted[0],1000./med,1000./mean,p95/med);
        println!("[measured] unseen={} latency_ms={lat:?}",i+1);
        stable &= n==128 && m.decode_faults==0 && before==bank && resident==bank && p95/med<=1.35 && stalls==0;
        speed &= n==128 && med<=11.1;
        all.extend(lat);
    }
    print_latency_stats("held-out", all);
    verdict("KILL_COHERENT_PARITY", parity);
    verdict("KILL_NO_PAGEFAULTS", stable);
    verdict("KILL_GPU_ZEROSKIP", ratio >= 2.0);
    verdict("KILL_UNSEEN_RAW_SPEED", speed);
    Ok(())
}
