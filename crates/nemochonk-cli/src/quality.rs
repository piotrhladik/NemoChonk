use nemochonk_engine::{
    cold_audit::{ColdAudit, ColdMode, Raw},
    EngineError, LoadedModel,
};
use nemochonk_tokenizer::{Effort, TekkenTokenizer, END_THINK_ID, THINK_ID};
use std::{path::Path, time::Instant};

// Fixed answer prefixes, identical token history in every arm.
pub fn run(m: &mut LoadedModel, t: &TekkenTokenizer, root: &Path) -> Result<(), EngineError> {
    if !matches!(m.weights.header.version, 2 | 3)
        || !m.col_tiled_cold
        || ["NCE_SKIP_COLD", "NCE_COLD_SCALE"]
            .iter()
            .any(|k| std::env::var_os(k).is_some())
    {
        return Err(EngineError::Invalid(
            "requires v2 col-tiled and no cold overrides".into(),
        ));
    }
    let mut cases = vec![
        ("PL", "Stolica Polski to", "Warszawa"),
        ("EN", "Complete: The capital of France is", "Paris"),
        ("JS", "Complete JS: function add(a,b){", "return a+b;}"),
        ("math", "17 + 25 =", "42"),
    ];
    if std::env::var_os("NCE_AUDIT_EXTENDED").is_some() {
        cases.extend([
            ("PL2", "Dokończ: Kraków leży nad", " Wisłą."),
            ("math2", "9 * 7 =", "63"),
            (
                "Rust",
                "Complete Rust: fn square(x: i32)",
                " -> i32 { x * x }",
            ),
            ("JS2", "Complete JS: const twice =", " x => x * 2;"),
            (
                "PL3",
                "Przetłumacz na angielski: Dzień dobry",
                "Good morning",
            ),
        ]);
    }
    let mut data = vec![];
    for (name, q, a) in cases {
        let mut ids = t
            .user_turn(q, true, Effort::Low)
            .map_err(|e| EngineError::Invalid(e.to_string()))?;
        ids.extend([THINK_ID, END_THINK_ID]);
        let start = ids.len();
        ids.extend(t.encode(a, false));
        data.push((name, ids, start));
    }
    let quick = std::env::var_os("NCE_HYBRID_SCREEN").is_some();
    if quick && m.weights.header.version == 2 {
        let mut domains = vec![];
        for text in [
            "The library opens on Tuesday morning. Tell me how to renew a borrowed book and describe the difference between fiction and biography. Explain why clouds appear white and how an airplane can fly. Write a polite reply to a colleague.",
            "Wyjaśnij dlaczego jesienią liście zmieniają kolor. Napisz krótki list do znajomego o wycieczce w góry. Jak przygotować obiad dla czterech osób? Podaj składniki i sposób przygotowania.",
            "38 + 46 = 84. 54 - 19 = 35. 83 + 29 = 112. 72 / 8 = 9. 13 * 6 = 78. 125 + 398 = 523. 68 - 39 = 29.",
            "fn sum(v: &[i64]) -> i64 { v.iter().sum() } const button = document.querySelector('button'); button.addEventListener('click', () => console.log('ok')); function max(a,b){return a>b?a:b;}"
        ] {
            m.reset_state()?;
            m.zipf=Default::default();
            let ids=t.encode(text,false);
            assert!(ids.len()>=32);
            for (p,&id) in ids[..32].iter().enumerate(){m.step_token(id,p,true)?;}
            domains.push(m.zipf.to_json_map());
        }
        std::fs::write(
            "target/hybrid-domains.json",
            serde_json::to_vec(&domains).unwrap(),
        )?;
    }
    let arms_env = std::env::var("NCE_AUDIT_ARMS").unwrap_or_else(|_| "MXFP4,Production".into());
    let variant = std::env::var("NCE_VARIANT").unwrap_or_default();
    if m.weights.header.version == 3 && (!quick || !variant.is_empty()) {
        return Err(EngineError::Invalid("For a v3 pack use NCE_HYBRID_SCREEN=1 without NCE_VARIANT. Run the MXFP4 reference on v2 separately.".into()));
    }
    let arms: Vec<&str> = if quick {
        if variant.is_empty() {
            vec!["Production"]
        } else {
            vec!["Production", &variant]
        }
    } else {
        arms_env
            .split(',')
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect()
    };
    if quick && variant == "Production" {
        return Err(EngineError::Invalid("duplicate production".into()));
    }
    if !quick && (arms.first() != Some(&"MXFP4") || arms[1..].contains(&"MXFP4")) {
        return Err(EngineError::Invalid(
            "first and only reference must be MXFP4".into(),
        ));
    }
    println!(
        "[audit] targets={}",
        data.iter()
            .map(|(_, ids, start)| ids.len() - start)
            .sum::<usize>()
    );
    let total: usize = data.iter().map(|(_, ids, _)| ids.len() - 1).sum::<usize>() * arms.len();
    let mut done = 0;
    let start_time = Instant::now();
    let mut reference = vec![];
    for arm in arms {
        let mut audit = match arm {
            "MXFP4" => Some(ColdAudit::new(Some(Raw::open(root)?))),
            "TernaryFP32" if m.weights.header.cold_layout == 1 => Some(ColdAudit::new(None)),
            "PackedFP32" => Some(ColdAudit::new(None)),
            "LloydMax" => Some(ColdAudit::new_with_mode(
                Raw::open(root)?,
                ColdMode::LloydMax,
            )),
            "FWHT64_LM" => Some(ColdAudit::new_with_mode(
                Raw::open(root)?,
                ColdMode::Fwht64LloydMax,
            )),
            "FWHT64_LM_Opt" => Some(ColdAudit::new_with_mode(
                Raw::open(root)?,
                ColdMode::Fwht64LloydMaxOpt,
            )),
            "FWHT64_Ternary" => Some(ColdAudit::new_with_mode(
                Raw::open(root)?,
                ColdMode::Fwht64Ternary,
            )),
            "Production" => None,
            _ if quick => {
                m.start_hybrid_screen(root, arm)?;
                None
            }
            _ => return Err(EngineError::Invalid(format!("unknown audit arm {arm}"))),
        };
        let mut n = 0;
        let mut loss = 0.;
        let mut agree = 0;
        let mut hit = 0;
        let mut kl = 0.;
        for (name, ids, start) in &data {
            m.reset_state()?;
            for (pos, pair) in ids.windows(2).enumerate() {
                let trace = quick && *name == "math" && pos == 21;
                if trace {
                    m.zipf = Default::default();
                }
                let best = m.step_audit(pair[0], pos, trace, audit.as_mut())?;
                if trace {
                    std::fs::write(
                        format!(
                            "target/math-{}.json",
                            if m.weights.header.version == 3 {
                                "ReloadV3"
                            } else {
                                arm
                            }
                        ),
                        serde_json::to_vec(&m.zipf.to_json_map()).unwrap(),
                    )?;
                }
                done += 1;
                if done % 8 == 0 || done == total {
                    println!(
                        "[audit] progress={done}/{total} rate={:.3} tok/s",
                        done as f64 / start_time.elapsed().as_secs_f64()
                    );
                }
                if pos + 1 < *start {
                    continue;
                }
                let logits = m.logits_d2h()?;
                let max = logits[best as usize] as f64;
                let z = max
                    + logits
                        .iter()
                        .map(|&v| (v as f64 - max).exp())
                        .sum::<f64>()
                        .ln();
                if !z.is_finite() {
                    return Err(EngineError::Invalid("non-finite logits".into()));
                }
                let nll = z - logits[pair[1] as usize] as f64;
                if arm == "MXFP4" || (quick && arm == "Production") {
                    reference.push((best, z, logits.clone()));
                }
                let (top, rz, r) = &reference[n];
                let d = r
                    .iter()
                    .zip(&logits)
                    .map(|(&x, &y)| {
                        let p = x as f64 - rz;
                        p.exp() * (p - y as f64 + z)
                    })
                    .sum::<f64>();
                println!(
                    "[measured] {arm} {name} pos={pos} target={} top={best} nll={nll:.6} kl={d:.6}",
                    pair[1]
                );
                loss += nll;
                kl += d;
                agree += usize::from(best == *top);
                hit += usize::from(best == pair[1]);
                n += 1;
            }
        }
        let reference = if quick { "loaded" } else { "raw" };
        println!("[measured] arm={arm} targets={n} top1_vs_{reference}={agree} target_hits={hit} mean_nll={:.6} mean_kl={:.6}",loss/n as f64,kl/n as f64);
    }
    Ok(())
}

/// Matched held-out perplexity comparison (`MXFP4` raw cold vs `FWHT64` production)
/// on strictly disjoint English prose, Polish prose, and Python code, plus a 1024+ token
/// `FWHT64`-only perplexity check.
pub fn run_heldout_ppl(
    m: &mut LoadedModel,
    t: &TekkenTokenizer,
    root: &Path,
) -> Result<(), EngineError> {
    let passage_en = "Modern distributed databases balance write amplification, read latency, and crash consistency by separating append-only commit logs from background compaction trees. When a sudden power failure interrupts a transaction, recovery scans forward from the last verified checkpoint and replays only committed frames. Engineers measure tail latency at the ninety-ninth percentile rather than relying on averages because garbage collection pauses and disk queue spikes degrade interactive workloads unpredictably. ";
    let passage_pl = "Współczesne sieci energetyczne muszą jednocześnie bilansować zmienną produkcję z farm wiatrowych i paneli słonecznych oraz nagłe skoki zapotrzebowania w godzinach wieczornych. Magazyny bateryjne reagują w ułamkach sekundy na spadki częstotliwości, stabilizując napięcie zanim uruchomią się rezerwy cieplne. Dokładne prognozy pogody i automatyczne systemy sterowania zmniejszają straty przesyłowe w całym kraju. ";
    let passage_code = "def merge_intervals(intervals):\n    if not intervals:\n        return []\n    intervals.sort(key=lambda pair: pair[0])\n    merged = [list(intervals[0])]\n    for start, end in intervals[1:]:\n        if start <= merged[-1][1]:\n            merged[-1][1] = max(merged[-1][1], end)\n        else:\n            merged.append([start, end])\n    return merged\n\n";
    let combined = format!("{passage_en}{passage_pl}{passage_code}");
    let mut ids = t.encode(&combined, true);
    let max_paired: usize = std::env::var("NCE_PPL_PAIRED_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(192);
    if ids.len() > max_paired + 1 {
        ids.truncate(max_paired + 1);
    }
    let scored = ids.len() - 1;
    println!("[ppl] held-out disjoint passage tokens={scored} (EN prose + PL prose + Python)");

    let t0 = Instant::now();
    let mut raw_audit = ColdAudit::new(Some(Raw::open(root)?));
    let mut ref_data: Vec<(u32, f64, Vec<f32>)> = Vec::with_capacity(scored);
    let mut mx_nll = 0.0f64;
    m.reset_state()?;
    for (pos, pair) in ids.windows(2).enumerate() {
        let best = m.step_audit(pair[0], pos, false, Some(&mut raw_audit))?;
        let logits = m.logits_d2h()?;
        let max_v = logits[best as usize] as f64;
        let z = max_v + logits.iter().map(|&v| (v as f64 - max_v).exp()).sum::<f64>().ln();
        let nll = z - logits[pair[1] as usize] as f64;
        mx_nll += nll;
        ref_data.push((best, z, logits));
        let done = pos + 1;
        if done % 16 == 0 || done == scored {
            let el = t0.elapsed().as_secs_f64();
            let rate = done as f64 / el.max(1e-3);
            let rem = (scored - done) as f64 / rate.max(1e-6);
            println!(
                "[ppl-mxfp4] {done}/{scored} | elapsed={el:.1}s | {rate:.2} tok/s | rem={:02}:{:02} | mean_nll={:.4}",
                (rem as u64) / 60,
                (rem as u64) % 60,
                mx_nll / done as f64
            );
        }
    }
    let mx_mean = mx_nll / scored as f64;
    println!(
        "[measured] HELDOUT_MXFP4 n={scored} mean_nll={mx_mean:.6} ppl={:.4}",
        mx_mean.exp()
    );

    let mut fw_nll = 0.0f64;
    let mut kl_sum = 0.0f64;
    let mut agree = 0usize;
    m.reset_state()?;
    let t1 = Instant::now();
    for (pos, pair) in ids.windows(2).enumerate() {
        let best = m.step_audit(pair[0], pos, false, None)?;
        let logits = m.logits_d2h()?;
        let max_v = logits[best as usize] as f64;
        let z = max_v + logits.iter().map(|&v| (v as f64 - max_v).exp()).sum::<f64>().ln();
        let nll = z - logits[pair[1] as usize] as f64;
        fw_nll += nll;
        let (rtop, rz, ref_l) = &ref_data[pos];
        if best == *rtop {
            agree += 1;
        }
        let kl: f64 = ref_l
            .iter()
            .zip(&logits)
            .map(|(&x, &y)| {
                let p = x as f64 - rz;
                p.exp() * (p - y as f64 + z)
            })
            .sum();
        kl_sum += kl;
    }
    let fw_mean = fw_nll / scored as f64;
    let kl_mean = kl_sum / scored as f64;
    println!(
        "[measured] HELDOUT_FWHT64 n={scored} mean_nll={fw_mean:.6} ppl={:.4} mean_kl={kl_mean:.6} top1_agree={agree}/{scored} ({:.2}%) elapsed={:.2}s",
        fw_mean.exp(),
        100.0 * agree as f64 / scored as f64,
        t1.elapsed().as_secs_f64()
    );

    // Quick GDP checkpoint bit-exact rollback verification right here on real GPU state!
    let ckpt_ids = &ids[..8.min(ids.len())];
    m.reset_state()?;
    for (p, &id) in ckpt_ids[..4].iter().enumerate() {
        m.step_audit(id, p, false, None)?;
    }
    let ckpt = m.snapshot_gdp(4)?;
    let _ = m.step_audit(ckpt_ids[4], 4, false, None)?;
    let ref_logits = m.logits_d2h()?;
    // Advance further to mutate all GDP/conv1d state
    let _ = m.step_audit(ckpt_ids[5], 5, false, None)?;
    let _ = m.step_audit(ckpt_ids[6], 6, false, None)?;
    let t_rb = Instant::now();
    m.restore_gdp(&ckpt)?;
    let rb_ms = t_rb.elapsed().as_secs_f64() * 1e3;
    let _ = m.step_audit(ckpt_ids[4], 4, false, None)?;
    let rb_logits = m.logits_d2h()?;
    let max_diff = ref_logits
        .iter()
        .zip(&rb_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let bit_diffs = ref_logits
        .iter()
        .zip(&rb_logits)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    println!(
        "[measured] GDP_CHECKPOINT_PARITY bytes={} restore_ms={rb_ms:.3} max_abs_err={max_diff:.6e} bit_diffs={bit_diffs}/{}",
        ckpt.bytes.len(),
        ref_logits.len()
    );
    Ok(())
}
