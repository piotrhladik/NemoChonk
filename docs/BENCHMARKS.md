# NemoChonk Engine Benchmarks

Hardware: Windows 11 Pro | AMD Radeon RX 7900 XT (20 GB GDDR6, `gfx1100`, ROCm 7.1) | Ryzen 5 7500F (6C/12T, AVX-512F/BW/VNNI, F16C) | 32 GB DDR5-6000 | PCIe 4.0 x16.
Default model: `models/nemochonk-nano-95b-fwht64.nchonk` (`36,005,498,649` B, `157` hot MXFP4 / `355` cold FWHT64-LM `g64`, `17,588,551,680` B RAM cold bank, `18,255,444,680` B `DeviceBuf` @ 131K).

## 1. Local 100-question smoke test (`scripts/eval_100q.py`)

Run against live `http://127.0.0.1:8080/v1/chat/completions` (`direct=true`, `reasoning_effort=low`, `temperature=0.0`, `seed=42`).
*Scope note:* These are compact deterministic smoke/unit tasks (averaging ~35-40 tokens per question), NOT full HumanEval or MATH-500.
[Original responses and historical grades](benchmarks/eval_100q_fwht64.json). The original scorer counted any occurrence of the expected integer and reported 90/100. Strict offline rescoring requires the entire trimmed math response to equal the answer. Two prior passes failed. Item m22 returned a correct calculation with extra text, and m24 had the expected digit in a denominator but gave the wrong answer. All 65 non-math grades were retained. No model regeneration or Python execution was used for rescoring.

```powershell
py scripts/eval_100q.py --rescore docs/benchmarks/eval_100q_fwht64.json
```

Safety: full live runs of eval_100q.py and release_sanity_audit.py execute model-generated Python. A subprocess is not a sandbox. Both require explicit `--allow-code-execution` and should only be used in a disposable isolated environment without credentials or access to personal files.

| Domain | Verifier | Passed / Total | Accuracy |
|---|---|---:|---:|
| Math & Logic | Exact numeric / `YES`/`NO` | `25 / 35` | `71.4%` |
| Coding (Python) | Subprocess unit test execution | `35 / 35` | `100.0%` |
| English Factual / Instruction | Case-insensitive regex search | `14 / 15` | `93.3%` |
| Polish Factual / Instruction | Case-insensitive regex search | `14 / 15` | `93.3%` |
| **Total** | | **`88 / 100`** | **`88.0%`** |

`[measured]` Wall-clock time: `56.7s` (`1.76 q/s`). Live `/api/metrics` after 107 requests: `prefill_tok_s=144.86`, `decode_tok_s=77.10`, `process_faults=2`, `vram_bytes=18255444680`.

Failed items (raw, unmodified):
- `math`: `m02` (`'55'`), `m03` (`'1023'`), `m13` (`'81'`), `m14` (`'13'`), `m18` (`'25'`), `m22` (`2^6 = 64`), `m24` (`(19 - 3*5)/2 = 4`), `m25` (`'2'`), `m31` (`'40'`), `m35` (`'11'`). Note: `direct=true` disables chain-of-thought.
- `en`: `e05` (`'6'`).
- `pl`: `p07` (`'120'`).

## 2. Matched Held-Out Perplexity (`MXFP4` vs `FWHT64`, `n=192` Tokens)

Strictly disjoint passage combining English technical prose, Polish prose, and Python code (`--heldout-ppl G:\nemochonk_raw --debug-sync`).
Raw runtime logs are kept locally.

| Arm | Tokens | `mean_NLL` | `PPL = exp(NLL)` | `mean_KL(MXFP4 \|\| arm)` | `top-1` Agree vs MXFP4 |
|---|---:|---:|---:|---:|---:|
| **Raw `MXFP4` cold experts** | `192` | `1.747711` | `5.7414` | `0.000000` | `192/192` (`100.00%`) |
| **`FWHT64-LM` Prod (`2.25 bpw` cold)** | `192` | `1.868433` | `6.4781` | `0.166089` | **`164/192` (`85.42%`)** |

`[measured]` Delta vs the same engine using original MXFP4 cold expert weights: `+0.120722` NLL (`1.128x` perplexity ratio).
`[measured]` GDP Turn-Boundary Checkpoint Parity (`31,653,888 B = 30.19 MiB`, 32L state + conv1d): **`restore_ms=14.151`, `max_abs_err=0.000000e0`, `bit_diffs=0/262144`**.

## 3. Real-Text 45.8K Needle-in-a-Haystack (`scripts/needle_32k.py`)

Constructed from real repository Markdown documentation (`118,144` chars), needle `AMBER-FJORD-9184-POLSKA` placed at char offset `6,106` (~5% depth, far outside the 2,048-token local window).
Raw outputs: [needle_32k_fwht64.json](benchmarks/needle_32k_fwht64.json).

| Metric | Value (`[measured]`) |
|---|---|
| Exact match | `True` (`'AMBER-FJORD-9184-POLSKA'`) |
| Prompt tokens | `45,822` |
| Total wall-clock elapsed | `326.77 s` |
| Prefill throughput | `140.34 tok/s` |
| Decode throughput | `60.12 tok/s` |
| `DeviceBuf` VRAM | `18,255,444,680` B (`18.255 GB`) |
| Process faults delta | `16,826` (includes soft faults) |

Linear prefill wall-clock expectations from measured `~115-140 tok/s` (C32):
- `6K` tokens: `~43-53 s` (`53.11 s` `[measured]` on `6,108` needle)
- `32K` tokens: `~3.8-4.6 min` (`45.8K` took `326.77 s = 5.45 min` `[measured]`)
- `130K` tokens: `~15.5-19 min` (linear extrapolation, not yet end-to-end prefilled)
- *Depth caveat:* Verified at a single depth (`~5%`, char offset `6,106`), not across a `10%/50%/90%` sweep.

## 4. Context Sweep (Synthetic KV, `FWHT64` Live `2K -> 262K` `[measured]`)

| Context Pos | `FWHT64` @ `max_ctx=262144` (`tok/s`) | `dsa_index_ms` | `mqa_attn_ms` | `decode_faults` | `DeviceBuf` |
|---:|---:|---:|---:|---:|---|
| `2,048` | `62.23` | `0.9715` | `1.2415` | `23` | `17.57 GiB` (`18,862,725,984 B`) |
| `32,768` | `61.57` | `2.0682` | `1.3500` | `0` | `17.57 GiB` (constant) |
| `65,536` | `60.45` | `3.4031` | `1.5105` | `0` | `17.57 GiB` (constant) |
| `130,000` | `51.21` | `6.0801` | `1.4285` | `1` | `17.57 GiB` (constant) |
| **`262,000`** | **`41.36`** | **`11.1558`** | **`1.2873`** | **`0`** | **`17.57 GiB` (`pos=262143 ok=true`)** |

Earlier `max_ctx=131072` sweep (`FWHT64` vs experimental `CPTC v3`): `2K 55.96 / 58.87`, `32K 54.73 / 55.85`, `64K 51.08 / 52.71`, `130K 45.07 / 44.70 tok/s`.

## 4b. Release Sanity Audit (`OFF / LOW / HIGH / MAX` Thinking + PL/EN/Code/Cancel)

Raw untruncated transcripts: [release_sanity_audit.md](benchmarks/release_sanity_audit.md).
- **`8/9 PASS`** on live `nemochonk-cli serve` (`--max-ctx 262144`): `thinking_off_direct` (`Paris`, `stop`), `math_17x23_19x13_{off,low,high,max}` (all 4 hit exact `638` with clean `[/THINK]` and natural EOS, `58.1-62.9 tok/s`), `python_fib_exec` (`PY_OK`, `63.8 tok/s`), `multiturn_recall` (`FALCON-7429`, `73.5 tok/s`), `cancel_and_recover` (stopped at `106` tok, recovered `'RECOVERED'`).
- Honest `FAIL`: `polish_diacritics` emitted clean UTF-8 Polish (`Gdańsk, Gdynia, Szczecin`, zero `Wojtek`, zero `U+FFFD`) but looped self-correcting its pangram attempt under `temp=0` and hit `max_tokens=256`.

## 5. `FWHT64` vs `v2 Ternary` vs `MXFP4` Reference (`--quality-ab`)

| Arm | `top1_vs_raw` | `target_hits` | `mean_nll` | `mean_kl` | `PL pos=21` (`Warszawa`) |
|---|---:|---:|---:|---:|---|
| `MXFP4` ref | `10/10` | `5/10` | `2.181393` | `0.000000` | `top=2655`, `nll=0.082`, `kl=0.000` |
| `v2 Ternary` (Codex) | `7/10` | - | `3.577335` | `0.997230` | `top=152574`, `kl=5.790` |
| `LloydMax` (no FWHT) | `4/10` | `4/10` | `3.487239` | `0.924220` | `top=2655`, `kl=1.522` |
| **`FWHT64-LM` Prod** | **`8/10`** | **`5/10`** | **`2.821443`** | **`0.261111`** | **`top=2655`, `nll=1.096`, `kl=0.796`** |

## 6. `llama.cpp` Vulkan Baseline Status

`[measured]` Disk check on `C:` and `G:`:
- Binary found: `G:\llama-qwen4\llama-bench.exe` and `llama-server.exe`.
- Comparable `NemoChonk-Nano-95B` GGUF on disk: **NONE** (only 4B-35B GGUFs such as `Qwen4-35B-A3B`, `Qwen3.8-27B`, `Muse-Glimmer-1.5-30B`, `gpt-oss-20b` are present).
- Per project anti-hype discipline, no unmatched 35B speed is substituted as a 95B head-to-head.
## 7. HTTP tool and cache test

[measured] Separate HTTP check on FWHT64 with 32768 context and four graph segments. Run scripts/live_tool_roundtrip.py against a fresh server. HIGH, greedy, seed 42. The first three requests used SSE and the fourth used JSON. Reasoning was omitted from history. The read function used fixture responses only.

| Result | Prompt | Reused | Generated | Decode tok/s |
|---|---:|---:|---:|---:|
| read alpha.txt | 82 | 0 | 43 | 55.05 |
| read beta.txt | 117 | 82 | 141 | 53.52 |
| WAVE-729 | 158 | 117 | 81 | 57.51 |
| WAVE-729 | 170 | 158 | 111 | 54.57 |

[measured] Both JSON arguments parsed and no tested control markers leaked. Release workspace excluding bench-harness passed 34 tests, zero compiler warnings. The live client did not exercise a multi-kilobyte call. UTF-8 argument splitting was tested in Rust.

## 8. Synthetic 28K diagnostic

[measured] Run `nemochonk-cli --profile-components --profile-28k --max-ctx 32768 --graph-segments 8`. Fixed synthetic KV, 16 measured tokens. Graph median 14.2398 ms/token, ready CPU replay 12.9501, pre-acknowledged GPU pass 13.1346. Exposed CPU delta 1.2897 ms, ready minus pre-acknowledged -0.1844 ms. This negative difference cannot resolve PCIe or host costs. Process fault deltas 161/0/0 include soft faults. No hard paging time measured.

[measured] Separate synchronized medians in ms per token. Dense/shared 3.3117, GDP 5.4115, hot W1/W2 2.3021/0.5213, MQA 3.7974, CPU 5.0395, routing/up 6.8021, output head 1.0155. Isolated DSA 1.9884 and attention 1.0800 ms. Timings overlap and include instrumentation. Hot sparsity 87.4640%, L05 16 samples, zero differing outputs. This is not a trace of a client conversation. No kernel optimization was selected.

## 9. End-to-End Agentic Test (DeepSeek Harness, 31 Steps)

`[measured]` Executed after commit `099a00b` (removing `CALL_ID_ID` from Tekken v15 prompt history per `mistral-common 1.13.1` and failing loud on malformed native tool calls) using `dsh --profile headless` against live `nemochonk-cli serve` (`--max-ctx 131072 --graph-segments 4`, `FWHT64`) in an empty directory with the prompt `"witaj przeanalizuj pliki projektu i napisz ladny animowany kalkulator w htmlu"`:
- Exit code `0` (`19m35s` wall-clock), **31 steps** (`chatcmpl-1` .. `chatcmpl-31`), **29 `tool_calls` steps**, zero false `stop` drops.
- Context grew from `8,069` to `27,671` tokens (`chatcmpl-4`: `g=6,260 @ 54.3 tok/s`; `chatcmpl-5`: `g=12,587 @ 49.7 tok/s`; `chatcmpl-31`: `p=27,671, g=3,718, pre=131.3 tok/s, dec=47.9 tok/s`).
- Prefill across the run: `103.3-156.7 tok/s` (excluding `chatcmpl-4` outlier `56.4 tok/s`); decode: `41.7-61.7 tok/s`.
- Output: standalone animated `index.html` (`6,301 B`, `227` lines) with keyboard support, `prefers-reduced-motion`, and division-by-zero handling (`'Błąd'`).
- Functional verification in Node `vm`: **`7/7 PASS`** (`7+5=12`, `10-3=7`, `6*7=42`, `15/4=3.75`, `8/0=Błąd`, `2.5+1.25=3.75`, `5.2.3+1=6.23`).
- Caveat: Inside DSH, the model skipped Playwright execution due to an npm `EPERM` error; JavaScript logic was verified afterward in Node.
- Release workspace tests (`cargo test --release --workspace --exclude bench-harness`): **`35/35 PASS`, `0` warnings**.
