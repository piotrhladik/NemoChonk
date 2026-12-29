# NemoChonk Engine

Run [Mistral's NemoChonk Nano 95B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) locally on a **Radeon RX 7900 XT and 32 GB of RAM**. Rust coordinates HIP kernels and AVX-512 CPU workers. The server includes a browser control panel and an OpenAI-compatible chat endpoint. Inference requires neither Python nor Node.js.

![NemoChonk control panel showing live memory, decode rate and HTTP requests](docs/assets/control-center.png)

[Windows setup](#windows-11-setup) · [First request](#first-request) · [Benchmarks](docs/BENCHMARKS.md) · [Engine math](docs/MATH_SPEC.md)

## Before you download

| Check | Tested configuration |
|---|---|
| GPU | AMD Radeon RX 7900 XT, 20 GB, gfx1100 |
| CPU | Ryzen 5 7500F with AVX-512F/BW, VNNI and F16C |
| Memory | 32 GB DDR5. Close other memory-heavy apps before loading. |
| SSD | Allow 110 GiB free for the checkout, build, 59 GiB download and 33.53 GiB pack. Keep at least 42 GB free after downloading. Use NTFS. |
| Software | Windows 11 x64, AMD HIP SDK 7.1, Rust MSVC |

The default is 131,072 tokens. A synthetic context sweep reached position 262,143 on this GPU. That checks allocation and execution, not recall across 256K. Cold expert compression changes model quality. See [accuracy, throughput and known failures](docs/BENCHMARKS.md).

## Capabilities & comparison

### What NemoChonk Engine can do today
- **95B-class MoE on a single 20 GiB GPU + 32 GB RAM:** keeps 157 hot `MXFP4` experts/layer on VRAM and 355 cold `FWHT-64` 4-level Lloyd-Max (`2.25 bpw`) experts/layer in host RAM.
- **Agentic coding & native Tekken v15 tool calling:** works with DeepSeek Harness, OpenCode, Claude Code, Cline, and Roo Code (`tools`, `tool_choice`, `role: "tool"`, multipart `content`, SSE `delta.tool_calls`, `reasoning_content` split away from JSON/text `content`, real SSE `usage`, fail-loud malformed tool validation). Verified on a **31-step DeepSeek Harness run** (`29` consecutive `tool_calls`, `8K -> 27.7K` ctx, `41.7-61.7 tok/s`) producing a working calculator (`7/7` JS tests PASS).
- **4 thinking modes (`OFF / LOW / HIGH / MAX`):** `OFF` skips `[THINK]` for instant direct replies; `LOW / HIGH / MAX` stream reasoning into `reasoning_content` and keep `content` clean for JSON/auto-review clients.
- **Long context:** `131,072` default, **`262,144` (`256K`)** verified with flat `17.57 GiB` `DeviceBuf` on RX 7900 XT (`62.23 tok/s @ 2K`, `41.36 tok/s @ 262K`), configurable up to `1,048,576` (`1M`) on `24+ GiB` GPUs. Real-text `45,822`-token needle retrieved verbatim (`140.34 tok/s` prefill, `60.12 tok/s` decode).
- **Multilingual & code:** English, Polish (live UTF-8 streaming for `ą ć ę ł ń ó ś ź ż`), Python/JS/HTML.
- **Not included (scope):** text-only (no vision/image encoder yet), single-stream (`B=1`) decode, no speculative MTP on 20 GiB VRAM.

### Comparison (honest, no fabricated baselines)

| Engine / Format | Pack Size | Hardware Fit | Quality (measured here) | Decode Speed (RX 7900 XT) | Status |
|---|---:|---|---|---|---|
| **NemoChonk `FWHT64-LM` (default)** | `33.53 GiB` (`36.01 GB`) | **1x 20 GiB GPU + 32 GB RAM** | `PPL 6.48` vs `5.74` (`1.128x`, `85.4%` top-1 agree, `n=192`); `88/100` strict smoke; `31`-step agent PASS | **`41.4-62.2 tok/s`** (`262K->2K`); `41.7-61.7 tok/s` real agent | **Default release** |
| Upstream `MXFP4` (`NemoChonk-Nano-95B`) | `~59 GiB` (`63.3 GB` raw) | Needs `>64 GiB` VRAM / unified RAM | `PPL 5.74` reference (`n=192`); `--quality-ab` `NLL 2.18` | N/A (does not fit 20 GiB VRAM + 32 GB RAM) | Reference weights |
| Legacy `v2 Ternary` (`g64`, removed) | `35.34 GiB` | 1x 20 GiB GPU + 32 GB RAM | `--quality-ab` `NLL 3.58` vs `2.82` (`FWHT64`) | Superseded | Removed |
| Experimental `CPTC v3` (removed) | `31.36 GiB` | 1x 20 GiB GPU + 32 GB RAM | `0/2` calculator gate (planning prose leak) | `136 us` vs `25 us` hot-expert probe | Removed |
| `llama.cpp` + Unsloth `UD-Q2_K_XL` | `~35.7 GiB` GGUF (`~38.3 GB`) | Community GGUF ecosystem | *Not measured locally* | *Not measured locally (no 95B GGUF on disk)* | External alternative |

*Note on external comparisons:* We do not substitute smaller 30B/35B `llama.cpp` runs or cite unverified community `tok/s` as a head-to-head against 95B. See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for raw logs and how to reproduce every local number.

## Windows 11 setup

Use **PowerShell**. Install [Git for Windows](https://git-scm.com/downloads/win), [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) with **Desktop development with C++** and a Windows SDK, [Rustup](https://rustup.rs/) with the default stable x64 MSVC toolchain, and [AMD HIP SDK for Windows](https://www.amd.com/en/developer/resources/rocm-hub/hip-sdk.html) **7.1** with a compatible Radeon driver. Install [Python](https://www.python.org/downloads/windows/) with the Windows launcher for the download step. Reopen PowerShell after installation.

### 1. Get the code and official weights

```powershell
git clone https://github.com/piotrhladik/NemoChonk.git
cd NemoChonk
cargo --version
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U huggingface_hub
.\.venv\Scripts\hf.exe download mistralai/NemoChonk-Nano-95B-A7B-Preview --revision 001e8a39c5a0559a4da5683056bcc5547f0a2a18 --local-dir nemochonk_raw
```

[Official model files](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/001e8a39c5a0559a4da5683056bcc5547f0a2a18) · [Model license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md) · [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)

If prompted for access, sign in with `.\.venv\Scripts\hf.exe auth login` and retry the download. Never put a token in the script. Already have the four consolidated shards, index and tekken.json? Skip the Python commands and append `-RawDir "D:\models\nemochonk_raw"` to the setup command below, replacing the example path.

### 2. Build and pack once

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1 -Verify
```

Setup builds the locked release workspace excluding the optional bench harness, checks the runtime DLLs, packs 157 GPU and 355 CPU experts per layer using the shipped routing histogram, checks sampled tensors against the originals and installs the tokenizer. It reuses an existing pack. Keep the originals for verification. A failed initial conversion leaves a .partial file for inspection. Move that file elsewhere before retrying.

**Reproduction check.** On the tested Windows machine the four shards produced 30,777 entries in 4 min 9 s. The fresh pack and reference file were byte-identical by SHA-256. Other builds or hardware may produce different results. To check your file:

```powershell
Get-FileHash .\models\nemochonk-nano-95b-fwht64.nchonk -Algorithm SHA256
# Reference: F0F313701E6709D03A2A8E457807077EE5EF82DDAE6A250924815FA31044ADEB
```

### 3. Start the server

```powershell
.\run.bat
```

Keep this terminal open. Wait for **Control Console Ready**, then open [the control panel](http://127.0.0.1:8080/) if it did not open automatically. Click **Ping API** to generate a response. Select **Connect** for client configuration. The console is a control panel, not a chat window. Stop with Ctrl+C before starting another instance. For terminal chat instead, run `.\run.bat -Chat`.

## First request

In a second PowerShell window:

```powershell
$body = @{
  model = "nemochonk-nano-95b-fwht64"
  messages = @(@{role="user"; content="Reply with just the word READY."})
  thinking_mode = "off"
  temperature = 0
  max_tokens = 32
  stream = $false
} | ConvertTo-Json -Depth 6
$r = Invoke-RestMethod -Uri "http://127.0.0.1:8080/v1/chat/completions" -Method Post -ContentType "application/json" -Body $body
$r.choices[0].message.content
$r.usage
```

Check for an HTTP success, a nonempty answer and token counts. Wording and speed can vary. For a tool and cache test, run `py scripts/live_tool_roundtrip.py` from the repository root against a fresh server. Tools run in the client. The server validates complete arguments before sending each call in UTF-8 fragments. Join by index before parsing. The unauthenticated API binds to loopback by default. Keep it private.

## Troubleshooting

- **Missing hipcc or DLL**. Check `$env:HIP_PATH` points to the SDK root, normally `C:\Program Files\AMD\ROCm\7.1`, then rerun setup. Build on the target machine because the CPU build uses native instructions.
- **Missing tokenizer**. Place the matching `tekken.json` in `models\` beside the pack. Run `.\target\release\nemochonk-cli.exe doctor` to check the model header and hardware.
- **Out of memory**. Close other GPU applications. Try `.\run.bat -MaxCtx 32768`. A VirtualLock warning means Windows may page the weights. A disk warning after packing concerns space for another build.
- **Port busy**. Run `.\run.bat -Port 8081` and update your API URL.

## Optional accelerated prefill on RDNA 3

For long prompts on the tested RX 7900 XT, set the environment variable before launching the server. Use the same switch for `--chat` and `--prompt`. Keep the model and tokenizer from setup.

```powershell
$env:NCE_PAIR_JOBS = "1"
.\target\release\nemochonk-cli.exe --model models\nemochonk-nano-95b-fwht64.nchonk --graph-segments 4 --max-ctx 131072 --serve
```

Look for `[prefill] window=true paired=true`. Each full 4096-token block shares expert weights between two consecutive windows. The engine selects smaller windows for the uncached remainder. The switch leaves single-token generation unchanged. To restore the original scheduler, stop the server, run `Remove-Item Env:NCE_PAIR_JOBS` in the same shell and restart.

[measured] On the 8192-token benchmark the same loaded model processed 938.48 tokens/s with single windows and 1090.31 tokens/s with paired windows (+16.2%). See [paired measurements and quality checks](docs/BENCHMARKS.md#paired-prefill-and-prefix-reuse) for the comparison, limitations and test commands. Use HIGH for tasks involving arithmetic. Even a short, deterministic answer can be wrong.

## How it works

1. **Output-side `FWHT-64` on cold `w2` (`col-tiled`):** Rotating columns in the output domain lets us skip `82.5%-87.6%` exact `ReLU^2` zero neurons **with zero numerical error**, applying one `768`-dim inverse transform (`4,608` add/sub + `768` mul) per MoE layer.
2. **Compute-to-Data 1.5 KB PCIe latent dispatch:** Instead of PCIe weight streaming, the GPU exchanges a single `fp16` latent vector + expert IDs over a pinned mapped mailbox with a physical-core AVX-512 VNNI (`vpshufb` + `vpdpbusd`) pool overlapping GPU GDP/MQA mixer execution.
3. **Dynamic segmented `hipGraph` (`4K..1M` configurable):** Verified flat VRAM up to **`262,144` (`256K`)** (`17.57 GiB` on RX 7900 XT, `pos=262143 ok=true`).
4. **Bit-exact GDP turn-boundary checkpointing:** `30.19 MiB` snapshots restore 32-layer recurrent state in `14.15 ms` with `0/262144` differing bits.

```mermaid
flowchart TD
    U[User / OpenAI Client] -->|HTTP SSE / JSON| S["axum serve (bg tokio thread)"]
    S -->|mpsc EngineJob| G["Core 0 GPU Thread (LoadedModel)"]
    G -->|HIP Graph N=4| VRAM["RX 7900 XT (17.57 GiB @ 256K)"]
    VRAM -->|1.5 KB latent + cold IDs| MB["Pinned Mapped Mailbox"]
    MB <-->|AVX-512 VNNI + Zero-Skip w2| CPU["Physical-Core Pool (cores 1..N-1)"]
    CPU <--> RAM["16.38 GiB Host Bank (FWHT64-LM)"]
```

### Portability

| Platform / Arch | Hardware Example | Build Method | Status |
|---|---|---|---|
| **Windows 11 + ROCm 7.1 (`gfx1100`)** | RX 7900 XT (`19.98 GiB`) | Default (`cargo build --release`) | **[Verified on silicon]** |
| **Linux + ROCm (`gfx1100`)** | RX 7900 XT (`19.98 GiB`) | `./run.sh` (`mlock`, `sched_setaffinity`, `/opt/rocm`) | [Source supported, seeking community test] |
| **RDNA3.5 (`gfx1151`)** | Strix Halo Radeon 8060S | `NCE_OFFLOAD_ARCHES=gfx1151`, `--hot-experts 512` | [Compiled cleanly, seeking community silicon test] |
| **RDNA4 (`gfx1201`)** | RX 9070 XT (`16 GiB`) | `NCE_OFFLOAD_ARCHES=gfx1201`, `--hot-experts 105` | [Compiled cleanly, seeking community silicon test] |
| **NVIDIA CUDA (`sm_89` / `sm_90`)** | RTX 4090 / 5090 / DGX Spark | `HIP_PLATFORM=nvidia CUDA_ARCH=sm_89` | **[Source-ported / experimental, untested on silicon (`nvcc` absent on build host)]** |
| **macOS (Metal)** | Apple Silicon | Not supported | Out of scope |

---

## Benchmarks and verification

The Windows release tests require the local pack and tokenizer from setup. Stop the server first so the tests can use the GPU and host memory.

```powershell
cargo test --locked --release --workspace --exclude bench-harness
```

The screenshot shows a one-token connectivity check. Use the longer runs below to compare throughput. The rate bars are relative to the highest observed rates since the page opened.

See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for measurements and [docs/MATH_SPEC.md](docs/MATH_SPEC.md) for equations.

- [Lean source](proofs/NemoChonkInvariants.lean) is uncompiled here. The separate [SymPy checks](scripts/verify_math_spec.py) passed 7/7. These checks cover selected equations, not correctness of the complete engine.
- **Synthetic KV `256K` (`262,144`) Context Sweep (RX 7900 XT):** `2K: 62.23`, `32K: 61.57`, `64K: 60.45`, `130K: 51.21`, **`262K: 41.36 tok/s`** (`0` faults @ 262K, flat **`17.57 GiB`** `DeviceBuf`, `pos=262143 ok=true`).
- **Matched Held-Out Perplexity (`n=192`, EN + PL + Python):** raw MXFP4 cold experts `PPL=5.74` vs `FWHT64` `PPL=6.48` (`1.128x`), `top-1 agree = 164/192 (85.42%)`, `KL=0.1661`.
- **Real-Text `45,822`-Token Needle (`scripts/needle_32k.py`):** Exact `AMBER-FJORD-9184-POLSKA` (`~5%` depth, `140.34 tok/s` prefill, `60.12 tok/s` decode, `326.77 s`).
- **Local smoke suite** scored **88/100** after strict math rescoring (25/35 math, 35/35 small Python tasks, 14/15 English, 14/15 Polish). The [archived answers and scoring notes](docs/BENCHMARKS.md) explain the change from 90. This is a project-specific regression set. The offline rescore does not execute generated code.
- **Release Sanity Audit (`OFF / LOW / HIGH / MAX`):** `8/9 PASS` ([release_sanity_audit.md](docs/benchmarks/release_sanity_audit.md)); all 4 thinking modes answered `17*23+19*13=638` cleanly on natural EOS; `polish_diacritics` looped self-correcting its pangram under `temp=0` and hit `256` tokens (reported honestly as `FAIL`).

### Limitations
1. **External baseline.** No matched 95B comparison with llama.cpp has been run.
2. **Non-Admin memory locking (`os error 1314` / `RLIMIT_MEMLOCK`):** Without elevated privilege, the `16.38 GiB` host bank is not physically pinned; `process_faults` include soft faults.
3. **Single-depth `45.8K` needle:** Tested at `~5%` depth, not a `10%/50%/90%` sweep.
4. **NVIDIA CUDA backend untested:** Portability shims (`nce_sleep_hint`, `nce_shfl*`, `nce_ballot`, PTX sys atomics) exist in `engine_kernels.hip` and `hybrid.hip`, but `nvcc` was not present on this AMD-only host.
5. **Prefill wall time.** The 45.8K retrieval run took 5.45 minutes. Longer prompt latency is unverified.

### Licensing
- **Engine source code:** MIT License (see [LICENSE](LICENSE)).
- **Model weights:** NOT redistributed here; governed by the **Mistral 5 Ecosystem Open-Weight License**.
