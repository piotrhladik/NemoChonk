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
