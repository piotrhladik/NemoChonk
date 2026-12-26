# NemoChonk-Nano-95B-A7B-Preview - Verified Architecture & Tensor Audit

> Source: Official Hugging Face repository `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`sha: 001e8a39c5a0559a4da5683056bcc5547f0a2a18`).  
> Method: Metadata-only HTTP Range requests on all 4 safetensors JSON headers (`60,861` tensors total) + `params.json` + `README.md`. Zero weight bytes downloaded.  
> Verification script: [audit_metadata.py](../scripts/audit_metadata.py).  
> Evidence tag: All shapes, dtypes, tensor counts, and byte counts are `[measured]` from shard headers unless explicitly marked `[inferred]`.

---

## 1. High-Level Checkpoint Summary `[measured]`

| Metric | Value |
| --- | --- |
| Total safetensors shards | 4 (`19.997 + 19.976 + 19.997 + 3.314 GB`) |
| Total safetensors payload | `63,283,851,710 B` (`63.284 GB` / `58.938 GiB`) |
| Total tensors | `60,861` (`U8`: 59,392, `BF16`: 1,328, `F32`: 141) |
| Total parameters (incl. vision + MTP) | `100,162,354,911` (`100.162 B`) |
| Vision encoder + projector | `1,669,615,616` (`1.670 B`, `3.339 GB` BF16) |
| Main text backbone (excl. vision, excl. MTP) | `95,192,439,007` (`95.192 B`) |
| MTP layer (`mtp_layers.0.*`, depth=3) | `3,300,300,288` (`3.300 B`; `3.221 B` routed experts) |
| Vocab size / Embed & LM head (untied) | `262,144 × 3,072` each (`0.805 B` each, `BF16`) |
| Hidden dim (`dim`) | `3,072` |
| Max context length | `1,048,576` tokens (NoPE; `nope: "nope"`) |
| FFN activation | `squared_relu` (`clamp_scale = 16.0`) - **2 matrices (`w1`, `w2`), NO `w3` gate** |

### Hybrid Layer Pattern (72 sublayers packed into 44 safetensors layer indices)

`hybrid_layer_pattern` (`len = 72`):
```
M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-
```
Sublayer counts: `M = 32` (GDP linear attention), `E = 28` (Latent Shortcut MoE), `* = 8` (Sparse MQA + DSA indexer), `- = 4` (dense FFN). Total = `72`.

In the safetensors checkpoint, mixer+MoE pairs share a single layer index (`44` layer indices in `0..=71`):

| Count | Signature | Layer Indices |
| ---: | --- | --- |
| 4 | Dense FFN only (`-`) | `[1, 3, 69, 71]` |
| 12 | GDP Mixer only (`M`) | `[0, 2, 4, 11, 20, 29, 38, 47, 56, 63, 68, 70]` |
| 20 | GDP Mixer + Shortcut MoE (`M`+`E`) | `[7, 9, 14, 16, 18, 23, 25, 27, 32, 34, 36, 41, 43, 45, 50, 52, 54, 59, 61, 66]` |
| 8 | Sparse MQA + DSA Indexer + Shortcut MoE (`*`+`E`) | `[5, 12, 21, 30, 39, 48, 57, 64]` |

Note: Checkpoints store dense quantized projections as `BF16` weights paired with `F32` block-32 `qscale_weight` tensors (for `fp8_e4m3` training/serving). Routed experts are already packed as `MXFP4` (`U8` packed nibbles + `U8` E8M0 block-32 scales).

---

## 2. Exact Tensor Specs

### 2.1 All 28 LatentMoE Layers (`layers.{5,7,9,12,14,16,18,21,23,25,27,30,32,34,36,39,41,43,45,48,50,52,54,57,59,61,64,66}`) `[measured]`

Hyperparameters: `num_experts = 512`, `num_experts_per_tok = 10`, `expert_latent_dim = 768`, `expert_hidden_dim = 4096`, `num_shared_experts = 1`, `routed_scale = 3.16`, `renorm_strategy = "NORMALIZED_SIGMOID"`, `expert_latent_rms_norm = true`, `shortcut_moe_pos1 = true`, `ffn_type = "squared_relu"`.

| Tensor (per layer) | Count | Dtype | Shape | Bytes (1 layer) | Bytes (28 layers) |
| --- | ---: | --- | --- | ---: | ---: |
| `shortcut_moe_pre_norm.weight` | 1 | BF16 | `[3072]` | 6,144 | 172,032 |
| `shortcut_moe_reader.read_logit` | 1 | BF16 | `[3]` | 6 | 168 |
| `gate.weight` | 1 | BF16 | `[512, 3072]` | 3,145,728 | 88,080,384 |
| `router_biases` | 1 | F32 | `[512]` | 2,048 | 57,344 |
| `routed_expert_down_proj.weight` | 1 | BF16 | `[768, 3072]` | 4,718,592 | 132,120,576 |
| `routed_expert_norm.weight` | 1 | BF16 | `[768]` | 1,536 | 43,008 |
| `routed_expert_up_proj.weight` | 1 | BF16 | `[3072, 768]` | 4,718,592 | 132,120,576 |
| `experts.{0..511}.w1.weight` | 512 | U8 (FP4×2) | `[4096, 384]` | 805,306,368 | 22,548,578,304 |
| `experts.{0..511}.w1.weight_scale` | 512 | U8 (E8M0) | `[4096, 24]` | 50,331,648 | 1,409,286,144 |
| `experts.{0..511}.w2.weight` | 512 | U8 (FP4×2) | `[768, 2048]` | 805,306,368 | 22,548,578,304 |
| `experts.{0..511}.w2.weight_scale` | 512 | U8 (E8M0) | `[768, 128]` | 50,331,648 | 1,409,286,144 |
| `shared_experts.w1.weight` | 1 | BF16 | `[4096, 3072]` | 25,165,824 | 704,643,072 |
| `shared_experts.w1.qscale_weight` | 1 | F32 | `[4096, 96]` | 1,572,864 | 44,040,192 |
| `shared_experts.w2.weight` | 1 | BF16 | `[3072, 4096]` | 25,165,824 | 704,643,072 |
| `shared_experts.w2.qscale_weight` | 1 | F32 | `[3072, 128]` | 1,572,864 | 44,040,192 |
| `ffn_norm.weight` | 1 | BF16 | `[3072]` | 6,144 | 172,032 |
| `ffn_connection.{reader,writer}.*` | 3 | BF16 | `[3]` | 18 | 504 |

**Exact single routed expert dimensions & size `[measured]`:**
- Logical params: `4096 × 768` (`w1`) + `768 × 4096` (`w2`) = **`6,291,456` params**.
- Packed `MXFP4` (`4.25 bpw`, block-32 E8M0 scale): `1,671,168 B (w1)` + `1,671,168 B (w2)` = **`3,342,336 B` (`3.1875 MiB`)**.
- Packed `2.25-bit` cold RAM representation (`2.25 bpw`): **`1,769,472 B` (`1.6875 MiB`)**.
- All 28 layers × 512 experts = `14,336` routed experts = **`90,194,313,216` params** (`47.916 GB` / `44.625 GiB` in MXFP4).
- Plus 1 MTP layer (`mtp_layers.0`) holds another `512` routed experts = `3,221,225,472` params (`1.711 GB` / `1.594 GiB` MXFP4).

### 2.2 All 32 GDP Linear-Attention Mixer Blocks (`Gated DeltaProduct`) `[measured]`

Hyperparameters: `n_qk_heads = 24`, `n_v_heads = 24`, `qk_head_dim = 128`, `v_head_dim = 64`, `conv_kernel_size = 4`, `output_gate = "mamba2"`, `num_householder = 3`.

| Tensor (per layer) | Dtype | Shape | Bytes (1 layer) | Bytes (32 layers) |
| --- | --- | --- | ---: | ---: |
| `attention.wq.weight` | BF16 | `[3072, 3072]` | 18,874,368 | 603,979,776 |
| `attention.wk.weight` | BF16 | `[9216, 3072]` (`3 × 24 × 128`) | 56,623,104 | 1,811,939,328 |
| `attention.wv.weight` | BF16 | `[4608, 3072]` (`3 × 24 × 64`) | 28,311,552 | 905,969,664 |
| `attention.wo.weight` | BF16 | `[3072, 1536]` (`24 × 64`) | 9,437,184 | 301,989,888 |
| `attention.wo_gate.weight` | BF16 | `[1536, 3072]` | 9,437,184 | 301,989,888 |
| `attention.w_beta.weight` | BF16 | `[72, 3072]` (`3 × 24` Householder β) | 442,368 | 14,155,776 |
| `attention.w_decay.weight` | BF16 | `[24, 3072]` | 147,456 | 4,718,592 |
| `attention.q_conv1d.weight` | BF16 | `[3072, 4]` | 24,576 | 786,432 |
| `attention.k_conv1d.weight` | BF16 | `[9216, 4]` | 73,728 | 2,359,296 |
| `attention.v_conv1d.weight` | BF16 | `[4608, 4]` | 36,864 | 1,179,648 |
| `attention.o_norm.weight` | BF16 | `[1536]` | 3,072 | 98,304 |
| `attention.decay.A_log` / `dt_bias` | BF16 | `[24]` each | 96 | 3,072 |

Notice why `wk = 9216 = 3 × 3072`, `wv = 4608 = 3 × 1536`, and `w_beta = 72 = 3 × 24`: **`num_householder = 3`** generates 3 key vectors, 3 value vectors, and 3 β step-sizes per head per token to perform 3 rank-1 Householder delta updates on the recurrent matrix state!

**GDP recurrent state per sequence slot `[measured from dims]`:**
- Matrix state per layer: `[n_v_heads=24, qk_head_dim=128, v_head_dim=64]` = `196,608` elements/layer.
  - Across 32 layers: `6,291,456` elements = **`24.00 MiB` (FP32)** or **`12.00 MiB` (FP16/BF16)**.
- Depthwise `conv1d` state (`kernel_size - 1 = 3`): `(3072 + 9216 + 4608) × 3 = 50,688` elements/layer.
  - Across 32 layers: `1,622,016` elements = **`3.09 MiB` (FP16/BF16)**.
- **Total GDP state per slot:** **`27.09 MiB`** (FP32 matrix + FP16 conv) - constant with context length!

### 2.3 All 8 Sparse MQA Attention + DSA Indexer Blocks (`layers.{5,12,21,30,39,48,57,64}`) `[measured]`

Hyperparameters: `n_heads = 16`, `n_kv_heads = 1`, `head_dim = 256`, `nope`, DSA `topk = 2048`, `indexer.n_heads = 4`, `indexer.head_dim = 128`, `fp8_indexer = true`, `fp8_kv_cache = true`, `sharing = "full"` on all 8 layers.

| Tensor (per layer) | Dtype | Shape | Bytes (8 layers, BF16 weights) |
| --- | --- | --- | ---: |
| `attention.wq.weight` (+ qscale) | BF16 (+F32) | `[4096, 3072]` | 201,326,592 (+12.58 MB) |
| `attention.wk.weight` (+ qscale) | BF16 (+F32) | `[256, 3072]` | 12,582,912 (+0.79 MB) |
| `attention.wv.weight` (+ qscale) | BF16 (+F32) | `[256, 3072]` | 12,582,912 (+0.79 MB) |
| `attention.wo.weight` (+ qscale) | BF16 (+F32) | `[3072, 4096]` | 201,326,592 (+12.58 MB) |
| `attention.indexer.wq_b.weight` (+ qscale) | BF16 (+F32) | `[512, 3072]` (`4×128`) | 25,165,824 (+1.57 MB) |
| `attention.indexer.wk.weight` | BF16 | `[128, 3072]` | 6,291,456 |
| `attention.indexer.weights_proj.weight` | BF16 | `[4, 3072]` | 196,608 |
| `attention.indexer.q_input_norm.{w,b}` | BF16 | `[3072]` | 98,304 |
| `attention.indexer.k_norm.{w,b}` | BF16 | `[128]` | 4,096 |

**KV + Indexer cache footprint `[measured from dims]`:**
- Sparse MQA KV (`n_kv_heads = 1`, `head_dim = 256`, K+V = `512` elems/tok/layer × 8 layers = `4,096` elems/tok):
  - `FP8`: `4 KiB/tok` → **`512.0 MiB` @ 128K ctx**, **`4.00 GiB` @ 1M ctx**.
  - `FP16`: `8 KiB/tok` → **`1,024.0 MiB` @ 128K ctx**.
- DSA indexer K (`head_dim = 128` × 8 layers = `1,024` elems/tok):
  - `FP8`: `1 KiB/tok` → **`128.0 MiB` @ 128K ctx**, **`1.00 GiB` @ 1M ctx**.
- **Combined KV + Indexer cache:** **`640.0 MiB` @ 128K ctx**, **`5.00 GiB` @ 1M ctx** (FP8).

### 2.4 Dense FFN Blocks (4 layers: `[1, 3, 69, 71]`) `[measured]`
- `layers.L.ffn.ffn.w1.weight`: `BF16 [12288, 3072]` (`75.50 MB`/layer, `301.99 MB` total) + `F32 [12288, 96]` qscale.
- `layers.L.ffn.ffn.w2.weight`: `BF16 [3072, 12288]` (`75.50 MB`/layer, `301.99 MB` total) + `F32 [3072, 384]` qscale.
- Total 2D params: `301,989,888` (`0.3020 B`).

---

## 3. Three-Stream Wide Residual & Shortcut MoE Data-Dependency Graph

From `params.json` (`residual.wide_residual.num_residuals = 3`, `write_init_scale = 0.01`, `retention.init = 0.999`, `max_forget = 0.1`, `shortcut_moe_pos1 = true`) and the exact per-layer safetensors tensors:

Every MoE layer (`8` Sparse MQA+MoE and `20` GDP+MoE) has **three distinct residual readers**:
1. `attention_connection.reader.read_logit [3]` → feeds the GDP or Sparse MQA mixer.
2. `shortcut_moe_reader.read_logit [3]` + `shortcut_moe_pre_norm.weight [3072]` → **feeds the MoE router AND routed experts directly from the pre-mixer 3-stream residual bus.**
3. `ffn_connection.reader.read_logit [3]` + `ffn_norm.weight [3072]` → feeds the *shared expert* from the post-mixer streams.

### Verified Verdict: MoE Router Input Availability
- **Available BEFORE the GDP / Sparse MQA mixer completes.** `[measured via dedicated shortcut_moe_reader + shortcut_moe_pre_norm tensors; cross-checked with Mistral 5 vLLM architecture description]`
- Consequence for our **Zero-Bubble Latent-Offload** schedule:

```mermaid
flowchart LR
    R0["3-Stream Wide Residual Bus<br/>(3 x 3072)"] --> AR["attention_connection.reader<br/>(read_logit[3])"]
    R0 --> SR["shortcut_moe_reader + pre_norm<br/>(PRE-MIXER)"]
    SR --> GATE["Router gate [512, 3072]<br/>Top-10 + bias"]
    SR --> DOWN["routed_expert_down_proj<br/>[768, 3072] + RMSNorm"]
    DOWN --> MB["Pinned Mailbox Write<br/>1.5 KB FP16 + cold IDs"]
    GATE --> MB
    AR --> MIX["GPU: GDP / Sparse-MQA Mixer<br/>(runs IN PARALLEL)"]
    MB --> CPU["CPU AVX-512: 2 Cold Experts<br/>(DDR5, d_latent=768)"]
    MIX --> AW["attention_connection.writer<br/>-> R1 (3-Stream Bus)"]
    R1["Updated 3-Stream Bus R1"] --> FR["ffn_connection.reader<br/>+ ffn_norm"]
    FR --> SH["GPU: Shared Expert<br/>(3072 -> 4096 -> 3072)"]
    DOWN --> HOT["GPU: 8 Hot Experts<br/>(MXFP4, d_latent=768)"]
    HOT --> SUM["Sum Hot + Cold Latent (768)"]
    CPU --> SUM
    SUM --> UP["routed_expert_up_proj<br/>[3072, 768]"]
    SH --> FW["ffn_connection.writer<br/>-> R2 (3-Stream Bus)"]
    UP --> FW
```

Notice the massive architectural leverage: **the entire GDP/Sparse-MQA mixer + Shared Expert + 8 Hot Experts execute on the GPU while Ryzen 5 7500F computes only the 2 Cold Experts on the 768-dim latent vector.**

---

## 4. Active Bytes/Token & Memory Budgets (Main 95.19B Text Backbone) `[measured]`

Parameter breakdown of main text backbone (excluding vision `1.670B` and MTP `3.300B`):
- 2D dense linear (excl. embed/lm_head/routed): **`3,387,064,320` (`3.3871 B`)**
  - GDP mixer (32L): `1,974,534,144`
  - Shared experts (28L): `704,643,072`
  - Dense FFN (4L): `301,989,888`
  - Sparse MQA (8L): `213,909,504`
  - Latent down/up proj (28L): `132,120,576`
  - MoE router gate (28L): `44,040,192`
  - DSA indexer (8L): `15,826,944`
- 1D norms/logits/biases: `448,735` (`0.449 M`)
- `tok_embeddings` (row lookup, not full read): `805,306,368`
- `output.weight` (LM head, full matmul): `805,306,368`
- Active routed experts per token (`28 × 10 = 280` experts): **`1,761,607,680` (`1.7616 B`)**
- **Total active params/token (excl. embed lookup & MTP):** **`5.9540 B`** (README's `6.7B` includes embedding/MTP overhead `[inferred]`).

Byte rates used: `Q8_0 = 34/32 = 1.0625 B/elem`, `Q4_K = 144/256 = 0.5625 B/elem`, `MXFP4 = 17/32 = 0.53125 B/elem`, `2.25-bit = 0.28125 B/elem`, `F16 = 2.0 B/elem`.

### Comparison: Scenario (i) vs Scenario (ii)

| Metric | (i) `Q8_0` dense + `MXFP4` routed | (ii) Mixed `Q4_K`/`Q8_0` dense + 30% Hot `MXFP4` VRAM / 70% Cold `2.25-bit` RAM |
| --- | ---: | ---: |
| Dense weights total (incl. embed + LM head + 1D) | `5.311 GB` (`4.946 GiB`) | `2.908 GB` (`2.708 GiB`) *(sensitive router/latent/indexer in `Q8_0`)* |
| Routed experts - VRAM (`MXFP4`) | `47.916 GB` (`44.625 GiB`) *(does NOT fit 20 GB!)* | `14.375 GB` (`13.387 GiB`) *(30% = 4,301 experts)* |
| Routed experts - RAM (`2.25-bit`) | - *(would be `33.54 GB` if 70% MXFP4 > 32 GB RAM!)* | `17.757 GB` (`16.537 GiB`) *(70% = 10,035 experts)* |
| **Total VRAM weights** | `53.227 GB` (FAIL) | **`17.283 GB` (`16.096 GiB`)** |
| **Total VRAM (+ GDP 27 MiB + 128K FP8 KV/Idx 640 MiB + 128 MiB ws)** | - | **`18.116 GB` (`16.872 GiB`) <= 18.6 GB (PASS)** |
| **Total RAM weights (+ MTP cold 0.906 GB @ 2.25-bit)** | - | **`18.663 GB` (`17.381 GiB`) <= 20.0 GB (PASS)** |
| Active GPU bytes/tok (dense + LM head + hot routed) | `5.391 GB` (`4.455 GB` dense + `0.936 GB` routed) | **`3.204 GB`** (`2.984 GiB` @ 80% hit rate; `3.391 GB` @ 100% hot) |
| Active CPU bytes/tok (56 cold experts, 20% miss) | `0` (all GPU) | **`99.09 MB` (`94.50 MiB` @ 2.25-bit)** *(vs `187.17 MB` / `178.50 MiB` @ MXFP4)* |
| **Active total bytes/tok (GPU + CPU)** | **`5.391 GB`** | **`3.303 GB`** |

*Note:* Keeping `output.weight` (LM head) in `Q8_0` instead of `Q4_K` adds `+384.0 MiB` (`+0.403 GB`) to both VRAM (`18.519 GB <= 18.6 GB`) and active GPU bytes/tok (`3.607 GB`).

---

## 5. Implications for Stage 1 Falsification Harness (`crates/bench-harness`)

1. **Bench 1 (RX 7900 XT GDDR6 Roofline):** Measure sustained real dequant-on-the-fly 4-bit GEMV bandwidth across `3.6 GB` (mixed dense + hot experts + Q8 LM head budget) and `6.5 GB` (Q8 dense + MXFP4 ceiling budget), and compute exact `tok/s` at MTP `1.0x`, `1.35x`, `1.7x`.
2. **Bench 2 (Kill-Gate: PCIe Weight-Streaming vs Zero-Bubble Latent-Offload):**
   - Exact shapes: `28` layers, `top_k = 10`, `80%` hit rate (`8` hot on GPU, `2` cold on CPU = `56` cold experts/tok), `d_latent = 768`, `d_inter = 4096`, `squared_relu` (`w1: [4096, 768]`, `w2: [768, 4096]`).
   - Baseline streams 56 cold `MXFP4`-sized expert blocks (`3.1875 MiB` each = `178.50 MiB`/tok) from pinned RAM via `hipMemcpyAsync` to GPU and runs GPU GEMV.
   - Ours uses a lock-free `hipHostMallocMapped` mailbox (atomic seq flag + `768 × fp16` = `1,536 B` latent activation + expert IDs). GPU runs hot/dense work concurrently while Ryzen 5 7500F AVX-512 threads run the 2 cold-expert GEMVs directly from DDR5 and write back `768 × fp16`.
