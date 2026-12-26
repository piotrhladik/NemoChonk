# NemoChonk-Nano-95B-A7B-Preview - Verified Kernel Mathematics

> Companion to [architecture_verified.md](architecture_verified.md).  
> Sources: `params.json` + exact safetensors header tensor shapes/dtypes from `mistralai/NemoChonk-Nano-95B-A7B-Preview` + Gated DeltaProduct (GDP) and DeepSeek Sparse Attention (DSA) formulations.

---

## 1. Three-Stream Wide Residual Bus & Shortcut MoE Order

Config (`params.json`):
- `residual.wide_residual.num_residuals = 3`
- `write_init_scale = 0.01`, `retention.init = 0.999`, `max_forget = 0.1`
- `shortcut_moe_pos1 = true`

State across layers is a 3-stream bus $\mathbf{R} \in \mathbb{R}^{3 \times d}$ with $d = 3072$.

### Reader (`read_logit` $\in \mathbb{R}^3$)
$$
\mathbf{r} = \sigma(\mathbf{l}_{\text{read}}), \qquad \mathbf{x} = \sum_{s=0}^{2} r_s \mathbf{R}_s \in \mathbb{R}^{3072}
$$

### Writer (`write_logit` $\in \mathbb{R}^3$, `retention_logit` $\in \mathbb{R}^3$)
Given sublayer delta $\mathbf{u} \in \mathbb{R}^{3072}$:
$$
\mathbf{w} = 2.0 \cdot \sigma(\mathbf{l}_{\text{write}}), \qquad \gamma_s = 1 - \text{max\_forget} \cdot \sigma(-l_{\text{ret}, s}) \in [0.9, 1.0]
$$
$$
\mathbf{R}_s \leftarrow \gamma_s \mathbf{R}_s + w_s \mathbf{u}, \qquad s \in \{0, 1, 2\}
$$

### Exact Per-Layer Execution Order (28 MoE layers: 20 GDP+MoE, 8 Sparse MQA+MoE)
1. **PRE-MIXER Shortcut MoE Dispatch** (independent of mixer output!):
   - $\mathbf{x}_{\text{sc}} = \text{RMSNorm}(\text{Read}(\mathbf{R}^{(0)}, \mathbf{l}_{\text{sc\_read}}), \mathbf{g}_{\text{sc\_norm}}, \epsilon = 10^{-5})$
   - $\text{logits} = \mathbf{W}_{\text{gate}} \mathbf{x}_{\text{sc}}$ (`[512, 3072]`)
   - $\text{scores} = \sigma(\text{logits}) + \mathbf{b}_{\text{router}}$ (`F32 [512]`, `router_bias_space = "score"`)
   - Select top-$K=10$ indices $\{e_k\}$ by $\text{scores}$; weights $p_k = 3.16 \cdot \frac{\sigma(\text{logits}_{e_k})}{\sum_{j=1}^{10} \sigma(\text{logits}_{e_j}) + \epsilon}$ (`NORMALIZED_SIGMOID`, `routed_scale = 3.16`).
   - $\mathbf{z} = \mathbf{W}_{\text{down}} \mathbf{x}_{\text{sc}} \in \mathbb{R}^{768}$ (no norm on $\mathbf{z}$; `routed_expert_norm` is `fc2_norm` applied *after* routed experts!).
   - Write $\mathbf{z}$ (`768 × fp16`) + cold expert IDs into pinned mailbox; atomically signal CPU VNNI pool.
2. **Parallel Overlap Window**:
   - **GPU Mixer** (reads $\mathbf{R}^{(0)}$ via `attention_connection.reader`): runs GDP (20L) or Sparse MQA+DSA (8L), then writes $\mathbf{R}^{(1)} = \text{Write}(\mathbf{R}^{(0)}, \mathbf{u}_{\text{mixer}})$.
   - **GPU Shared Expert** (reads $\mathbf{R}^{(1)}$ via `ffn_connection.reader` + `ffn_norm`): $\mathbf{u}_{\text{shared}} = \mathbf{W}_{s2} \, \text{sqrelu\_clamp}(\mathbf{W}_{s1} \mathbf{x}_{\text{ffn}})$.
   - **GPU Hot Routed Experts** (`hot_count <= 10`, typical 8): $\mathbf{y}_{\text{hot}} = \sum_{k \in \text{hot}} p_k \, \mathbf{W}_{2,e_k} \, \text{sqrelu\_clamp}(\mathbf{W}_{1,e_k} \mathbf{z})$.
   - **CPU AVX-512 VNNI Cold Experts** (`cold_count = 10 - hot_count`, typical 2): $\mathbf{y}_{\text{cold}} = \sum_{k \in \text{cold}} p_k \, \mathbf{W}_{2,e_k} \, \text{sqrelu\_clamp}(\mathbf{W}_{1,e_k} \mathbf{z})$.
3. **Sync & Residual Write**:
   - Wait for CPU `ack_seq >= seq`.
   - $\mathbf{u}_{\text{routed}} = \mathbf{W}_{\text{up}}\,\text{RMSNorm}(\mathbf{y}_{\text{hot}} + \mathbf{y}_{\text{cold}}, \mathbf{g}_{\text{fc2\_norm}}, \epsilon = 10^{-5})$ (`[3072, 768]`).
   - $\mathbf{R}^{(2)} = \text{Write}(\mathbf{R}^{(1)}, \mathbf{u}_{\text{shared}} + \mathbf{u}_{\text{routed}})$.

Activation function (`ffn_type = "squared_relu"`, `squared_relu_tanh_clamp_scale = 16.0`):
$$
\text{sqrelu\_clamp}(z) = \left(\text{ReLU}\!\left(16 \cdot \tanh\!\left(\frac{z}{16}\right)\right)\right)^2 \in [0, 256]
$$

---

## 2. Gated DeltaProduct (GDP) Linear-Attention Recurrence (32 Layers)

Config (`params.json`):
- `n_qk_heads = 24`, `n_v_heads = 24`, `qk_head_dim = 128` ($d_k$), `v_head_dim = 64` ($d_v$)
- `conv_kernel_size = 4`, `output_gate = "mamba2"`, `num_householder = 3` ($n_h = 3$)
- State per layer: $\mathbf{S} \in \mathbb{R}^{24 \times 128 \times 64}$ (`FP32`: `768 KiB/layer`, `FP16`: `384 KiB/layer`).
- Conv state per layer: `conv_q [3072, 3]`, `conv_k [9216, 3]`, `conv_v [4608, 3]` (`FP16`: `99 KiB/layer`).

### Per-Token Decode Equations
1. **Linear Projections:**
   - $\mathbf{q}_{\text{raw}} = \mathbf{W}_q \mathbf{x} \in \mathbb{R}^{3072}$ (`24 × 128`)
   - $\mathbf{k}_{\text{raw}} = \mathbf{W}_k \mathbf{x} \in \mathbb{R}^{9216}$ (`3 × 24 × 128`)
   - $\mathbf{v}_{\text{raw}} = \mathbf{W}_v \mathbf{x} \in \mathbb{R}^{4608}$ (`3 × 24 × 64`)
   - $\boldsymbol{\beta}_{\text{raw}} = \mathbf{W}_\beta \mathbf{x} \in \mathbb{R}^{72}$ (`3 × 24`)
   - $\mathbf{d}_{\text{raw}} = \mathbf{W}_{\text{decay}} \mathbf{x} \in \mathbb{R}^{24}$
   - $\mathbf{g}_{\text{raw}} = \mathbf{W}_{\text{o\_gate}} \mathbf{x} \in \mathbb{R}^{1536}$ (`24 × 64`)
2. **Causal Depthwise `conv1d(k=4)` + SiLU:**
   For each channel $c$ in `q`, `k`, `v`:
   $$
   y_c = \text{SiLU}\!\left(\sum_{t=0}^{2} w_{c,t} \cdot \text{state}_{c,t} + w_{c,3} \cdot u_c\right), \quad \text{shift } \text{state}_{c,0..2} \leftarrow [\text{state}_{c,1}, \text{state}_{c,2}, u_c]
   $$
3. **Decay & Householder Step Sizes (per head $h \in [0, 24)$):**
   $$
   \alpha_h = \exp\!\left(-\exp(A_{\log, h}) \cdot \text{softplus}(d_{\text{raw}, h} + dt_{\text{bias}, h})\right) \in (0, 1]
   $$
   $$
   \beta_{h, j} = \sigma(\beta_{\text{raw}, j, h}) \in (0, 1), \qquad j \in \{0, 1, 2\}
   $$
4. **L2-Normalized Query/Keys (per head $h$, substep $j$):**
   $$
   \hat{\mathbf{q}}_h = \frac{\mathbf{q}_h}{\|\mathbf{q}_h\|_2 + \epsilon} \cdot d_k^{-1/2}, \qquad \hat{\mathbf{k}}_{h,j} = \frac{\mathbf{k}_{h,j}}{\|\mathbf{k}_{h,j}\|_2 + \epsilon}
   $$
5. **3-Step Householder Delta Update (state $\mathbf{S}_h \in \mathbb{R}^{128 \times 64}$):**
   $$
   \mathbf{S}_{h,0} = \alpha_h \mathbf{S}_h^{\text{prev}}
   $$
   For $j = 0, 1, 2$:
   $$
   \boldsymbol{\delta}_{h,j} = \mathbf{S}_{h,j}^\top \hat{\mathbf{k}}_{h,j} - \mathbf{v}_{h,j} \in \mathbb{R}^{64}
   $$
   $$
   \mathbf{S}_{h,j+1} = \mathbf{S}_{h,j} - \beta_{h,j} \, \hat{\mathbf{k}}_{h,j} \boldsymbol{\delta}_{h,j}^\top
   $$
   Note: In our fused kernel, one threadblock per head (`24` blocks) owns the entire `128 × 64` state slice (`8,192` floats = `32 KiB`, or 128 threads × 64 floats / 256 threads × 32 floats in registers + LDS reduction!). **Zero intermediate global memory traffic between Householder steps.**
6. **Readout, Gate & Group RMSNorm (`Nemotron4GatedRMSNorm`):**
   $$
   \mathbf{o}_h = \mathbf{S}_{h,3}^\top \hat{\mathbf{q}}_h \in \mathbb{R}^{64}, \qquad \mathbf{y}_h = \text{RMSNorm}(\mathbf{o}_h \odot \text{SiLU}(\mathbf{g}_{\text{raw}, h}), \mathbf{g}_{\text{o\_norm}, h})
   $$
   Then $\mathbf{u}_{\text{mixer}} = \mathbf{W}_o \mathbf{y} \in \mathbb{R}^{3072}$.

---

## 3. Sparse MQA + DSA Lightning Indexer (8 Layers)

Config (`params.json`):
- `n_heads = 16`, `n_kv_heads = 1`, `head_dim = 256` ($d_a$), `nope` (no RoPE)
- `dsa.topk = 2048`, `dsa.n_heads = 4` ($H_{\text{idx}}$), `dsa.head_dim = 128` ($d_{\text{idx}}$), `dsa.norm_eps = 1e-6`
- `dsa.fp8_indexer = true`, `dsa.fp8_kv_cache = true`
- Cache per token (8 layers): KV FP8 = `4 KiB/tok` (`512 MiB` @ 128K), Indexer K FP8 = `1 KiB/tok` (`128 MiB` @ 128K).

### Per-Token Decode Equations
1. **Indexer Scoring (for cached tokens $t \in [0, L)$):**
   - $\mathbf{q}_{\text{idx}} = \mathbf{W}_{q\_b} \, \text{LayerNorm}(\mathbf{x}, \mathbf{g}_{qi}, \mathbf{b}_{qi}, 10^{-6})$ reshaped to `[4, 128]`.
   - $\mathbf{w}_{\text{idx}} = (\mathbf{W}_{\text{weights\_proj}} \mathbf{x}) \cdot H_{\text{idx}}^{-1/2} \in \mathbb{R}^{4}$.
   - New key $\mathbf{k}_{\text{idx}, L-1} = \text{LayerNorm}(\mathbf{W}_{k,\text{idx}} \mathbf{x}, \mathbf{g}_{ki}, \mathbf{b}_{ki}, 10^{-6}) \in \mathbb{R}^{128}$, quantized to FP8 E4M3 with per-token scale $s_{k,\text{idx}}[t]$.
   - For each historical token $t \in [0, L)$:
     $$
     \text{score}[t] = \sum_{h=0}^{3} w_{\text{idx}, h} \cdot \text{ReLU}\!\left(\frac{\mathbf{q}_{\text{idx}, h} \cdot \mathbf{k}_{\text{idx}}[t]}{\sqrt{128}}\right)
     $$
2. **Top-2048 Selection:**
   - If $L \le 2048$, attend to all $L$ positions directly (skip selection overhead).
   - If $L > 2048$, select the top-$2048$ token indices $\mathcal{I} = \text{TopK}(\text{score}, 2048)$ using a fast per-block top-$K$ / threshold radix filter (no full global sort!).
3. **Sparse MQA Attention (16 Q heads sharing 1 FP8 KV head):**
   - Append new $\mathbf{k}_{L-1}, \mathbf{v}_{L-1} \in \mathbb{R}^{256}$ to FP8 E4M3 cache with per-token scales $s_k[t], s_v[t]$.
   - For each head $h \in [0, 16)$ and selected index $t \in \mathcal{I}$:
     $$
     \mathbf{a}_{h,t} = \text{softmax}_{t \in \mathcal{I}}\!\left(\frac{\mathbf{q}_h \cdot \mathbf{k}[t]}{\sqrt{256}}\right), \qquad \mathbf{o}_h = \sum_{t \in \mathcal{I}} \mathbf{a}_{h,t} \, \mathbf{v}[t]
     $$
   - Then $\mathbf{u}_{\text{mixer}} = \mathbf{W}_o \mathbf{o} \in \mathbb{R}^{3072}$.

---

## 4. AVX-512 VNNI Cold 2.25-Bit Representation (`vpdpbusd`)

To eliminate the Stage 1 ALU bottleneck (`srlv` + `permutexvar` at `15.87 GB/s`), we switch the cold 2.25-bit expert dot product to **`_mm512_dpbusd_epi32` (AVX-512 VNNI)**:
- Incoming latent vector $\mathbf{x} \in \mathbb{R}^K$ (`K = 768` for `w1`, `K = 4096` for `w2`) is dynamically quantized **once per expert phase** to signed `int8` ($\mathbf{q}_x \in [-127, 127]$) with per-block-32 FP32 scale $s_{x,b}$:
  $$
  s_{x,b} = \frac{\max_{i \in [0, 32)} |x_{32b+i}|}{127}, \qquad q_{x, 32b+i} = \text{round}\!\left(\frac{x_{32b+i}}{s_{x,b}}\right) \in [-127, 127]
  $$
- Each block of 32 cold weights uses exact **2.25 bpw** (`8 B` packed 2-bit codes $c_i \in \{0, 1, 2, 3\}$ + `1 B` E8M0 scale $s_{w,b}$ = **`9 B / 32 elems = 2.25 bpw`**, identical `1.6875 MiB/expert`!).
- Notice $c_i \in \{0, 1, 2, 3\}$ is **already unsigned `u8`**, so the symmetric codebook $\{-1.5, -0.5, +0.5, +1.5\} = c_i - 1.5$ factors cleanly out of the VNNI dot product!
  $$
  \sum_{i=0}^{31} (c_i - 1.5) \cdot q_{x,i} = \underbrace{\sum_{i=0}^{31} c_i \cdot q_{x,i}}_{\text{\texttt{\_mm512\_dpbusd\_epi32}}} - 1.5 \cdot \underbrace{\sum_{i=0}^{31} q_{x,i}}_{\text{precomputed } \Sigma_{x,b}}
  $$
- Then per block-32:
  $$
  \text{dot}_b = s_{w,b} \cdot s_{x,b} \cdot \left(\text{dpbusd}_b - 1.5 \cdot \Sigma_{x,b}\right)
  $$
- Result: **Zero float conversions inside the inner loop, zero LUT permutes, zero bias adds per weight, exact 2.25 bpw footprint, and `1` `_mm512_dpbusd_epi32` processes 64 weights per cycle!**
