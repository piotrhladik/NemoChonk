# NemoChonk-Nano-95B Mathematical Specification

Every equation below maps directly to the production Rust, HIP (`gfx1100`), CUDA-portable (`#if defined(__HIP_PLATFORM_NVIDIA__)`), and AVX-512 VNNI implementation in this repository. All claims use epistemic tags: `[proven]`, `[measured]`, or `[hypothesis]`.

**Formal Verification Status:**
- `proofs/NemoChonkInvariants.lean`: self-contained Lean 4 proof covering Sylvester Hadamard symmetry/orthogonality, output-side zero-skip exactness, VNNI unsigned-shift identity, `i32` overflow bounds, and byte counts. (`lean` was not installed on this build host, so it is syntax-reviewed rather than compiler-checked.)
- `scripts/verify_math_spec.py`: **executed via SymPy 1.14.0 (`7/7 PASS`, `0` discrepancies)** verifying `H_64^T H_64 = 64 I_64`, zero-skip identity, butterfly op count, VNNI integer equivalence & bounds, OCP MX v1.0 UE8M0 edge cases, exact Gaussian `N(0,1)` SQNR (`9.30 dB` vs `7.21 dB`), and byte scaling across `131K..1M`.

## 1. Model Architecture & Active Byte Accounting

Target checkpoint: `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`95.192B` main text backbone params, `100.162B` incl. vision `1.670B` + MTP `3.300B`).
Active parameters per token: **`5.954B`** non-embedding active (`3.387B` dense linear + `1.762B` routed experts `28 * 10` + `0.805B` LM head; Mistral's official `~6.7B` / `95B-A7B` label also accounts for embedding lookup / MTP overhead).

Layer packing: `72` sublayers (`32 M` GDP + `28 E` MoE + `8 *` MQA + `4 -` Dense FFN) packed into `44` layer indices:
- `4` Dense FFN layers (`[1, 3, 69, 71]`)
- `12` GDP-only layers (`[0, 2, 4, 11, 20, 29, 38, 47, 56, 63, 68, 70]`)
- `20` GDP + Shortcut MoE layers
- `8` Sparse MQA + DSA + Shortcut MoE layers (`[5, 12, 21, 30, 39, 48, 57, 64]`)
Check: `4 + 12 + 20 + 8 = 44` layer indices; `12 + 20 = 32` GDP layers; `20 + 8 = 28` MoE layers.

| Component | Count | Dimensions | Weight Format | Code Reference |
|---|---:|---|---|---|
| Dense FFN layers | 4 | `d_model = 3072`, `d_ff = 12288` (`squared_relu`, 2 matrices) | MXFP4 (`g32`) | `crates/nemochonk-engine/src/model.rs:19,25` |
| GDP mixer layers | 32 | 24 heads, `qk_dim = 128`, `v_dim = 64`, `conv1d(k=4)`, 3-step Householder | MXFP4 / F32 state | `crates/nemochonk-engine/hip/engine_kernels.hip` |
| Sparse MQA + DSA layers | 8 | 16 Q heads, 1 KV head (`head_dim = 256`), 4-head DSA indexer (`dim = 128`), top-2048 | FP8 E4M3 KV + indexer | `crates/nemochonk-engine/hip/engine_kernels.hip` |
| Routed MoE layers | 28 | `d_latent = 768`, `d_inter = 4096`, `E = 512`, `top_k = 10` | Hot: MXFP4 (`157/L`), Cold: FWHT64-LM (`355/L`) | `crates/nemochonk-engine/src/loader.rs`, `cpu_pool.rs` |
| Embedding / LM head (untied) | 2 | `vocab = 262,144`, `d_model = 3072` | MXFP4 (18 slabs `<= 128 MiB`) | `crates/nemochonk-engine/src/loader.rs:285-336` |

### 1.1 Exact Memory Budget (`FWHT64` Default, `models/nemochonk-nano-95b-fwht64.nchonk`)

Both decimal `GB` (`10^9 B`) and binary `GiB` (`2^30 B`) are listed (`20 GiB = 21.475 GB`; RX 7900 XT reports `21,458,059,264 B = 21.458 GB = 19.984 GiB`).

| Pool | Exact Bytes | Decimal `GB` | Binary `GiB` | Residency |
|---|---:|---:|---:|---|
| On-disk `.nchonk` v2 (`cold_layout=2`) | `36,005,498,649` | `36.005 GB` | `33.533 GiB` | NVMe |
| Dense VRAM slabs (18 slabs `<= 128 MiB`) | `2,766,320,908` | `2.766 GB` | `2.576 GiB` | RX 7900 XT GDDR6 |
| Hot routed experts (`28 * 157 * 3,342,336`) | `14,692,909,056` | `14.693 GB` | `13.684 GiB` | RX 7900 XT GDDR6 |
| Total `DeviceBuf` @ `131,072` ctx (prefill C32) | `18,255,444,680` | `18.255 GB` | `17.002 GiB` | RX 7900 XT GDDR6 |
| Total `DeviceBuf` @ `262,144` ctx (prefill C32, `[measured]`) | `18,862,725,984` | `18.863 GB` | `17.567 GiB` | RX 7900 XT GDDR6 |
| Per-token context scaling (8 MQA KV+DSA + C32 `mqa_scores`) | `5,216 + 128 = 5,344` | `5.34 KB` | `5.22 KiB` | Dynamic (`4K..1M`) |
| Cold routed experts (`28 * 355 * 2 * 884,736`) | `17,588,551,680` | `17.589 GB` | `16.381 GiB` | Anonymous host RAM |
| GDP turn checkpoint (32L state + conv1d) | `31,653,888` | `0.032 GB` | `0.029 GiB` | Host RAM per snapshot |

Context budget estimates (`serve.rs`, `CTX_PRESETS = [4K, 8K, 16K, 32K, 64K, 128K, 256K, 512K, 1M]`):
- `131,072` (`128K`): `kv_dsa = 0.637 GiB`, `mqa_scores = 0.016 GiB`, `est_total = 17.05 GiB` (`OK` on `19.98 GiB`)
- `262,144` (`256K`): `kv_dsa = 1.273 GiB`, `mqa_scores = 0.031 GiB`, `est_total = 17.70 GiB` (`OK` on `19.98 GiB`, `[measured] 17.57 GiB`)
- `524,288` (`512K`): `kv_dsa = 2.547 GiB`, `mqa_scores = 0.062 GiB`, `est_total = 19.00 GiB` (`TIGHT` on `19.98 GiB`)
- `1,048,576` (`1M`): `kv_dsa = 5.094 GiB`, `mqa_scores = 0.125 GiB`, `est_total = 21.61 GiB` (`OOM` on `19.98 GiB`, fits on `24+ GiB`)

Per hot MXFP4 expert (`w1` + `w2`): `2 * (1,572,864 + 98,304) = 3,342,336 B = 3.1875 MiB`.
Per cold FWHT64-LM matrix (`4096 x 768` or `768 x 4096`):
$$\text{bytes}_{\text{cold}} = \frac{4096 \times 768}{4} + \frac{4096 \times 768}{64} \times 2 = 786{,}432 + 98{,}304 = 884{,}736\text{ B} = 2.25\text{ bpw}$$

## 2. Quantization Equations

### 2.1 MXFP4 (`E2M1` + `UE8M0`, group-32)
Code reference: `crates/nemochonk-pack/src/quant_pack.rs:199`, `crates/nemochonk-engine/src/cpu_pool.rs:39`, `crates/nemochonk-engine/hip/engine_kernels.hip:43`.

Per OCP Microscaling Formats (MX) Specification v1.0, `UE8M0` maps exponent byte $e \in \{0,\dots,254\}$ to $2^{e - 127}$, with $e = 255$ denoting `NaN`. In our engine:
$$s(e) = \begin{cases} 0 & e = 255 \quad \text{(defensive engine guard against NaN propagation)} \\ 2^{-127} & e = 0 \quad (\texttt{0x0040\_0000}\text{ IEEE-754 f32 subnormal}) \\ 2^{e - 127} & 1 \le e \le 254 \end{cases}$$
(Note: an earlier pre-audit draft returned `0x0000_0001` = $2^{-149}$ for $e=0$; fixed to `0x0040_0000` = $2^{-127}$ across Rust CPU, packer, and HIP device code, verified by `quant_pack::tests::ue8m0_matches_ocp_mx_v1`.)

Each 4-bit nibble $q \in \{0,\dots,15\}$ maps via the exact FP4 E2M1 table:
$$\text{LUT}_{\text{E2M1}} = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6]$$
$$\hat{w}_i = s(e) \cdot \text{LUT}_{\text{E2M1}}[q_i]$$

### 2.2 Normalized 64-Point Walsh-Hadamard Transform (`FWHT-64`)
Code reference: `crates/nemochonk-pack/src/quant_pack.rs:13-33`, `crates/nemochonk-engine/src/cpu_pool.rs:15-35`.

Define $H_1 = [1]$, $H_{2k} = \begin{bmatrix} H_k & H_k \\ H_k & -H_k \end{bmatrix}$, and $\tilde{H}_{64} = \frac{1}{8} H_{64}$.
`[proven]` $\tilde{H}_{64}^T = \tilde{H}_{64}$ and $\tilde{H}_{64}^2 = I_{64}$ (`cold_audit::tests::fwht64_is_exact_involution`).

### 2.3 4-Level Symmetric Gaussian Lloyd-Max (`g64`, exact 2.25 bpw)
Code reference: `crates/nemochonk-pack/src/quant_pack.rs:6-7, 36-69`.

After transforming a 64-element group $g \leftarrow \tilde{H}_{64} g$, let $\sigma = \sqrt{\frac{1}{64}\sum_{i=0}^{63} g_i^2}$.
Optimal $\mathcal{N}(0,1)$ 4-level centroids and thresholds:
$$L = [-1.5104176,\; -0.45278004,\; +0.45278004,\; +1.5104176], \quad \tau = \{-0.9815988, 0, +0.9815988\}$$
Followed by exact least-squares scale refit stored in FP16:
$$s^* = \frac{\sum_{i=0}^{63} g_i L[c_i]}{\sum_{i=0}^{63} L[c_i]^2}, \qquad s_{16} = \text{fp16}(s^*), \qquad \hat{g}_i = s_{16} \cdot L[c_i]$$

`[measured]` Real-weight cosine vs original MXFP4 (`models/nemochonk-nano-95b-fwht64.nchonk`, zero NaN/Inf):
- Cold `w1` (`L5.0` / `L34.1`): `cos = 0.941944 / 0.941942`.
- Cold `w2` (`L5.0` / `L34.1`): `cos = 0.941740 / 0.941790`.

### 2.4 Integer AVX-512 VNNI Equivalence Proof (`w1` via `vpshufb` + `vpdpbusd`)
Code reference: `crates/nemochonk-engine/src/cpu_pool.rs:358, 393, 406, 429, 1134`.

Approximating $L[3]/L[2] = 3.335875$ by $10/3 = 3.333333$ gives lattice $\{-10, -3, +3, +10\}$, shifted by $+10$ to unsigned bytes:
$$U = [0, 7, 13, 20], \qquad u_{\text{scale}} = \frac{1.5104176}{10} = 0.15104176$$
Max level error: $|3 \cdot 0.15104176 - 0.45278004| = 0.000345$ (`0.023%` of full scale).
With `vpshufb` (`_mm512_shuffle_epi8`) decoding 2-bit codes to $U[c_i]$ and `_mm512_dpbusd_epi32` (`vpdpbusd`, which accumulates `u8 * i8` **directly into `i32` with no intermediate `i16` saturation stage**, unlike `vpmaddubsw`):
$$\sum_i (U[c_i] - 10) q_{x,i} = \underbrace{\sum_i U[c_i] q_{x,i}}_{\texttt{vpdpbusd}\text{ (i32)}} - 10 B_x$$
Max magnitude per 4-byte lane is $4 \times 20 \times 127 = 10{,}160$, and over a full 64-element group $64 \times 20 \times 127 = 162{,}560 \ll 2{,}147{,}483{,}647$ (`i32::MAX`). No overflow or saturation is possible.

## 3. Output-Side `FWHT-64` & Bit-Exact `ReLU^2` Zero-Skip Proof (`w2`)

Code reference: `crates/nemochonk-engine/src/cpu_pool.rs:450-560, 790-860`.

Quantizing each 64-element *column slice* of $W_{2,e} \in \mathbb{R}^{768 \times 4096}$ in the Walsh-Hadamard domain gives $\widehat{W}_{2,e}^{\text{rot}} = Q_{\text{LM}}(\tilde{H}_{64}^{\text{blk}} W_{2,e})$, where $\tilde{H}_{64}^{\text{blk}} = I_{12} \otimes \tilde{H}_{64}$.
By linearity:
$$\tilde{H}_{64}^{\text{blk}} \left( \sum_{e \in \mathcal{C}} r_e \widehat{W}_{2,e}^{\text{rot}} z_e \right) = \sum_{e \in \mathcal{C}} r_e \left(\tilde{H}_{64}^{\text{blk}} \widehat{W}_{2,e}^{\text{rot}}\right) z_e \approx \sum_{e \in \mathcal{C}} r_e W_{2,e} z_e$$
1. Whenever $z_{e,k} = 0$, column $k$ contributes identically zero (`0.0`) and is skipped with zero error.
2. Inverse transform cost per MoE layer on the summed `768`-dim cold output: `12 * 6 * 32 = 2,304` butterflies = **`4,608` float add/sub ops + `768` multiplications by `1/8`**.
3. Measured `ReLU^2` activation sparsity: `82.45%-87.56%` zeros across routed experts (`[measured]`).

## 4. Experimental `CPTC v3` (208 Hot GPU / 304 Cold RAM)

- Moves 51 experts/layer from RAM to VRAM using 3-bit CPTC (`15,061,745,664 B` cold bank, `-2.527 GB` vs `FWHT64`).
- `[measured]` 31-token screen: `NLL 2.627488` vs `FWHT64 2.890775`; `math pos=21`: `1.676860` pre-opt (`hyZipf`/attempt 1) and `1.799906` packed `v3` (attempt 2 after reduction-order split).
- `[measured]` Failed `L05` hot-expert speed comparison (`136.16 us` vs MXFP4 `24.90 us`) and failed matched calculator gate (`0/2`, leaks unformatted English planning prose under `--direct`). Kept experimental.

## 5. Known Error Bounds & Failure Modes

1. **Quantization tail:** On the 31-token screen, `FWHT64` matches MXFP4 on 27/31 top-1 tokens (`2.890775` vs `2.685776`), with residual concentrated on `math pos=21` (`17 + 25`, both MXFP4 and FWHT64 miss target `4100`). See `docs/BENCHMARKS.md` for matched held-out perplexity results.
2. **Non-Admin memory locking (`os error 1314` on Windows, `RLIMIT_MEMLOCK` on Linux):** Without elevated locking privilege, the 17.59 GB host bank is not physically pinned. Reported `process_faults` include soft faults and cannot be equated 1:1 with hard disk reads without OS tracing (ETW / `perf`).
3. **Prefill scaling & needle depth:** Measured C32 chunked prefill ranges from `104-115 tok/s` on short-to-6K prompts up to **`140.34 tok/s`** at `45,822` tokens (`326.77 s` total; longer prompts amortize fixed per-request/graph overhead). Note: the `45.8K` needle was tested at a single depth (`~5%`, offset `6,106` chars), not a `10%/50%/90%` sweep.
[proven] For prompt token IDs P, a reusable checkpoint S must match a strict prefix of P. The last prompt token must run to produce logits. Among retained matching snapshots the server restores the longest, then drops snapshots outside that prefix before mutating shared KV. Reported cached_tokens equals the restored length, or zero on reset. A textual common prefix without a matching recurrent snapshot is insufficient.
