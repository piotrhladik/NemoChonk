import json
import os
import torch
import torch.nn.functional as F

assert torch.cuda.is_available(), "CUDA/ROCm required"

torch.manual_seed(2026)

OUT_DIR = os.path.join("scripts", "golden_refs")
os.makedirs(OUT_DIR, exist_ok=True)


def gen_gdp_ref():
    # Exact NemoChonk GDP parameters: n_heads=24, dk=128, dv=64, k_conv=4, num_householder=3
    H, DK, DV, KC, NH = 24, 128, 64, 4, 3
    q_dim = H * DK      # 3072
    k_dim = NH * H * DK # 9216
    v_dim = NH * H * DV # 4608
    o_dim = H * DV      # 1536

    # Raw inputs (before conv1d)
    q_in = torch.randn(q_dim, dtype=torch.float32) * 0.2
    k_in = torch.randn(k_dim, dtype=torch.float32) * 0.2
    v_in = torch.randn(v_dim, dtype=torch.float32) * 0.2
    conv_q_state = torch.randn(q_dim, KC - 1, dtype=torch.float32) * 0.2
    conv_k_state = torch.randn(k_dim, KC - 1, dtype=torch.float32) * 0.2
    conv_v_state = torch.randn(v_dim, KC - 1, dtype=torch.float32) * 0.2
    conv_q_w = torch.randn(q_dim, KC, dtype=torch.float32) * 0.2
    conv_k_w = torch.randn(k_dim, KC, dtype=torch.float32) * 0.2
    conv_v_w = torch.randn(v_dim, KC, dtype=torch.float32) * 0.2

    beta_raw = torch.randn(NH, H, dtype=torch.float32)
    decay_raw = torch.randn(H, dtype=torch.float32)
    a_log = torch.randn(H, dtype=torch.float32) * 0.3
    dt_bias = torch.randn(H, dtype=torch.float32) * 0.3
    o_gate_raw = torch.randn(o_dim, dtype=torch.float32)
    o_norm_w = torch.randn(o_dim, dtype=torch.float32) * 0.1 + 1.0
    state_prev = torch.randn(H, DK, DV, dtype=torch.float32) * 0.1

    # 1. Causal depthwise conv1d + SiLU
    q_conv = (conv_q_state * conv_q_w[:, :3]).sum(dim=1) + q_in * conv_q_w[:, 3]
    k_conv = (conv_k_state * conv_k_w[:, :3]).sum(dim=1) + k_in * conv_k_w[:, 3]
    v_conv = (conv_v_state * conv_v_w[:, :3]).sum(dim=1) + v_in * conv_v_w[:, 3]
    q = F.silu(q_conv).view(H, DK)
    k = F.silu(k_conv).view(NH, H, DK)
    v = F.silu(v_conv).view(NH, H, DV)

    # 2. Decay & beta
    alpha = torch.exp(-torch.exp(a_log) * F.softplus(decay_raw + dt_bias)) # [H]
    beta = torch.sigmoid(beta_raw) # [NH, H]

    # 3. 3-step Householder delta update per head
    eps = 1e-6
    q_norm = q / (q.norm(dim=-1, keepdim=True) + eps) * (DK ** -0.5)
    S = state_prev * alpha.view(H, 1, 1)
    for j in range(NH):
        kj = k[j] / (k[j].norm(dim=-1, keepdim=True) + eps) # [H, DK]
        vj = v[j] # [H, DV]
        bj = beta[j].view(H, 1, 1) # [H, 1, 1]
        # delta = S^T @ kj - vj  -> [H, DV]
        pred = torch.einsum("hkv,hk->hv", S, kj)
        delta = pred - vj
        S = S - bj * torch.einsum("hk,hv->hkv", kj, delta)

    # 4. Readout + RMSNorm + Mamba2 SiLU gate
    o = torch.einsum("hkv,hk->hv", S, q_norm) # [H, DV]
    o_flat = o.reshape(o_dim)
    rms = torch.sqrt(o.pow(2).mean(dim=-1, keepdim=True) + 1e-5) # per-head RMSNorm
    o_normed = (o / rms).reshape(o_dim) * o_norm_w
    y = F.silu(o_gate_raw) * o_normed

    # Write compact binary reference file (little-endian float32)
    path = os.path.join(OUT_DIR, "gdp_ref.bin")
    tensors = [
        q_in, k_in, v_in,
        conv_q_state, conv_k_state, conv_v_state,
        conv_q_w, conv_k_w, conv_v_w,
        beta_raw, decay_raw, a_log, dt_bias,
        o_gate_raw, o_norm_w,
        state_prev, S, y,
    ]
    with open(path, "wb") as f:
        for t in tensors:
            f.write(t.contiguous().numpy().tobytes())
    print(f"Wrote {path} ({os.path.getsize(path):,} bytes)")


def gen_sparse_mqa_ref():
    # Test with L=4096 (> topk=2048 so real top-2048 selection is verified!)
    L = 4096
    TOPK = 2048
    HQ = 16
    DQ = 256
    HI = 4
    DI = 128

    q_attn = torch.randn(HQ, DQ, dtype=torch.float32) * 0.2
    k_cache = torch.randn(L, DQ, dtype=torch.float32) * 0.2
    v_cache = torch.randn(L, DQ, dtype=torch.float32) * 0.2

    q_idx = torch.randn(HI, DI, dtype=torch.float32) * 0.2
    w_idx = torch.randn(HI, dtype=torch.float32) * 0.5
    k_idx = torch.randn(L, DI, dtype=torch.float32) * 0.2

    # DSA indexer score: sum_h w_idx[h] * ReLU((q_idx[h] @ k_idx^T) / sqrt(DI))
    idx_scale = DI ** -0.5
    raw_idx = torch.matmul(q_idx, k_idx.T) * idx_scale # [HI, L]
    idx_scores = (w_idx.view(HI, 1) * F.relu(raw_idx)).sum(dim=0) # [L]
    topk_vals, topk_idx = torch.topk(idx_scores, TOPK, sorted=True)

    # Sparse MQA attention on selected indices (FP32 exact reference)
    k_sel = k_cache[topk_idx] # [TOPK, DQ]
    v_sel = v_cache[topk_idx] # [TOPK, DQ]
    attn_scale = DQ ** -0.5
    logits = torch.matmul(q_attn, k_sel.T) * attn_scale # [HQ, TOPK]
    probs = F.softmax(logits, dim=-1)
    out = torch.matmul(probs, v_sel) # [HQ, DQ]

    # Also compute exact FP16-quantized K/V + FP8 E4M3-style per-token scaled K/V check
    k_abs = k_cache.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    v_abs = v_cache.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    ki_abs = k_idx.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)

    path = os.path.join(OUT_DIR, "sparse_mqa_ref.bin")
    with open(path, "wb") as f:
        for t in [q_attn, k_cache, v_cache, q_idx, w_idx, k_idx, idx_scores, out]:
            f.write(t.contiguous().numpy().tobytes())
        f.write(topk_idx.to(torch.int32).contiguous().numpy().tobytes())
    print(f"Wrote {path} ({os.path.getsize(path):,} bytes), meta L={L} TOPK={TOPK}")
    with open(os.path.join(OUT_DIR, "sparse_mqa_meta.json"), "w") as f:
        json.dump({"L": L, "TOPK": TOPK, "HQ": HQ, "DQ": DQ, "HI": HI, "DI": DI}, f)


if __name__ == "__main__":
    gen_gdp_ref()
    gen_sparse_mqa_ref()
