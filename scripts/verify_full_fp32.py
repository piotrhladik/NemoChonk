import json
import os
import time
import torch
import torch.nn.functional as F
from safetensors import safe_open

assert torch.cuda.is_available(), "CUDA/HIP must be available"

ROOT = r"G:\nemochonk_raw"
with open(os.path.join(ROOT, "consolidated.safetensors.index.json"), "r") as f:
    IDX = json.load(f)["weight_map"]

SHARDS = {}
def lt(name: str) -> torch.Tensor:
    sh = IDX[name]
    if sh not in SHARDS:
        SHARDS[sh] = safe_open(os.path.join(ROOT, sh), framework="pt", device="cpu")
    return SHARDS[sh].get_tensor(name)

def ltf(name: str) -> torch.Tensor:
    return lt(name).float()

E2M1 = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)

def deq_mxfp4(p: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    r, kh = p.shape
    lo = E2M1[(p & 0xF).long()]
    hi = E2M1[(p >> 4).long()]
    w = torch.stack([lo, hi], dim=-1).reshape(r, kh * 2)
    sc = torch.ldexp(torch.ones_like(s, dtype=torch.float32), s.int() - 127)
    sc = torch.where(s == 255, torch.zeros_like(sc), sc)
    return (w.view(r, -1, 32) * sc.unsqueeze(-1)).reshape(r, kh * 2)

def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps) * w

def wide_read(R: list, rl: torch.Tensor) -> torch.Tensor:
    p = torch.sigmoid(rl)
    return p[0] * R[0] + p[1] * R[1] + p[2] * R[2]

def wide_write(R: list, u: torch.Tensor, wl: torch.Tensor, retl: torch.Tensor, mf: float = 0.1) -> list:
    w = 2.0 * torch.sigmoid(wl)
    g = 1.0 - mf * torch.sigmoid(-retl)
    return [g[i] * R[i] + w[i] * u for i in range(3)]

def sqrelu(z: torch.Tensor) -> torch.Tensor:
    return torch.square(F.relu(16.0 * torch.tanh(z / 16.0)))

def gdp_forward(x: torch.Tensor, l: int, layout_24_3: bool = True) -> torch.Tensor:
    # x: [T, 3072]
    T = x.shape[0]
    q_raw = x @ ltf(f"layers.{l}.attention.wq.weight").T       # [T, 3072]
    k_raw = x @ ltf(f"layers.{l}.attention.wk.weight").T       # [T, 9216]
    v_raw = x @ ltf(f"layers.{l}.attention.wv.weight").T       # [T, 4608]
    beta_raw = x @ ltf(f"layers.{l}.attention.w_beta.weight").T  # [T, 72]
    dec_raw = x @ ltf(f"layers.{l}.attention.w_decay.weight").T  # [T, 24]
    og_raw = x @ ltf(f"layers.{l}.attention.wo_gate.weight").T   # [T, 1536]
    cq_w = ltf(f"layers.{l}.attention.q_conv1d.weight")        # [3072, 4]
    ck_w = ltf(f"layers.{l}.attention.k_conv1d.weight")        # [9216, 4]
    cv_w = ltf(f"layers.{l}.attention.v_conv1d.weight")        # [4608, 4]
    a_log = ltf(f"layers.{l}.attention.decay.A_log")           # [24]
    dt_bias = ltf(f"layers.{l}.attention.decay.dt_bias")       # [24]
    onw = ltf(f"layers.{l}.attention.o_norm.weight")           # [1536]
    wo = ltf(f"layers.{l}.attention.wo.weight")                # [3072, 1536]

    def conv1d_silu(u: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        # u: [T, C], w: [C, 4] (tap 3 is newest)
        C = u.shape[1]
        ut = u.T.unsqueeze(1)  # [C, 1, T]
        ut = F.pad(ut, (3, 0))
        out = F.conv1d(ut, w.unsqueeze(1), groups=1)  # wrong, use manual depthwise
        return F.silu((u.T.unsqueeze(0) * 0).squeeze(0))

    def dw_conv_silu(u: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        # u: [T, C], w: [C, 4]
        up = F.pad(u.T, (3, 0))  # [C, T+3]
        y = up[:, 0:T] * w[:, 0:1] + up[:, 1:T+1] * w[:, 1:2] + up[:, 2:T+2] * w[:, 2:3] + up[:, 3:T+3] * w[:, 3:4]
        return F.silu(y.T)

    q = dw_conv_silu(q_raw, cq_w).view(T, 24, 128)
    k = dw_conv_silu(k_raw, ck_w)
    v = dw_conv_silu(v_raw, cv_w)
    if layout_24_3:
        k = k.view(T, 24, 3, 128)
        v = v.view(T, 24, 3, 64)
        beta = torch.sigmoid(beta_raw).view(T, 24, 3)
    else:
        k = k.view(T, 3, 24, 128).permute(0, 2, 1, 3)
        v = v.view(T, 3, 24, 64).permute(0, 2, 1, 3)
        beta = torch.sigmoid(beta_raw).view(T, 3, 24).permute(0, 2, 1)

    q = q / (q.norm(dim=-1, keepdim=True) + 1e-6) * (128.0 ** -0.5)
    k = k / (k.norm(dim=-1, keepdim=True) + 1e-6)
    alpha = torch.exp(-torch.exp(a_log) * F.softplus(dec_raw + dt_bias))  # [T, 24]

    S = torch.zeros(24, 128, 64)
    outs = []
    for t in range(T):
        S = S * alpha[t].view(24, 1, 1)
        for j in range(3):
            kj = k[t, :, j, :]   # [24, 128]
            vj = v[t, :, j, :]   # [24, 64]
            bj = beta[t, :, j]   # [24]
            pred = torch.einsum("hkv,hk->hv", S, kj)
            delta = pred - vj
            S = S - (bj.unsqueeze(-1) * kj).unsqueeze(-1) * delta.unsqueeze(1)
        o = torch.einsum("hkv,hk->hv", S, q[t])  # [24, 64]
        gated = o * F.silu(og_raw[t].view(24, 64))
        gated = gated * torch.rsqrt((gated * gated).mean(dim=-1, keepdim=True) + 1e-5) * onw.view(24, 64)
        outs.append(gated.reshape(-1))
    y = torch.stack(outs, dim=0)
    return y @ wo.T

def mqa_forward(x: torch.Tensor, l: int) -> torch.Tensor:
    T = x.shape[0]
    q = (x @ ltf(f"layers.{l}.attention.wq.weight").T).view(T, 16, 256)
    k = (x @ ltf(f"layers.{l}.attention.wk.weight").T).view(T, 256)
    v = (x @ ltf(f"layers.{l}.attention.wv.weight").T).view(T, 256)
    wo = ltf(f"layers.{l}.attention.wo.weight")
    # Causal full attention for T <= 2048
    scores = torch.einsum("thd,sd->hts", q, k) * (256.0 ** -0.5)
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
    attn = torch.softmax(scores, dim=-1)
    o = torch.einsum("hts,sd->thd", attn, v).reshape(T, 4096)
    return o @ wo.T

def run_model(token_ids: list, layout_24_3: bool = True):
    t0 = time.time()
    emb = ltf("tok_embeddings.weight")[token_ids]  # [T, 3072]
    R = [emb.clone(), emb.clone(), emb.clone()]
    DENSE = {1, 3, 69, 71}
    GDP_ONLY = {0, 2, 4, 11, 20, 29, 38, 47, 56, 63, 68, 70}
    GDP_MOE = {7, 9, 14, 16, 18, 23, 25, 27, 32, 34, 36, 41, 43, 45, 50, 52, 54, 59, 61, 66}
    MQA_MOE = {5, 12, 21, 30, 39, 48, 57, 64}

    for l in range(72):
        if l in DENSE:
            x = rmsnorm(wide_read(R, ltf(f"layers.{l}.ffn_connection.reader.read_logit")), ltf(f"layers.{l}.ffn_norm.weight"))
            h = sqrelu(x @ ltf(f"layers.{l}.ffn.ffn.w1.weight").T)
            u = h @ ltf(f"layers.{l}.ffn.ffn.w2.weight").T
            R = wide_write(R, u, ltf(f"layers.{l}.ffn_connection.writer.write_logit"), ltf(f"layers.{l}.ffn_connection.writer.discount.retention_logit"))
            continue
        if l not in GDP_ONLY and l not in GDP_MOE and l not in MQA_MOE:
            continue
        has_moe = l in GDP_MOE or l in MQA_MOE
        if has_moe:
            x_sc = rmsnorm(wide_read(R, ltf(f"layers.{l}.shortcut_moe_reader.read_logit")), ltf(f"layers.{l}.shortcut_moe_pre_norm.weight"))
            gl = x_sc @ ltf(f"layers.{l}.gate.weight").T
            sig = torch.sigmoid(gl)
            sc = sig + ltf(f"layers.{l}.router_biases")
            _, topi = torch.topk(sc, 10, dim=-1)
            z = x_sc @ ltf(f"layers.{l}.routed_expert_down_proj.weight").T
        x_m = rmsnorm(wide_read(R, ltf(f"layers.{l}.attention_connection.reader.read_logit")), ltf(f"layers.{l}.attention_norm.weight"))
        if l in MQA_MOE:
            u_m = mqa_forward(x_m, l)
        else:
            u_m = gdp_forward(x_m, l, layout_24_3=layout_24_3)
        R = wide_write(R, u_m, ltf(f"layers.{l}.attention_connection.writer.write_logit"), ltf(f"layers.{l}.attention_connection.writer.discount.retention_logit"))
        if has_moe:
            x_f = rmsnorm(wide_read(R, ltf(f"layers.{l}.ffn_connection.reader.read_logit")), ltf(f"layers.{l}.ffn_norm.weight"))
            hs = sqrelu(x_f @ ltf(f"layers.{l}.shared_experts.w1.weight").T)
            u_sh = hs @ ltf(f"layers.{l}.shared_experts.w2.weight").T
            T = x_f.shape[0]
            y_r = torch.zeros(T, 768)
            for t in range(T):
                ids_t = topi[t]
                wt = sig[t, ids_t]
                wt = wt * (3.16 / (wt.sum() + 1e-12))
                for k_i in range(10):
                    eid = int(ids_t[k_i])
                    w1 = deq_mxfp4(lt(f"layers.{l}.experts.{eid}.w1.weight"), lt(f"layers.{l}.experts.{eid}.w1.weight_scale"))
                    w2 = deq_mxfp4(lt(f"layers.{l}.experts.{eid}.w2.weight"), lt(f"layers.{l}.experts.{eid}.w2.weight_scale"))
                    y_r[t] += wt[k_i] * (w2 @ sqrelu(w1 @ z[t]))
            u_r = rmsnorm(y_r, ltf(f"layers.{l}.routed_expert_norm.weight")) @ ltf(f"layers.{l}.routed_expert_up_proj.weight").T
            R = wide_write(R, u_sh + u_r, ltf(f"layers.{l}.ffn_connection.writer.write_logit"), ltf(f"layers.{l}.ffn_connection.writer.discount.retention_logit"))
        if l in (0, 5, 12, 30, 64, 71):
            print(f"  [{time.time()-t0:5.1f}s] L{l:02d} R={[round(r[0].norm().item(),2) for r in R]}")

    x_out = rmsnorm(wide_read(R, ltf("wide_residual_readout.read_logit")), ltf("norm.weight"))
    logits = x_out[-1] @ ltf("output.weight").T
    topv, topi = torch.topk(logits, 8)
    print(f"DONE in {time.time()-t0:.1f}s | layout_24_3={layout_24_3}")
    for v, i in zip(topv.tolist(), topi.tolist()):
        print(f"  tok_id={i:6d} logit={v:.3f}")

if __name__ == "__main__":
    # "The capital of France is"
    run_model([1, 2599, 9056, 1398, 10188, 1460], layout_24_3=True)
