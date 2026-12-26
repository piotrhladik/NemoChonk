import collections
import json
import os
import re

import torch

assert torch.cuda.is_available(), "ROCm/CUDA GPU is required for toolchain check"

META_DIR = os.path.join("scripts", "hf_meta")
HDR_DIR = os.path.join(META_DIR, "headers")


def load_all_tensors():
    all_tensors = {}
    for i in range(1, 5):
        with open(os.path.join(HDR_DIR, f"shard_{i}.json"), "r", encoding="utf-8") as f:
            hdr = json.load(f)
        hdr.pop("__metadata__", None)
        all_tensors.update(hdr)
    return all_tensors


def tb(info):
    return info["data_offsets"][1] - info["data_offsets"][0]


def main():
    with open(os.path.join(META_DIR, "params.json"), "r", encoding="utf-8") as f:
        params = json.load(f)

    pat = params["hybrid_layer_pattern"]
    print(f"hybrid_layer_pattern (len={len(pat)}): {pat}")
    all_tensors = load_all_tensors()
    print(f"Total tensors: {len(all_tensors):,}")

    # Notice: layer indices in safetensors vs hybrid_layer_pattern indices!
    layer_ids = sorted(
        {int(m.group(1)) for k in all_tensors if (m := re.match(r"layers\.(\d+)\.", k))}
    )
    print(f"Safetensors layer indices: min={min(layer_ids)}, max={max(layer_ids)}, count={len(layer_ids)}")
    print(f"Layer indices: {layer_ids}")

    # Check exact component signature per safetensors layer
    sig_to_layers = collections.defaultdict(list)
    for lid in layer_ids:
        keys = [k for k in all_tensors if k.startswith(f"layers.{lid}.")]
        has_experts = any(".experts." in k for k in keys)
        has_gdp = any("w_beta" in k for k in keys)
        has_dsa = any("indexer" in k for k in keys)
        has_shortcut = any("shortcut_moe" in k for k in keys)
        has_attn_conn = any("attention_connection" in k for k in keys)
        has_ffn_conn = any("ffn_connection" in k for k in keys)
        sig = (
            f"gdp={int(has_gdp)} dsa={int(has_dsa)} moe={int(has_experts)} "
            f"shortcut={int(has_shortcut)} aconn={int(has_attn_conn)} fconn={int(has_ffn_conn)}"
        )
        sig_to_layers[sig].append(lid)

    print("\n=== SAFETENSORS LAYER SIGNATURES ===")
    for sig, idxs in sorted(sig_to_layers.items()):
        print(f"  n={len(idxs):2d} | {sig} | layers={idxs}")

    # Grouped table (no per-expert spam)
    groups = collections.defaultdict(
        lambda: {"count": 0, "bytes": 0, "shapes": set(), "dtypes": set(), "layers": set()}
    )
    for k, v in all_tensors.items():
        if k.startswith("vision_encoder."):
            continue
        m_layer = re.search(r"layers\.(\d+)\.", k)
        lid = int(m_layer.group(1)) if m_layer else -1
        norm = re.sub(r"layers\.\d+\.", "layers.L.", k)
        norm = re.sub(r"experts\.\d+\.", "experts.E.", norm)
        g = groups[norm]
        g["count"] += 1
        g["bytes"] += tb(v)
        g["shapes"].add(tuple(v["shape"]))
        g["dtypes"].add(v["dtype"])
        if lid >= 0:
            g["layers"].add(lid)

    print("\n=== NON-VISION TENSOR GROUPS (layers + root, skip mtp details) ===")
    for norm in sorted(groups):
        if norm.startswith(("mtp", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")):
            continue
        g = groups[norm]
        print(
            f"  {norm:62s} | n={g['count']:5d} | L={len(g['layers']):2d} | "
            f"{','.join(sorted(g['dtypes'])):5s} | {sorted(g['shapes'])} | {g['bytes']/1e6:10.3f} MB"
        )

    # Check exact parameter counts (elements, accounting for packed FP4 U8 weights)
    # Note: safetensors stores BF16 weights for dense linear layers WITH F32 qscale_weight [out, in/32],
    # because checkpoint was quantized at FP8 block-32 during training/serving, and packed U8 for MXFP4 routed experts!
    def weight_elems(k, v):
        dt = v["dtype"]
        shape = v["shape"]
        numel = 1
        for s in shape:
            numel *= s
        if ".experts." in k and k.endswith(".weight"):
            # packed 2 FP4 values per U8 byte
            return numel * 2
        if k.endswith(".weight_scale") or k.endswith(".qscale_weight"):
            return 0  # scale tensor, not model parameter
        return numel

    total_params = sum(weight_elems(k, v) for k, v in all_tensors.items())
    vis_params = sum(weight_elems(k, v) for k, v in all_tensors.items() if k.startswith("vision_encoder."))
    routed_params = sum(weight_elems(k, v) for k, v in all_tensors.items() if ".experts." in k)
    mtp_params = sum(weight_elems(k, v) for k, v in all_tensors.items() if k.startswith("mtp"))
    mtp_routed = sum(weight_elems(k, v) for k, v in all_tensors.items() if k.startswith("mtp") and ".experts." in k)
    embed_params = sum(weight_elems(k, v) for k, v in all_tensors.items() if k in ("tok_embeddings.weight", "output.weight"))
    vis_prefixes = ("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")
    vis_params = sum(weight_elems(k, v) for k, v in all_tensors.items() if k.startswith(vis_prefixes))

    print("\n=== PARAMETER COUNTS ===")
    print(f"  Total (incl. vision + MTP): {total_params:,} ({total_params/1e9:.3f} B)")
    print(f"  Vision (+projector):        {vis_params:,} ({vis_params/1e9:.3f} B)")
    print(f"  Text (excl. vision, w/MTP): {total_params - vis_params:,} ({(total_params - vis_params)/1e9:.3f} B)")
    print(f"  Text (main only, no MTP):   {total_params - vis_params - mtp_params:,} ({(total_params - vis_params - mtp_params)/1e9:.3f} B)")
    print(f"  Main routed experts (28L):  {routed_params - mtp_routed:,} ({(routed_params - mtp_routed)/1e9:.3f} B)")
    print(f"  MTP total / MTP routed:     {mtp_params:,} ({mtp_params/1e9:.3f} B) / {mtp_routed:,} ({mtp_routed/1e9:.3f} B)")
    print(f"  Embed + LM head:            {embed_params:,} ({embed_params/1e9:.3f} B)")

    gdp_layers = {
        int(m.group(1))
        for k in all_tensors
        if (m := re.match(r"layers\.(\d+)\.attention\.w_beta", k))
    }

    def cat_fn(k):
        if k.startswith(vis_prefixes):
            return "vision_encoder_and_proj"
        if k.startswith("mtp"):
            if ".experts." in k:
                return "mtp_routed_experts_mxfp4"
            return "mtp_dense_and_router"
        if ".experts." in k:
            return "main_routed_experts_mxfp4"
        if k == "tok_embeddings.weight":
            return "tok_embeddings"
        if k == "output.weight":
            return "lm_head"
        if "shared_experts." in k:
            return "shared_experts"
        if ".ffn.ffn." in k:
            return "dense_ffn_4_layers"
        if "routed_expert_" in k or ".gate.weight" in k or "router_biases" in k:
            return "moe_latent_proj_and_router"
        if any(x in k for x in ["w_beta", "w_decay", "conv1d", "A_log", "dt_bias", "wo_gate", "o_norm"]):
            return "gdp_specific"
        if "indexer." in k:
            return "dsa_indexer"
        if ".attention." in k:
            m = re.match(r"layers\.(\d+)\.", k)
            if m and int(m.group(1)) in gdp_layers:
                return "gdp_qkv_o_proj"
            return "sparse_mqa_qkv_o_proj"
        return "norms_and_wide_residual_params"

    cat_bytes = collections.Counter()
    cat_numel = collections.Counter()
    for k, v in all_tensors.items():
        c = cat_fn(k)
        cat_bytes[c] += tb(v)
        cat_numel[c] += weight_elems(k, v)

    print("\n=== EXACT CATEGORY BREAKDOWN (SAFETENSORS BYTES & TRUE WEIGHT PARAMS) ===")
    for c in sorted(cat_bytes, key=lambda x: -cat_bytes[x]):
        b = cat_bytes[c]
        n = cat_numel[c]
        print(f"  {c:32s} | params={n/1e9:7.4f} B | st_bytes={b/1e9:8.4f} GB ({b/(1024**3):7.4f} GiB)")

    # Print exact memory & active bytes math for Part A.4
    print("\n=== EXACT QUANTIZATION FOOTPRINT & ACTIVE BYTES MODELING ===")
    # Per-element byte rates:
    # Q8_0: 34 B / 32 elems = 1.0625 B/elem (8.5 bpw)
    # Q4_K: 144 B / 256 elems = 0.5625 B/elem (4.5 bpw)
    # MXFP4: 17 B / 32 elems = 0.53125 B/elem (4.25 bpw)  [16 B packed + 1 B E8M0 scale]
    # 2.25-bit (e.g. IQ2_XXS / 2.25 bpw avg): 2.25 / 8 = 0.28125 B/elem
    # BF16/FP16: 2.0 B/elem
    # F32: 4.0 B/elem
    B_Q8 = 34.0 / 32.0
    B_Q4K = 144.0 / 256.0
    B_MXFP4 = 17.0 / 32.0
    B_225 = 2.25 / 8.0
    B_F16 = 2.0

    dense_params_linear = (
        cat_numel["shared_experts"]
        + cat_numel["moe_latent_proj_and_router"]
        + cat_numel["gdp_qkv_o_proj"]
        + cat_numel["gdp_specific"]
        + cat_numel["sparse_mqa_qkv_o_proj"]
        + cat_numel["dsa_indexer"]
    )
    # Subtract tiny 1D norms/biases from dense_params_linear? Let's measure exact 2D matrix params vs 1D params!
    dense_2d_main = 0
    dense_1d_main = 0
    router_gate_2d = 0
    shared_2d = 0
    latent_proj_2d = 0
    attn_2d = 0
    gdp_2d = 0
    indexer_2d = 0
    embed_2d = cat_numel["tok_embeddings"]
    lm_head_2d = cat_numel["lm_head"]
    mtp_2d_non_expert = 0
    mtp_1d_non_expert = 0
    mtp_expert_elems = cat_numel["mtp_routed_experts_mxfp4"]

    dense_ffn_2d = 0
    for k, v in all_tensors.items():
        if k.startswith(vis_prefixes) or ".experts." in k:
            continue
        if k.endswith(".qscale_weight") or k.endswith(".weight_scale"):
            continue
        n = 1
        for s in v["shape"]:
            n *= s
        if k.startswith("mtp"):
            if len(v["shape"]) >= 2:
                mtp_2d_non_expert += n
            else:
                mtp_1d_non_expert += n
            continue
        if k in ("tok_embeddings.weight", "output.weight"):
            continue
        if len(v["shape"]) >= 2:
            dense_2d_main += n
            if "shared_experts." in k:
                shared_2d += n
            elif ".ffn.ffn." in k:
                dense_ffn_2d += n
            elif ".gate.weight" in k:
                router_gate_2d += n
            elif "routed_expert_" in k:
                latent_proj_2d += n
            elif "indexer." in k:
                indexer_2d += n
            else:
                m = re.match(r"layers\.(\d+)\.", k)
                if m and int(m.group(1)) in gdp_layers:
                    gdp_2d += n
                else:
                    attn_2d += n
        else:
            dense_1d_main += n

    routed_main_elems = cat_numel["main_routed_experts_mxfp4"]
    n_routed_layers = 28
    n_experts_per_layer = 512
    n_topk = 10
    elems_per_expert = routed_main_elems // (n_routed_layers * n_experts_per_layer)
    assert elems_per_expert == 768 * 4096 * 2, f"unexpected {elems_per_expert}"

    print(f"  Exact 2D dense linear params (main, excl embed/lm_head/routed): {dense_2d_main:,} ({dense_2d_main/1e9:.4f} B)")
    print(f"    - GDP mixer (32L):           {gdp_2d:,} ({gdp_2d/1e9:.4f} B)")
    print(f"    - Sparse MQA (8L):           {attn_2d:,} ({attn_2d/1e9:.4f} B)")
    print(f"    - DSA indexer (8L):          {indexer_2d:,} ({indexer_2d/1e9:.4f} B)")
    print(f"    - Shared experts (28L):      {shared_2d:,} ({shared_2d/1e9:.4f} B)")
    print(f"    - Dense FFN (4L):            {dense_ffn_2d:,} ({dense_ffn_2d/1e9:.4f} B)")
    print(f"    - Latent down/up proj (28L): {latent_proj_2d:,} ({latent_proj_2d/1e9:.4f} B)")
    print(f"    - MoE router gate (28L):     {router_gate_2d:,} ({router_gate_2d/1e9:.4f} B)")
    print(f"  Exact 1D params (main norms/logits/biases): {dense_1d_main:,} ({dense_1d_main/1e6:.3f} M)")
    print(f"  Exact routed expert elems (1 expert): {elems_per_expert:,} (w1: 4096x768 + w2: 768x4096)")
    print(f"  Exact routed experts total (28*512=14,336): {routed_main_elems:,} ({routed_main_elems/1e9:.4f} B)")
    print(f"  MTP 2D non-expert: {mtp_2d_non_expert:,} ({mtp_2d_non_expert/1e9:.4f} B), 1D: {mtp_1d_non_expert:,}, routed experts: {mtp_expert_elems:,}")

    # Active bytes per token (main 72-sublayer model = 40 attn/gdp + 28 moe + 4 residual-skip?):
    # Note: tok_embeddings is a single-row lookup (3072 elems ~ 6 KB), NOT full matrix read!
    # LM head IS full matmul (262144 x 3072).
    # Routed experts active: 28 * 10 = 280 experts per token.
    active_routed_elems = n_routed_layers * n_topk * elems_per_expert
    print(f"\n  Active routed elems per token (28 * 10): {active_routed_elems:,} ({active_routed_elems/1e9:.4f} B)")
    print(f"  Active dense 2D + LM head elems per token: {(dense_2d_main + lm_head_2d):,} ({(dense_2d_main + lm_head_2d)/1e9:.4f} B)")
    print(f"  Total active params per token (excl embed lookup & MTP): {(dense_2d_main + lm_head_2d + active_routed_elems)/1e9:.4f} B")

    # Scenario (i): Q8_0 dense (incl LM head) + BF16 embed/1D + MXFP4 routed
    s1_dense_active = (dense_2d_main + lm_head_2d) * B_Q8 + dense_1d_main * B_F16
    s1_routed_active = active_routed_elems * B_MXFP4
    s1_dense_total = (dense_2d_main + lm_head_2d) * B_Q8 + embed_2d * B_Q8 + dense_1d_main * B_F16
    s1_routed_total = routed_main_elems * B_MXFP4
    print(f"\n  Scenario (i) Q8_0 dense + MXFP4 routed (main only, no MTP/vision):")
    print(f"    Total dense (incl embed+lm_head Q8_0, 1D F16): {s1_dense_total/(1024**3):.3f} GiB ({s1_dense_total/1e9:.3f} GB)")
    print(f"    Total routed (100% MXFP4):                     {s1_routed_total/(1024**3):.3f} GiB ({s1_routed_total/1e9:.3f} GB)")
    print(f"    Total model (if all in RAM/VRAM):              {(s1_dense_total+s1_routed_total)/(1024**3):.3f} GiB ({(s1_dense_total+s1_routed_total)/1e9:.3f} GB)")
    print(f"    Active bytes/tok (dense Q8_0 + LM head Q8_0):  {s1_dense_active/1e9:.3f} GB ({s1_dense_active/(1024**3):.3f} GiB)")
    print(f"    Active bytes/tok (280 routed MXFP4):           {s1_routed_active/1e9:.3f} GB ({s1_routed_active/(1024**3):.3f} GiB)")
    print(f"    Active bytes/tok TOTAL:                        {(s1_dense_active+s1_routed_active)/1e9:.3f} GB ({(s1_dense_active+s1_routed_active)/(1024**3):.3f} GiB)")

    # Scenario (ii): Mixed Q4_K/Q8_0 dense + Hot MXFP4 (30% VRAM) / Cold 2.25-bit (70% RAM)
    # Keep router gate + latent down/up? Or router gate Q8_0 + latent Q8_0, shared/gdp/attn/lm_head Q4_K (or Q8_0 embed)
    q8_dense_sub = router_gate_2d + latent_proj_2d + indexer_2d  # sensitive small projections
    q4k_dense_sub = gdp_2d + attn_2d + shared_2d + dense_ffn_2d + lm_head_2d
    s2_dense_total_vram = q8_dense_sub * B_Q8 + q4k_dense_sub * B_Q4K + embed_2d * B_Q4K + dense_1d_main * B_F16
    s2_dense_active = q8_dense_sub * B_Q8 + q4k_dense_sub * B_Q4K + dense_1d_main * B_F16
    s2_hot_vram = 0.30 * routed_main_elems * B_MXFP4
    s2_cold_ram = 0.70 * routed_main_elems * B_225
    # Active routed with 80% cache hit rate (8 hot MXFP4 in VRAM + 2 cold 2.25-bit in RAM)
    s2_routed_active_gpu = 0.80 * active_routed_elems * B_MXFP4
    s2_routed_active_cpu = 0.20 * active_routed_elems * B_225
    # Also check 100% VRAM hit rate (all hot) for Roofline Bench 1
    s2_routed_active_allhot = active_routed_elems * B_MXFP4

    # Recurrent GDP state per slot & Sparse MQA KV cache
    # GDP: 32 layers, 24 v_heads, qk_head_dim=128, v_head_dim=64 -> S: [24, 128, 64]
    gdp_state_fp32 = 32 * 24 * 128 * 64 * 4  # bytes
    gdp_state_fp16 = 32 * 24 * 128 * 64 * 2
    # Conv1d state: kernel_size=4 -> state width=3; q(3072)+k(9216)+v(4608)=16896 channels
    conv_state_fp16 = 32 * (3072 + 9216 + 4608) * 3 * 2
    # Sparse MQA KV cache: 8 layers, n_kv_heads=1, head_dim=256 (K+V = 512 elems/tok/layer)
    # fp8_kv_cache=True -> 1 B/elem + tiny scale, vs fp16 2 B/elem
    kv_per_tok_fp8 = 8 * 1 * 256 * 2 * 1
    kv_per_tok_fp16 = 8 * 1 * 256 * 2 * 2
    # DSA indexer K cache: 8 layers, head_dim=128, fp8_indexer=True -> 1 B/elem
    idx_k_per_tok_fp8 = 8 * 128 * 1

    print(f"\n  Scenario (ii) Mixed Q4_K/Q8_0 dense + Hot MXFP4 (30% VRAM) / Cold 2.25-bit (70% RAM):")
    print(f"    Dense (Q8_0 sensitive + Q4_K body + Q4_K embed + F16 1D): {s2_dense_total_vram/(1024**3):.3f} GiB ({s2_dense_total_vram/1e9:.3f} GB)")
    print(f"    Hot experts (30% MXFP4 in VRAM):                         {s2_hot_vram/(1024**3):.3f} GiB ({s2_hot_vram/1e9:.3f} GB)")
    print(f"    Cold experts (70% 2.25-bit in RAM):                      {s2_cold_ram/(1024**3):.3f} GiB ({s2_cold_ram/1e9:.3f} GB)")
    print(f"    VRAM weights total (dense + 30% hot):                    {(s2_dense_total_vram+s2_hot_vram)/(1024**3):.3f} GiB ({(s2_dense_total_vram+s2_hot_vram)/1e9:.3f} GB)")
    print(f"    GDP state / slot (FP32 / FP16):                          {gdp_state_fp32/(1024**2):.2f} MiB / {gdp_state_fp16/(1024**2):.2f} MiB")
    print(f"    GDP conv1d state / slot (FP16, K-1=3):                   {conv_state_fp16/(1024**2):.2f} MiB")
    print(f"    Sparse MQA KV cache (FP8 / FP16) @ 128K ctx:             {(kv_per_tok_fp8*131072)/(1024**2):.1f} MiB / {(kv_per_tok_fp16*131072)/(1024**2):.1f} MiB")
    print(f"    DSA indexer K cache (FP8) @ 128K ctx:                    {(idx_k_per_tok_fp8*131072)/(1024**2):.1f} MiB")
    print(f"    KV+Idx @ 1M ctx (FP8):                                   {((kv_per_tok_fp8+idx_k_per_tok_fp8)*1048576)/(1024**3):.2f} GiB")
    print(f"    Active GPU bytes/tok (dense + 80% hot MXFP4):            {(s2_dense_active+s2_routed_active_gpu)/1e9:.3f} GB ({(s2_dense_active+s2_routed_active_gpu)/(1024**3):.3f} GiB)")
    print(f"    Active CPU bytes/tok (20% cold 2.25-bit, 56 experts):    {s2_routed_active_cpu/1e6:.2f} MB ({s2_routed_active_cpu/(1024**2):.2f} MiB)")
    print(f"    Active total bytes/tok (GPU + CPU):                      {(s2_dense_active+s2_routed_active_gpu+s2_routed_active_cpu)/1e9:.3f} GB")
    print(f"    Active GPU bytes/tok (if 100% hot MXFP4):                {(s2_dense_active+s2_routed_active_allhot)/1e9:.3f} GB")
    print(f"    Single cold expert size (MXFP4 vs 2.25-bit):             {elems_per_expert*B_MXFP4/(1024**2):.4f} MiB vs {elems_per_expert*B_225/(1024**2):.4f} MiB")
    # Also compute exact dense-only Q4_K vs Q8_0 breakdown without embed
    s2_lm_head_q8_delta = lm_head_2d * (B_Q8 - B_Q4K)
    print(f"    (Note: if LM head is Q8_0 instead of Q4_K, add +{s2_lm_head_q8_delta/(1024**2):.1f} MiB VRAM & active)")

    # Print MTP summary
    print(f"\n  MTP layer (1 layer, depth=3, is_moe=true):")
    mtp_keys = sorted(k for k in all_tensors if k.startswith("mtp") and ".experts." not in k)
    for k in mtp_keys:
        v = all_tensors[k]
        print(f"    {k}: {v['dtype']} {v['shape']} ({tb(v):,} B)")

    print(f"\n  Sample dense FFN layer 1 keys:")
    for k in sorted(k for k in all_tensors if k.startswith("layers.1.")):
        v = all_tensors[k]
        print(f"    {k}: {v['dtype']} {v['shape']} ({tb(v):,} B)")

    print(f"\n  Sample GDP+MoE layer 7 non-expert keys:")
    for k in sorted(k for k in all_tensors if k.startswith("layers.7.") and ".experts." not in k):
        v = all_tensors[k]
        print(f"    {k}: {v['dtype']} {v['shape']} ({tb(v):,} B)")

    # Check shard byte totals for reference
    for i in range(1, 5):
        with open(os.path.join(HDR_DIR, f"shard_{i}.json"), "r", encoding="utf-8") as f:
            hdr = json.load(f)
        hdr.pop("__metadata__", None)
        sb = sum(tb(v) for v in hdr.values())
        print(f"  shard_{i}: {len(hdr):6d} tensors, {sb/1e9:.3f} GB")

    # Save JSON digest for doc generation
    digest = {
        "n_tensors": len(all_tensors),
        "total_safetensors_bytes": sum(tb(v) for v in all_tensors.values()),
        "hybrid_layer_pattern": pat,
        "layer_signatures": {sig: idxs for sig, idxs in sig_to_layers.items()},
        "cat_bytes": dict(cat_bytes),
        "cat_numel": dict(cat_numel),
        "elems_per_expert": elems_per_expert,
        "dense_2d_main": dense_2d_main,
        "dense_1d_main": dense_1d_main,
        "embed_2d": embed_2d,
        "lm_head_2d": lm_head_2d,
        "gdp_2d": gdp_2d,
        "attn_2d": attn_2d,
        "indexer_2d": indexer_2d,
        "shared_2d": shared_2d,
        "dense_ffn_2d": dense_ffn_2d,
        "latent_proj_2d": latent_proj_2d,
        "router_gate_2d": router_gate_2d,
        "routed_main_elems": routed_main_elems,
    }
    with open(os.path.join(META_DIR, "audit_digest.json"), "w", encoding="utf-8") as f:
        json.dump(digest, f, indent=2)


if __name__ == "__main__":
    main()
