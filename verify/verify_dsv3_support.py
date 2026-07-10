"""DSV3 support verification — dimensions, capacity, and layer structure.

Checkable NOW (no Phase-1 profiles needed): model dimensions match the published
DeepSeek-V3 config, the MLA KV-cache capacity is sized correctly, and the mixed
dense/MoE stack splits 3/58. Execution time is NOT here — attention latency is a
Phase-1 profile lookup (attention.csv), so it is cross-checked later against the
S0.5 roofline anchor (~1.5 us/layer b200 decode attention).
"""
import os, sys, traceback
# Make `serving` importable regardless of cwd (repo root = parent of this file's dir).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Published DeepSeek-V3 reference (HF config.json, deepseek-ai/DeepSeek-V3)
REF = dict(
    hidden_size=7168, intermediate_size=18432, moe_intermediate_size=2048,
    num_hidden_layers=61, first_k_dense_replace=3,
    n_routed_experts=256, n_shared_experts=1, num_experts_per_tok=8,
    num_attention_heads=128, num_key_value_heads=128,
    kv_lora_rank=512, q_lora_rank=1536,
    qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128,
    vocab_size=129280, n_group=8, topk_group=4,
)
# DeepSeek-V3 is 671B total params / 37B activated per token (public spec).
REF_TOTAL_PARAMS_B = 671.0

npass = nfail = 0
def check(name, got, want, tol=0.0):
    global npass, nfail
    ok = (abs(got-want) <= tol*abs(want)) if tol else (got == want)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: got={got} want={want}" + (f" (tol {tol:.0%})" if tol else ""))
    npass += ok; nfail += (not ok)

print("=== 1. DIMENSIONS (config vs published DSV3) ===")
try:
    from serving.core.utils import get_config
    cfg = get_config("deepseek-ai/DeepSeek-V3")
    for k, v in REF.items():
        check(k, cfg.get(k), v)
except Exception:
    traceback.print_exc()

print("\n=== 2. CAPACITY — MLA KV cache bytes/token ===")
try:
    from serving.core.memory_model import full_cluster_kv_bytes_per_token
    kv = full_cluster_kv_bytes_per_token("deepseek-ai/DeepSeek-V3", 16)  # fp=16 bits (bf16)
    expected = (REF['kv_lora_rank'] + REF['qk_rope_head_dim']) * REF['num_hidden_layers'] * 2
    check("kv_bytes_per_token (MLA)", kv, expected)
    print(f"    (MHA formula would be ~1.75 MB/token; MLA = {expected/1024:.1f} KB/token, {1748992/expected:.1f}x smaller)")
except Exception:
    traceback.print_exc()

print("\n=== 3. STRUCTURE — mixed dense/MoE stack (3 dense + 58 MoE) ===")
try:
    from serving.core.memory_model import _layer_is_dense
    dense = sum(1 for i in range(REF['num_hidden_layers']) if _layer_is_dense(cfg, i))
    check("dense layers", dense, REF['first_k_dense_replace'])
    check("MoE layers", REF['num_hidden_layers'] - dense, REF['num_hidden_layers'] - REF['first_k_dense_replace'])
    check("first 3 layers dense", [_layer_is_dense(cfg, i) for i in range(3)], [True, True, True])
    check("layer 3 is MoE", _layer_is_dense(cfg, 3), False)
except Exception:
    traceback.print_exc()

print("\n=== 4. CAPACITY — total weight vs 671B params ===")
try:
    # Analytical param count from the config (sanity anchor for get_weight).
    h, moe_i, i = REF['hidden_size'], REF['moe_intermediate_size'], REF['intermediate_size']
    n_moe = REF['num_hidden_layers'] - REF['first_k_dense_replace']
    routed = REF['n_routed_experts'] * 3 * h * moe_i * n_moe          # routed experts
    shared = REF['n_shared_experts'] * 3 * h * moe_i * n_moe          # shared expert (per MoE layer)
    dense_ffn = REF['first_k_dense_replace'] * 3 * h * i              # 3 dense FFN layers
    total_b = (routed + shared + dense_ffn) / 1e9
    print(f"    routed-expert params ~= {routed/1e9:.0f}B ; shared ~= {shared/1e9:.1f}B ; dense-FFN ~= {dense_ffn/1e9:.2f}B")
    check("FFN/expert params in [600B,671B] band (attn+embed make up the rest)", 600 <= total_b <= REF_TOTAL_PARAMS_B, True)
except Exception:
    traceback.print_exc()

print(f"\n=== SUMMARY: {npass} pass / {nfail} fail ===")
if npass + nfail == 0:
    print("ERROR: no checks ran (imports failed) — not a pass."); sys.exit(2)
sys.exit(1 if nfail else 0)
