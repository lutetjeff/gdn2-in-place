import sys
import types

import torch
import torch.nn as nn
from fla.modules import FusedRMSNormSwishGate


def _import_upstream_gdn2():
    """Import the upstream FLA GatedDeltaNet2 layer."""
    from fla.layers.gdn2 import GatedDeltaNet2

    return GatedDeltaNet2


GatedDeltaNet2 = _import_upstream_gdn2()


def build_gdn2_layer(cfg, layer_idx):
    """Build a GatedDeltaNet2 token mixer configured for Qwen3.5 linear layers."""
    return GatedDeltaNet2(
        hidden_size=cfg["emb_dim"],
        expand_v=1.0,
        head_dim=cfg["linear_key_head_dim"],
        num_heads=cfg["linear_num_key_heads"],
        num_v_heads=cfg["linear_num_value_heads"],
        mode="chunk",
        use_short_conv=True,
        conv_size=cfg["linear_conv_kernel_dim"],
        conv_bias=False,
        layer_idx=layer_idx,
        norm_eps=cfg.get("rms_norm_eps", 1e-6),
    )


def init_gdn2_from_gdn(layer: GatedDeltaNet2, gdn_state: dict, layer_idx: int, model_prefix: str = "model"):
    """Load a GDN2 layer with function-preserving weights from an original GDN checkpoint.

    The source checkpoint uses the HuggingFace Qwen3.5 naming scheme:
        {model_prefix}.layers.{layer_idx}.linear_attn.<name>
    """
    prefix = f"{model_prefix}.layers.{layer_idx}.linear_attn."

    def get(key):
        return gdn_state[prefix + key]

    hidden_size = layer.hidden_size
    num_heads = layer.num_heads
    num_v_heads = layer.num_v_heads
    head_k_dim = layer.head_k_dim
    head_v_dim = layer.head_v_dim
    key_dim = layer.key_dim
    value_dim = layer.value_dim
    ref = layer.q_proj.weight
    device, dtype = ref.device, ref.dtype

    # Replace f_proj/g_proj with single linear layers so we can replicate the
    # original scalar projections exactly. Also replace the output norm with the
    # swish-gated variant used by the original/local GDN2 implementation.
    layer.f_proj = nn.Linear(hidden_size, key_dim, bias=False, device=device, dtype=dtype)
    layer.g_proj = nn.Linear(hidden_size, value_dim, bias=False, device=device, dtype=dtype)
    layer.o_norm = FusedRMSNormSwishGate(
        head_v_dim,
        eps=layer.o_norm.eps,
        device=device,
        dtype=dtype,
    )

    # in_proj_qkv -> q_proj / k_proj / v_proj
    qkv_w = get("in_proj_qkv.weight")
    qw, kw, vw = torch.split(qkv_w, [key_dim, key_dim, value_dim], dim=0)
    layer.q_proj.weight.data.copy_(qw)
    layer.k_proj.weight.data.copy_(kw)
    layer.v_proj.weight.data.copy_(vw)

    # Single causal conv -> three depthwise short convs (depthwise + SiLU is
    # element-wise, so splitting channels preserves the function).
    conv_w = get("conv1d.weight")  # [key_dim*2+value_dim, 1, kernel_size]
    cq_w, ck_w, cv_w = torch.split(conv_w, [key_dim, key_dim, value_dim], dim=0)
    layer.q_conv1d.weight.data.copy_(cq_w)
    layer.k_conv1d.weight.data.copy_(ck_w)
    layer.v_conv1d.weight.data.copy_(cv_w)

    # Decay: tile the original per-head scalar projection across key channels.
    a_w = get("in_proj_a.weight")  # [num_v_heads, hidden_size]
    f_w = torch.empty(key_dim, hidden_size, dtype=a_w.dtype, device=a_w.device)
    for c in range(key_dim):
        head = c // head_k_dim
        f_w[c].copy_(a_w[head])
    # f_proj and g_proj may be a single Linear (after init_gdn2_from_gdn) or a
    # small MLP (default FLA). Use getattr for compatibility.
    if isinstance(layer.f_proj, nn.Linear):
        layer.f_proj.weight.data.copy_(f_w)
    else:
        layer.f_proj[0].weight.data.copy_(f_w)

    layer.A_log.data.copy_(get("A_log"))

    dt_bias_src = get("dt_bias")  # [num_v_heads]
    dt_bias_dst = torch.empty(key_dim, dtype=dt_bias_src.dtype, device=dt_bias_src.device)
    for c in range(key_dim):
        dt_bias_dst[c] = dt_bias_src[c // head_k_dim]
    layer.dt_bias.data.copy_(dt_bias_dst)

    # Erase gate: tile original beta projection across key channels.
    b_w = get("in_proj_b.weight")  # [num_v_heads, hidden_size]
    b_proj_w = torch.empty(key_dim, hidden_size, dtype=b_w.dtype, device=b_w.device)
    for c in range(key_dim):
        b_proj_w[c].copy_(b_w[c // head_k_dim])
    layer.b_proj.weight.data.copy_(b_proj_w)

    # Write gate: tile original beta projection across value channels.
    w_proj_w = torch.empty(value_dim, hidden_size, dtype=b_w.dtype, device=b_w.device)
    for c in range(value_dim):
        w_proj_w[c].copy_(b_w[c // head_v_dim])
    layer.w_proj.weight.data.copy_(w_proj_w)

    # Output gate and norm.
    if isinstance(layer.g_proj, nn.Linear):
        layer.g_proj.weight.data.copy_(get("in_proj_z.weight"))
    else:
        layer.g_proj[0].weight.data.copy_(get("in_proj_z.weight"))
    layer.o_norm.weight.data.copy_(get("norm.weight"))
    layer.o_proj.weight.data.copy_(get("out_proj.weight"))

    # Prevent any later Xavier-style re-init from overwriting loaded weights.
    for m in [layer.f_proj, layer.g_proj, layer.q_proj, layer.k_proj, layer.v_proj,
              layer.b_proj, layer.w_proj, layer.o_proj]:
        m._is_hf_initialized = True

    return layer
