"""Compare a single GDN2 layer (tied init) against the original Qwen3.5 GDN layer."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, "/workspace/gdn2-experiment/16_qwen3.5")

import torch
import torch.nn.functional as F
from qwen3_5_transformers import Qwen3_5GatedDeltaNet

from qwen_gdn2 import QWEN3_5_CONFIG
from qwen_gdn2.gdn2_layer import GatedDeltaNet2, init_gdn2_from_gdn


class _ConfigAdapter:
    def __init__(self, cfg):
        self.hidden_size = cfg["emb_dim"]
        self.linear_num_value_heads = cfg["linear_num_value_heads"]
        self.linear_num_key_heads = cfg["linear_num_key_heads"]
        self.linear_key_head_dim = cfg["linear_key_head_dim"]
        self.linear_value_head_dim = cfg["linear_value_head_dim"]
        self.linear_conv_kernel_dim = cfg["linear_conv_kernel_dim"]
        self.hidden_act = "silu"
        self.rms_norm_eps = cfg.get("rms_norm_eps", 1e-6)
        self.dtype = cfg.get("dtype", None)


def main():
    device = torch.device("cuda")
    cfg = QWEN3_5_CONFIG
    layer_idx = 0

    gdn = Qwen3_5GatedDeltaNet(_ConfigAdapter(cfg), layer_idx)
    gdn2 = GatedDeltaNet2(
        hidden_size=cfg["emb_dim"],
        head_dim=cfg["linear_key_head_dim"],
        num_heads=cfg["linear_num_key_heads"],
        num_v_heads=cfg["linear_num_value_heads"],
        expand_v=1.0,
        conv_size=cfg["linear_conv_kernel_dim"],
        norm_eps=cfg["rms_norm_eps"],
        layer_idx=layer_idx,
    )
    gdn = gdn.to(device=device, dtype=torch.bfloat16)
    gdn2 = gdn2.to(device=device, dtype=torch.bfloat16)

    # Build a synthetic state_dict for the original layer.
    state = {k: v.clone() for k, v in gdn.state_dict().items()}
    # Prefix required by init_gdn2_from_gdn
    full_state = {f"model.layers.{layer_idx}.linear_attn.{k}": v for k, v in state.items()}
    init_gdn2_from_gdn(gdn2, full_state, layer_idx, model_prefix="model")

    x = torch.randn(1, 64, cfg["emb_dim"], dtype=torch.bfloat16, device=device)
    with torch.no_grad():
        y_gdn = gdn(x)
        y_gdn2, _, _ = gdn2(x)

    diff = (y_gdn - y_gdn2).abs()
    print(f"GDN  output first 5: {y_gdn[0, 0, :5].tolist()}")
    print(f"GDN2 output first 5: {y_gdn2[0, 0, :5].tolist()}")
    print(f"max_diff={diff.max().item():.3f}, mean_diff={diff.mean().item():.4f}")

    # Check internal gate pre-activations match.
    with torch.no_grad():
        b_gdn = torch.sigmoid(F.linear(x, gdn.in_proj_b.weight))
        b_gdn2 = torch.sigmoid(F.linear(x, gdn2.b_proj.weight))
        print(f"beta max diff: {(b_gdn - b_gdn2).abs().max().item():.4f}")

        a_gdn = gdn.A_log.float().exp() * F.softplus(F.linear(x.float(), gdn.in_proj_a.weight.float()) + gdn.dt_bias)
        a_gdn2 = gdn2.A_log.float().exp().repeat_interleave(gdn2.head_k_dim) * F.softplus(
            F.linear(x.float(), gdn2.f_proj.weight.float()) + gdn2.dt_bias
        )
        a_gdn2 = a_gdn2.view(1, 64, gdn2.num_heads, gdn2.head_k_dim)
        a_gdn = a_gdn.unsqueeze(-1)
        print(f"decay max diff: {(a_gdn - a_gdn2).abs().max().item():.4f}")


if __name__ == "__main__":
    main()
