"""Compare pretrained layer 0 GDN vs GDN2."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, "/workspace/gdn2-experiment/16_qwen3.5")

import torch
from qwen3_5_transformers import Qwen3_5GatedDeltaNet
from safetensors.torch import load_file
import json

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

    local_dir = Path("/workspace/gdn2-experiment/models/Qwen3.5-0.8B")
    with open(local_dir / "model.safetensors.index.json") as f:
        index = json.load(f)
    weights = {}
    for fn in sorted(set(index["weight_map"].values())):
        weights.update(load_file(local_dir / fn))

    gdn = Qwen3_5GatedDeltaNet(_ConfigAdapter(cfg), layer_idx).to(device=device, dtype=torch.bfloat16)
    prefix = f"model.language_model.layers.{layer_idx}.linear_attn."
    gdn.load_state_dict({k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)})

    gdn2 = GatedDeltaNet2(
        hidden_size=cfg["emb_dim"],
        head_dim=cfg["linear_key_head_dim"],
        num_heads=cfg["linear_num_key_heads"],
        num_v_heads=cfg["linear_num_value_heads"],
        expand_v=1.0,
        conv_size=cfg["linear_conv_kernel_dim"],
        norm_eps=cfg["rms_norm_eps"],
        layer_idx=layer_idx,
    ).to(device=device, dtype=torch.bfloat16)
    init_gdn2_from_gdn(gdn2, weights, layer_idx, model_prefix="model.language_model")

    x = torch.randn(1, 64, cfg["emb_dim"], dtype=torch.bfloat16, device=device)
    with torch.no_grad():
        y_gdn = gdn(x)
        y_gdn2, _, _ = gdn2(x)
    diff = (y_gdn - y_gdn2).abs()
    print(f"pretrained layer {layer_idx}: max_diff={diff.max().item():.4f}, mean={diff.mean().item():.5f}")


if __name__ == "__main__":
    main()
