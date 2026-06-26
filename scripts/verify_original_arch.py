"""Verify our model architecture with original GDN layers matches HF."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, "/workspace/gdn2-experiment/16_qwen3.5")

import torch
from qwen3_5_transformers import Qwen3_5GatedDeltaNet
from transformers import AutoModelForCausalLM

from qwen_gdn2 import QWEN3_5_CONFIG, Qwen3_5GDN2Model
from qwen_gdn2.load_weights import load_weights_into_qwen3_5_gdn2
from safetensors.torch import load_file
import json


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
    local_dir = Path("/workspace/gdn2-experiment/models/Qwen3.5-0.8B")
    with open(local_dir / "model.safetensors.index.json") as f:
        index = json.load(f)
    weights = {}
    for fn in sorted(set(index["weight_map"].values())):
        weights.update(load_file(local_dir / fn))

    # Monkey-patch build_gdn2_layer to use original GDN for verification.
    import qwen_gdn2.model as model_mod
    original_build = model_mod.build_gdn2_layer

    def build_original(cfg, layer_idx):
        return Qwen3_5GatedDeltaNet(_ConfigAdapter(cfg), layer_idx)

    model_mod.build_gdn2_layer = build_original
    model_mod.TransformerBlock.__init__ = lambda self, cfg, lt, li: (
        setattr(self, "layer_type", lt),
        setattr(self, "layer_idx", li),
        setattr(self, "token_mixer", Qwen3_5GatedDeltaNet(_ConfigAdapter(cfg), li) if lt == "linear_attention" else model_mod.GroupedQueryAttention(
            d_in=cfg["emb_dim"], num_heads=cfg["n_heads"], head_dim=cfg["head_dim"], num_kv_groups=cfg["n_kv_groups"], qk_norm=cfg["qk_norm"], dtype=cfg["dtype"])),
        setattr(self, "ff", model_mod.FeedForward(cfg)),
        setattr(self, "norm1", model_mod.RMSNorm(cfg["emb_dim"], eps=cfg.get("rms_norm_eps", 1e-6))),
        setattr(self, "norm2", model_mod.RMSNorm(cfg["emb_dim"], eps=cfg.get("rms_norm_eps", 1e-6))),
    )[-1]

    # Need to also patch init_gdn2_from_gdn to original loading.
    import qwen_gdn2.load_weights as lw_mod
    original_load = lw_mod.load_weights_into_qwen3_5_gdn2

    def load_original(model, params):
        def assign(left, right, tensor_name="unknown"):
            if left.shape != right.shape:
                raise ValueError(f"Shape mismatch {tensor_name}: {left.shape} vs {right.shape}")
            with torch.no_grad():
                left.copy_(right if isinstance(right, torch.Tensor) else torch.as_tensor(right, dtype=left.dtype, device=left.device))
            return left

        if "model.embed_tokens.weight" in params:
            model_prefix = "model"
        elif "model.language_model.embed_tokens.weight" in params:
            model_prefix = "model.language_model"
        else:
            raise KeyError("embed tokens not found")
        def pkey(s): return f"{model_prefix}.{s}"
        assign(model.tok_emb.weight, params[pkey("embed_tokens.weight")])
        layer_types = model.cfg.get("layer_types", ["full_attention"] * model.cfg["n_layers"])
        for l in range(model.cfg["n_layers"]):
            block = model.trf_blocks[l]
            lt = layer_types[l]
            if lt == "full_attention":
                att = block.token_mixer
                assign(att.W_query.weight, params[pkey(f"layers.{l}.self_attn.q_proj.weight")])
                assign(att.W_key.weight, params[pkey(f"layers.{l}.self_attn.k_proj.weight")])
                assign(att.W_value.weight, params[pkey(f"layers.{l}.self_attn.v_proj.weight")])
                assign(att.out_proj.weight, params[pkey(f"layers.{l}.self_attn.o_proj.weight")])
                if att.q_norm: assign(att.q_norm.weight, params[pkey(f"layers.{l}.self_attn.q_norm.weight")])
                if att.k_norm: assign(att.k_norm.weight, params[pkey(f"layers.{l}.self_attn.k_norm.weight")])
            elif lt == "linear_attention":
                lat = block.token_mixer
                prefix = f"{model_prefix}.layers.{l}.linear_attn."
                lat.dt_bias.data.copy_(params[prefix+"dt_bias"])
                lat.A_log.data.copy_(params[prefix+"A_log"])
                lat.conv1d.weight.data.copy_(params[prefix+"conv1d.weight"])
                lat.norm.weight.data.copy_(params[prefix+"norm.weight"])
                lat.out_proj.weight.data.copy_(params[prefix+"out_proj.weight"])
                lat.in_proj_qkv.weight.data.copy_(params[prefix+"in_proj_qkv.weight"])
                lat.in_proj_z.weight.data.copy_(params[prefix+"in_proj_z.weight"])
                lat.in_proj_b.weight.data.copy_(params[prefix+"in_proj_b.weight"])
                lat.in_proj_a.weight.data.copy_(params[prefix+"in_proj_a.weight"])
            assign(block.norm1.weight, params[pkey(f"layers.{l}.input_layernorm.weight")])
            assign(block.ff.fc1.weight, params[pkey(f"layers.{l}.mlp.gate_proj.weight")])
            assign(block.ff.fc2.weight, params[pkey(f"layers.{l}.mlp.up_proj.weight")])
            assign(block.ff.fc3.weight, params[pkey(f"layers.{l}.mlp.down_proj.weight")])
            assign(block.norm2.weight, params[pkey(f"layers.{l}.post_attention_layernorm.weight")])
        assign(model.final_norm.weight, params[pkey("norm.weight")])
        if "lm_head.weight" in params:
            assign(model.out_head.weight, params["lm_head.weight"])
        elif pkey("lm_head.weight") in params:
            assign(model.out_head.weight, params[pkey("lm_head.weight")])
        else:
            model.out_head.weight = model.tok_emb.weight

    lw_mod.load_weights_into_qwen3_5_gdn2 = load_original

    model = Qwen3_5GDN2Model(QWEN3_5_CONFIG).to(device=device, dtype=torch.bfloat16)
    load_original(model, weights)
    model.eval()

    hf = AutoModelForCausalLM.from_pretrained(str(local_dir), torch_dtype=torch.bfloat16, device_map=None, trust_remote_code=True).to(device)
    hf.eval()

    ids = torch.randint(0, QWEN3_5_CONFIG["vocab_size"], (1, 32), device=device)
    with torch.no_grad():
        ours = model(ids)
        theirs = hf(ids, use_cache=False).logits
    diff = (ours - theirs).abs()
    print(f"Original GDN layers: max_diff={diff.max().item():.3f}, mean={diff.mean().item():.4f}, top1_agree={(ours.argmax(-1)==theirs.argmax(-1)).float().mean().item():.3f}")


if __name__ == "__main__":
    main()
