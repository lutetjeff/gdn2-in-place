import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "16_qwen3.5"))

import torch
import torch.nn as nn

from qwen3_5_transformers import Qwen3_5GatedDeltaNet

from .model_components import (
    FeedForward,
    GroupedQueryAttention,
    RMSNorm,
    apply_rope,
    compute_rope_params,
)


class _Qwen3_5ConfigAdapter:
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


class OriginalTransformerBlock(nn.Module):
    def __init__(self, cfg, layer_type, layer_idx):
        super().__init__()
        self.layer_type = layer_type
        self.layer_idx = layer_idx

        if layer_type == "full_attention":
            self.token_mixer = GroupedQueryAttention(
                d_in=cfg["emb_dim"],
                num_heads=cfg["n_heads"],
                head_dim=cfg["head_dim"],
                num_kv_groups=cfg["n_kv_groups"],
                qk_norm=cfg["qk_norm"],
                dtype=cfg["dtype"],
            )
        elif layer_type == "linear_attention":
            self.token_mixer = Qwen3_5GatedDeltaNet(_Qwen3_5ConfigAdapter(cfg), layer_idx)
        else:
            raise ValueError(f"Unsupported layer type: {layer_type}")

        self.ff = FeedForward(cfg)
        self.norm1 = RMSNorm(cfg["emb_dim"], eps=cfg.get("rms_norm_eps", 1e-6))
        self.norm2 = RMSNorm(cfg["emb_dim"], eps=cfg.get("rms_norm_eps", 1e-6))

    def forward(self, x, mask, cos, sin, start_pos=0, cache=None, linear_cache=None):
        shortcut = x
        x = self.norm1(x)

        if self.layer_type == "full_attention":
            h, next_kv_cache = self.token_mixer(
                x,
                mask=mask,
                cos=cos,
                sin=sin,
                start_pos=start_pos,
                cache=cache,
            )
        else:
            h = self.token_mixer(
                x,
                cache_params=linear_cache,
                cache_position=None,
                attention_mask=None,
            )
            next_kv_cache = None

        x = h + shortcut

        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = x + shortcut

        return x, next_kv_cache


class Qwen3_5OriginalModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"], dtype=cfg["dtype"])

        layer_types = cfg.get("layer_types", ["full_attention"] * cfg["n_layers"])
        if len(layer_types) != cfg["n_layers"]:
            raise ValueError("len(layer_types) must equal n_layers")

        self.trf_blocks = nn.ModuleList(
            [OriginalTransformerBlock(cfg, layer_type, idx) for idx, layer_type in enumerate(layer_types)]
        )

        self.final_norm = RMSNorm(cfg["emb_dim"], eps=cfg.get("rms_norm_eps", 1e-6))
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False, dtype=cfg["dtype"])

        head_dim = cfg["emb_dim"] // cfg["n_heads"] if cfg["head_dim"] is None else cfg["head_dim"]
        cos, sin = compute_rope_params(
            head_dim=head_dim,
            theta_base=cfg["rope_base"],
            context_length=cfg["context_length"],
            partial_rotary_factor=cfg.get("partial_rotary_factor", 1.0),
            dtype=torch.float32,
        )
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.cfg = cfg

    def _create_mask(self, seq_len, device, start_pos=0):
        end_pos = start_pos + seq_len
        ones = torch.ones((end_pos, end_pos), device=device, dtype=torch.bool)
        mask_full = torch.triu(ones, diagonal=1)
        return mask_full[start_pos:end_pos, :end_pos][None, None, :, :]

    def forward(self, in_idx):
        x = self.tok_emb(in_idx)
        num_tokens = x.shape[1]
        mask = self._create_mask(num_tokens, x.device, start_pos=0)

        for block in self.trf_blocks:
            x, _ = block(x, mask=mask, cos=self.cos, sin=self.sin)

        x = self.final_norm(x)
        logits = self.out_head(x.to(self.cfg["dtype"]))
        return logits


def load_weights_into_qwen3_5_original(model, params):
    def assign(left, right, tensor_name="unknown"):
        if left.shape != right.shape:
            raise ValueError(
                f"Shape mismatch in tensor '{tensor_name}'. Left: {left.shape}, Right: {right.shape}"
            )
        with torch.no_grad():
            if isinstance(right, torch.Tensor):
                left.copy_(right)
            else:
                left.copy_(torch.as_tensor(right, dtype=left.dtype, device=left.device))
        return left

    if "model.embed_tokens.weight" in params:
        model_prefix = "model"
    elif "model.language_model.embed_tokens.weight" in params:
        model_prefix = "model.language_model"
    else:
        raise KeyError("Could not find embed token weights in checkpoint.")

    def pkey(suffix):
        return f"{model_prefix}.{suffix}"

    assign(model.tok_emb.weight, params[pkey("embed_tokens.weight")])

    n_layers = model.cfg["n_layers"]
    layer_types = model.cfg.get("layer_types", ["full_attention"] * n_layers)

    for l in range(n_layers):
        block = model.trf_blocks[l]
        layer_type = layer_types[l]

        if layer_type == "full_attention":
            att = block.token_mixer
            assign(att.W_query.weight, params[pkey(f"layers.{l}.self_attn.q_proj.weight")])
            assign(att.W_key.weight, params[pkey(f"layers.{l}.self_attn.k_proj.weight")])
            assign(att.W_value.weight, params[pkey(f"layers.{l}.self_attn.v_proj.weight")])
            assign(att.out_proj.weight, params[pkey(f"layers.{l}.self_attn.o_proj.weight")])
            if att.q_norm is not None:
                assign(att.q_norm.weight, params[pkey(f"layers.{l}.self_attn.q_norm.weight")])
            if att.k_norm is not None:
                assign(att.k_norm.weight, params[pkey(f"layers.{l}.self_attn.k_norm.weight")])

        elif layer_type == "linear_attention":
            lat = block.token_mixer
            prefix = f"{model_prefix}.layers.{l}.linear_attn."
            lat.dt_bias.data.copy_(params[prefix + "dt_bias"])
            lat.A_log.data.copy_(params[prefix + "A_log"])
            lat.conv1d.weight.data.copy_(params[prefix + "conv1d.weight"])
            lat.norm.weight.data.copy_(params[prefix + "norm.weight"])
            lat.out_proj.weight.data.copy_(params[prefix + "out_proj.weight"])
            lat.in_proj_qkv.weight.data.copy_(params[prefix + "in_proj_qkv.weight"])
            lat.in_proj_z.weight.data.copy_(params[prefix + "in_proj_z.weight"])
            lat.in_proj_b.weight.data.copy_(params[prefix + "in_proj_b.weight"])
            lat.in_proj_a.weight.data.copy_(params[prefix + "in_proj_a.weight"])

        else:
            raise ValueError(f"Unsupported layer type: {layer_type}")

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
        print("Model uses weight tying.")
