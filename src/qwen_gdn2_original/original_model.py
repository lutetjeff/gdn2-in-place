import math
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from dataclasses import dataclass, field
from typing import List, Optional

from qwen_gdn2.model_components import (
    FeedForward,
    GroupedQueryAttention,
    RMSNorm,
    apply_rope,
    compute_rope_params,
)
from fla.layers.gated_deltanet import GatedDeltaNet
from fla.models.utils import Cache as FLACache


class TransformerBlock(nn.Module):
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
            self.token_mixer = GatedDeltaNet(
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
        else:
            raise ValueError(f"Unsupported layer type: {layer_type}")

        self.ff = FeedForward(cfg)
        self.norm1 = RMSNorm(cfg["emb_dim"], eps=cfg.get("rms_norm_eps", 1e-6))
        self.norm2 = RMSNorm(cfg["emb_dim"], eps=cfg.get("rms_norm_eps", 1e-6))

    def forward(self, x, mask, cos, sin, start_pos=0, cache=None, linear_cache=None, use_cache=False):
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
                use_cache=use_cache,
            )
        else:
            h, _, _ = self.token_mixer(
                x,
                past_key_values=linear_cache,
                use_cache=linear_cache is not None,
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
            [TransformerBlock(cfg, layer_type, idx) for idx, layer_type in enumerate(layer_types)]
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
        self.current_pos = 0

    def _create_mask(self, seq_len, device, start_pos=0):
        return None

    def forward(self, in_idx, cache=None, use_cache=False, return_hidden=False, return_hidden_before_norm=False, last_logits_only=False):
        x = self.tok_emb(in_idx)
        batch_size, num_tokens, _ = x.shape

        if cache is not None or use_cache:
            start_pos = self.current_pos
            self.current_pos = start_pos + num_tokens
        else:
            start_pos = 0
        mask = None

        for i, block in enumerate(self.trf_blocks):
            kv_cache = cache.get(i) if cache is not None else None
            if getattr(self, "gradient_checkpointing", False) and self.training:
                x, new_kv_cache = checkpoint(
                    block,
                    x,
                    mask,
                    self.cos,
                    self.sin,
                    start_pos,
                    kv_cache,
                    cache.linear_cache if cache is not None else None,
                    use_cache,
                    use_reentrant=False,
                )
            else:
                x, new_kv_cache = block(
                    x,
                    mask=mask,
                    cos=self.cos,
                    sin=self.sin,
                    start_pos=start_pos,
                    cache=kv_cache,
                    linear_cache=cache.linear_cache if cache is not None else None,
                    use_cache=use_cache,
                )
            if cache is not None and new_kv_cache is not None:
                cache.update(i, new_kv_cache)

        if return_hidden_before_norm:
            return x.to(self.cfg["dtype"])
        x = self.final_norm(x)
        if return_hidden:
            return x.to(self.cfg["dtype"])
        if last_logits_only:
            logits = self.out_head(x[:, -1:, :].to(self.cfg["dtype"]))
            return logits.squeeze(1)
        logits = self.out_head(x.to(self.cfg["dtype"]))
        return logits

    def generate(self, input_ids, max_new_tokens, eos_token_id=None, temperature=0.0, top_k=1, top_p=1.0, use_cache=True):
        self.reset_cache_state()
        generated = []
        prefix = input_ids
        with torch.no_grad():
            if use_cache:
                cache = QwenOriginalCache(len(self.trf_blocks))
                logits = self(prefix, cache=cache, use_cache=True, last_logits_only=True)
                next_token = self._sample_next(logits, temperature, top_k, top_p)
                generated.append(next_token)
                prefix = torch.cat([prefix, next_token], dim=1)
                if eos_token_id is not None and next_token.item() == eos_token_id:
                    return prefix
                for _ in range(max_new_tokens - 1):
                    logits = self(next_token, cache=cache, use_cache=True, last_logits_only=True)
                    next_token = self._sample_next(logits, temperature, top_k, top_p)
                    generated.append(next_token)
                    prefix = torch.cat([prefix, next_token], dim=1)
                    if eos_token_id is not None and next_token.item() == eos_token_id:
                        break
            else:
                logits = self(prefix, last_logits_only=True)
                next_token = self._sample_next(logits, temperature, top_k, top_p)
                generated.append(next_token)
                prefix = torch.cat([prefix, next_token], dim=1)
                if eos_token_id is not None and next_token.item() == eos_token_id:
                    return prefix
                for _ in range(max_new_tokens - 1):
                    logits = self(prefix, last_logits_only=True)
                    next_token = self._sample_next(logits, temperature, top_k, top_p)
                    generated.append(next_token)
                    prefix = torch.cat([prefix, next_token], dim=1)
                    if eos_token_id is not None and next_token.item() == eos_token_id:
                        break
        return prefix

    def _sample_next(self, logits, temperature, top_k, top_p):
        return logits.argmax(dim=-1, keepdim=True)

    def reset_cache_state(self):
        self.current_pos = 0


def _convert_native_gdn_checkpoint_to_fla(state_dict, cfg):
    """Convert a native-format GDN checkpoint using fused QKV/conv keys to the
    split q/k/v projection keys expected by FLA's GatedDeltaNet layer.

    Also normalizes full-attention layer output-projection naming: FLA's
    GatedDeltaNet uses ``o_proj``, while the GroupedQueryAttention component in
    this repo uses ``out_proj``.  We keep the linear layers as ``o_proj`` and
    full-attention layers as ``out_proj`` so load_state_dict is strict enough.
    """
    import re

    out = {}
    for k, v in state_dict.items():
        m = re.match(r"trf_blocks\.(\d+)\.token_mixer\.(in_proj_qkv|conv1d|norm|in_proj_[azb]|out_proj)\.weight", k)
        if m:
            layer_idx = int(m.group(1))
            param = m.group(2)
            layer_type = cfg.get("layer_types", ["full_attention"] * cfg["n_layers"])[layer_idx]
            base = f"trf_blocks.{layer_idx}.token_mixer"
            if layer_type == "linear_attention":
                head_k_dim = cfg["linear_key_head_dim"]
                head_v_dim = cfg["linear_value_head_dim"]
                num_k_heads = cfg["linear_num_key_heads"]
                num_v_heads = cfg["linear_num_value_heads"]
                key_dim = head_k_dim * num_k_heads
                value_dim = head_v_dim * num_v_heads
                if param == "in_proj_qkv":
                    qw, kw, vw = torch.split(v, [key_dim, key_dim, value_dim], dim=0)
                    out[f"{base}.q_proj.weight"] = qw
                    out[f"{base}.k_proj.weight"] = kw
                    out[f"{base}.v_proj.weight"] = vw
                elif param == "conv1d":
                    cq, ck, cv = torch.split(v, [key_dim, key_dim, value_dim], dim=0)
                    out[f"{base}.q_conv1d.weight"] = cq
                    out[f"{base}.k_conv1d.weight"] = ck
                    out[f"{base}.v_conv1d.weight"] = cv
                elif param == "norm":
                    out[f"{base}.o_norm.weight"] = v
                elif param == "in_proj_z":
                    out[f"{base}.g_proj.weight"] = v
                elif param == "in_proj_a":
                    out[f"{base}.a_proj.weight"] = v
                elif param == "in_proj_b":
                    out[f"{base}.b_proj.weight"] = v
                elif param == "out_proj":
                    out[f"{base}.o_proj.weight"] = v
            else:
                # full attention: keep out_proj as is
                out[k] = v
        else:
            # Rename any lingering native out_proj/o_proj mismatches for linear
            # layers (the converter above already covers the common case).
            if re.search(r"\.token_mixer\.out_proj\.weight$", k):
                out[k.replace(".token_mixer.out_proj.weight", ".token_mixer.o_proj.weight")] = v
            elif re.search(r"\.token_mixer\.o_proj\.weight$", k):
                out[k.replace(".token_mixer.o_proj.weight", ".token_mixer.out_proj.weight")] = v
            else:
                out[k] = v
    return out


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
            key_dim = lat.key_dim
            value_dim = lat.value_dim
            # split fused QKV projection into q_proj/k_proj/v_proj
            qkv_w = params[prefix + "in_proj_qkv.weight"]
            qw, kw, vw = torch.split(qkv_w, [key_dim, key_dim, value_dim], dim=0)
            lat.q_proj.weight.data.copy_(qw)
            lat.k_proj.weight.data.copy_(kw)
            lat.v_proj.weight.data.copy_(vw)

            # split fused conv1d into q_conv1d/k_conv1d/v_conv1d
            conv_w = params[prefix + "conv1d.weight"]
            cq_w, ck_w, cv_w = torch.split(conv_w, [key_dim, key_dim, value_dim], dim=0)
            lat.q_conv1d.weight.data.copy_(cq_w)
            lat.k_conv1d.weight.data.copy_(ck_w)
            lat.v_conv1d.weight.data.copy_(cv_w)

            lat.dt_bias.data.copy_(params[prefix + "dt_bias"])
            lat.A_log.data.copy_(params[prefix + "A_log"])
            lat.o_norm.weight.data.copy_(params[prefix + "norm.weight"])
            lat.o_proj.weight.data.copy_(params[prefix + "out_proj.weight"])
            lat.a_proj.weight.data.copy_(params[prefix + "in_proj_a.weight"])
            lat.b_proj.weight.data.copy_(params[prefix + "in_proj_b.weight"])
            lat.g_proj.weight.data.copy_(params[prefix + "in_proj_z.weight"])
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


@dataclass
class QwenOriginalCache:
    """Cache container compatible with FLA's Cache for full-attention and linear layers."""
    n_layers: int
    kv: List[Optional[torch.Tensor]] = field(default_factory=list)
    linear_cache: Optional[FLACache] = None

    def __post_init__(self):
        if not self.kv:
            self.kv = [None] * self.n_layers
        if self.linear_cache is None:
            self.linear_cache = FLACache()

    def get(self, layer_idx):
        return self.kv[layer_idx]

    def update(self, layer_idx, value):
        self.kv[layer_idx] = value

    def reset(self):
        self.kv = [None] * len(self.kv)
        self.linear_cache.reset()
