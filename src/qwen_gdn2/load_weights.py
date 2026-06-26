import torch

from .gdn2_layer import init_gdn2_from_gdn


def load_weights_into_qwen3_5_gdn2(model, params):
    """Load a Qwen3.5 checkpoint into a GDN2-swapped model.

    `params` is a state_dict using the HuggingFace Qwen3.5 naming convention.
    """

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

    assign(model.tok_emb.weight, params[pkey("embed_tokens.weight")], pkey("embed_tokens.weight"))

    n_layers = model.cfg["n_layers"]
    layer_types = model.cfg.get("layer_types", ["full_attention"] * n_layers)

    for l in range(n_layers):
        block = model.trf_blocks[l]
        layer_type = layer_types[l]

        if layer_type == "full_attention":
            att = block.token_mixer
            assign(att.W_query.weight, params[pkey(f"layers.{l}.self_attn.q_proj.weight")],
                   pkey(f"layers.{l}.self_attn.q_proj.weight"))
            assign(att.W_key.weight, params[pkey(f"layers.{l}.self_attn.k_proj.weight")],
                   pkey(f"layers.{l}.self_attn.k_proj.weight"))
            assign(att.W_value.weight, params[pkey(f"layers.{l}.self_attn.v_proj.weight")],
                   pkey(f"layers.{l}.self_attn.v_proj.weight"))
            assign(att.out_proj.weight, params[pkey(f"layers.{l}.self_attn.o_proj.weight")],
                   pkey(f"layers.{l}.self_attn.o_proj.weight"))
            if att.q_norm is not None:
                assign(att.q_norm.weight, params[pkey(f"layers.{l}.self_attn.q_norm.weight")],
                       pkey(f"layers.{l}.self_attn.q_norm.weight"))
            if att.k_norm is not None:
                assign(att.k_norm.weight, params[pkey(f"layers.{l}.self_attn.k_norm.weight")],
                       pkey(f"layers.{l}.self_attn.k_norm.weight"))

        elif layer_type == "linear_attention":
            init_gdn2_from_gdn(block.token_mixer, params, l, model_prefix=model_prefix)

        else:
            raise ValueError(f"Unsupported layer type: {layer_type}")

        assign(block.norm1.weight, params[pkey(f"layers.{l}.input_layernorm.weight")],
               pkey(f"layers.{l}.input_layernorm.weight"))
        assign(block.ff.fc1.weight, params[pkey(f"layers.{l}.mlp.gate_proj.weight")],
               pkey(f"layers.{l}.mlp.gate_proj.weight"))
        assign(block.ff.fc2.weight, params[pkey(f"layers.{l}.mlp.up_proj.weight")],
               pkey(f"layers.{l}.mlp.up_proj.weight"))
        assign(block.ff.fc3.weight, params[pkey(f"layers.{l}.mlp.down_proj.weight")],
               pkey(f"layers.{l}.mlp.down_proj.weight"))
        assign(block.norm2.weight, params[pkey(f"layers.{l}.post_attention_layernorm.weight")],
               pkey(f"layers.{l}.post_attention_layernorm.weight"))

    assign(model.final_norm.weight, params[pkey("norm.weight")], pkey("norm.weight"))

    if "lm_head.weight" in params:
        assign(model.out_head.weight, params["lm_head.weight"], "lm_head.weight")
    elif pkey("lm_head.weight") in params:
        assign(model.out_head.weight, params[pkey("lm_head.weight")], pkey("lm_head.weight"))
    else:
        model.out_head.weight = model.tok_emb.weight
        print("Model uses weight tying.")
