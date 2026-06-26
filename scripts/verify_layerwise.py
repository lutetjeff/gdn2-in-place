"""Layer-wise diff between our GDN2 model and the HF reference."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from transformers import AutoModelForCausalLM

from qwen_gdn2 import QWEN3_5_CONFIG, Qwen3_5GDN2Model, load_weights_into_qwen3_5_gdn2
from qwen_gdn2.load_weights import load_weights_into_qwen3_5_gdn2
from safetensors.torch import load_file
import json


def load_local_weights():
    local_dir = Path("/workspace/gdn2-experiment/models/Qwen3.5-0.8B")
    with open(local_dir / "model.safetensors.index.json") as f:
        index = json.load(f)
    weights = {}
    for fn in sorted(set(index["weight_map"].values())):
        weights.update(load_file(local_dir / fn))
    return weights


def main():
    device = torch.device("cuda")
    weights = load_local_weights()
    ours = Qwen3_5GDN2Model(QWEN3_5_CONFIG).to(device=device, dtype=torch.bfloat16)
    load_weights_into_qwen3_5_gdn2(ours, weights)
    ours.eval()

    hf = AutoModelForCausalLM.from_pretrained(
        "/workspace/gdn2-experiment/models/Qwen3.5-0.8B",
        torch_dtype=torch.bfloat16,
        device_map=None,
        trust_remote_code=True,
    ).to(device)
    hf.eval()

    ids = torch.randint(0, QWEN3_5_CONFIG["vocab_size"], (1, 32), device=device)

    ours_traces = {}
    hf_traces = {}

    def make_hook(storage, name):
        def hook(mod, inp, out):
            if isinstance(out, tuple):
                out = out[0]
            storage[name] = out.detach().clone()
        return hook

    ours.tok_emb.register_forward_hook(make_hook(ours_traces, "embed"))
    hf.model.embed_tokens.register_forward_hook(make_hook(hf_traces, "embed"))
    for i, blk in enumerate(ours.trf_blocks):
        blk.norm1.register_forward_hook(make_hook(ours_traces, f"norm1_{i}"))
        blk.norm2.register_forward_hook(make_hook(ours_traces, f"norm2_{i}"))
        blk.token_mixer.register_forward_hook(make_hook(ours_traces, f"mixer_{i}"))
        blk.ff.register_forward_hook(make_hook(ours_traces, f"ff_{i}"))
        blk.register_forward_hook(make_hook(ours_traces, f"block_{i}"))
    for i, blk in enumerate(hf.model.layers):
        blk.input_layernorm.register_forward_hook(make_hook(hf_traces, f"norm1_{i}"))
        blk.post_attention_layernorm.register_forward_hook(make_hook(hf_traces, f"norm2_{i}"))
        mixer = getattr(blk, "linear_attn", None) or getattr(blk, "self_attn", None)
        if mixer is not None:
            mixer.register_forward_hook(make_hook(hf_traces, f"mixer_{i}"))
        blk.mlp.register_forward_hook(make_hook(hf_traces, f"ff_{i}"))
        blk.register_forward_hook(make_hook(hf_traces, f"block_{i}"))
    ours.final_norm.register_forward_hook(make_hook(ours_traces, "final_norm"))
    hf.model.norm.register_forward_hook(make_hook(hf_traces, "final_norm"))
    ours.out_head.register_forward_hook(make_hook(ours_traces, "logits"))
    hf.lm_head.register_forward_hook(make_hook(hf_traces, "logits"))

    with torch.no_grad():
        ours(ids)
        hf(ids, use_cache=False)

    for name in sorted(ours_traces):
        a = ours_traces[name].float()
        b = hf_traces[name].float()
        diff = (a - b).abs()
        print(f"{name}: max={diff.max().item():.3f} mean={diff.mean().item():.4f}")


if __name__ == "__main__":
    main()
