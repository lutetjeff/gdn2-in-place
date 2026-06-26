"""Verify cached generation matches no-cache generation."""

import sys
from pathlib import Path
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from transformers import AutoTokenizer

from qwen_gdn2 import QWEN3_5_CONFIG, Qwen3_5GDN2Model, load_weights_into_qwen3_5_gdn2
from safetensors.torch import load_file
import json


def load_weights():
    local_dir = Path("/workspace/gdn2-experiment/models/Qwen3.5-0.8B")
    with open(local_dir / "model.safetensors.index.json") as f:
        index = json.load(f)
    weights = {}
    for fn in sorted(set(index["weight_map"].values())):
        weights.update(load_file(local_dir / fn))
    return weights


def compare_generation(model, tokenizer, prompt, prompt_len, max_new, device):
    # Build prompt of exact length by repeating a base prompt and truncating/padding.
    base = "The capital of France is Paris. " * 300
    tokens = tokenizer(base, return_tensors="pt").input_ids[0]
    if len(tokens) < prompt_len:
        tokens = tokens.tile((prompt_len // len(tokens)) + 1)[:prompt_len]
    else:
        tokens = tokens[:prompt_len]
    input_ids = tokens.unsqueeze(0).to(device)

    # No-cache generation
    model.reset_cache_state()
    model.eval()
    with torch.no_grad():
        out_nocache = model.generate(input_ids, max_new_tokens=max_new, use_cache=False)
    text_nocache = tokenizer.decode(out_nocache[0], skip_special_tokens=True)

    # Cached generation
    model.reset_cache_state()
    with torch.no_grad():
        out_cache = model.generate(input_ids, max_new_tokens=max_new, use_cache=True)
    text_cache = tokenizer.decode(out_cache[0], skip_special_tokens=True)

    agree = (out_nocache[0, -max_new:] == out_cache[0, -max_new:]).float().mean().item()
    return agree, text_nocache, text_cache


def main():
    device = torch.device("cuda")
    weights = load_weights()
    tokenizer = AutoTokenizer.from_pretrained("/workspace/gdn2-experiment/models/Qwen3.5-0.8B", trust_remote_code=True)

    model = Qwen3_5GDN2Model(QWEN3_5_CONFIG).to(device=device, dtype=torch.bfloat16)
    load_weights_into_qwen3_5_gdn2(model, weights)
    model.eval()

    # 5-token prompt + 20-token decode
    print("=== 5-token prompt + 20-token decode ===")
    agree, text_nc, text_c = compare_generation(model, tokenizer, "", 5, 20, device)
    print(f"Agreement: {agree:.3f}")
    print(f"No-cache: {text_nc[:200]}")
    print(f"Cached:   {text_c[:200]}")

    # 120-token prompt + 20-token decode
    print("\n=== 120-token prompt + 20-token decode ===")
    agree, text_nc, text_c = compare_generation(model, tokenizer, "", 120, 20, device)
    print(f"Agreement: {agree:.3f}")

    # 4096-token prompt + 16-token decode
    print("\n=== 4096-token prompt + 16-token decode ===")
    torch.cuda.synchronize()
    start = time.time()
    agree, text_nc, text_c = compare_generation(model, tokenizer, "", 4096, 16, device)
    torch.cuda.synchronize()
    elapsed = time.time() - start
    print(f"Time: {elapsed:.1f}s")
    print(f"Agreement: {agree:.3f}")
    print(f"Cached text: {text_c[-200:]}")


if __name__ == "__main__":
    main()
