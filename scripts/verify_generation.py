"""Greedy generation comparison between GDN2 model and HF reference."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from qwen_gdn2 import QWEN3_5_CONFIG, Qwen3_5GDN2Model, load_weights_into_qwen3_5_gdn2
from qwen_gdn2.load_weights import load_weights_into_qwen3_5_gdn2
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


def generate_ours(model, tokenizer, prompt, max_new=20):
    device = next(model.parameters()).device
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    # pad prompt to length >64 to exercise chunk mode
    if ids.shape[1] < 70:
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        ids = torch.cat([torch.full((1, 70 - ids.shape[1]), pad_id, dtype=torch.long, device=device), ids], dim=1)
    model.eval()
    out = []
    with torch.no_grad():
        for _ in range(max_new):
            logits = model(ids)
            next_t = logits[:, -1].argmax(-1, keepdim=True)
            out.append(next_t.item())
            ids = torch.cat([ids, next_t], dim=1)
    return tokenizer.decode(out, skip_special_tokens=True)


def generate_hf(model, tokenizer, prompt, max_new=20):
    device = model.device
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    out = []
    with torch.no_grad():
        for _ in range(max_new):
            logits = model(ids, use_cache=False).logits
            next_t = logits[:, -1].argmax(-1, keepdim=True)
            out.append(next_t.item())
            ids = torch.cat([ids, next_t], dim=1)
    return tokenizer.decode(out, skip_special_tokens=True)


def main():
    device = torch.device("cuda")
    weights = load_weights()
    ours = Qwen3_5GDN2Model(QWEN3_5_CONFIG).to(device=device, dtype=torch.bfloat16)
    load_weights_into_qwen3_5_gdn2(ours, weights)

    hf = AutoModelForCausalLM.from_pretrained(
        "/workspace/gdn2-experiment/models/Qwen3.5-0.8B",
        torch_dtype=torch.bfloat16,
        device_map=None,
        trust_remote_code=True,
    ).to(device)

    tokenizer = AutoTokenizer.from_pretrained("/workspace/gdn2-experiment/models/Qwen3.5-0.8B", trust_remote_code=True)
    prompt = "The capital of France is"
    print("Ours:", generate_ours(ours, tokenizer, prompt, max_new=15))
    print("HF:  ", generate_hf(hf, tokenizer, prompt, max_new=15))


if __name__ == "__main__":
    main()
