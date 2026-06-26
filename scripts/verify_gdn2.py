"""Verify the GDN2-swapped Qwen3.5 model matches the original HF checkpoint."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from qwen_gdn2 import QWEN3_5_CONFIG, Qwen3_5GDN2Model, load_weights_into_qwen3_5_gdn2


def load_hf_weights(repo_id="Qwen/Qwen3.5-0.8B"):
    local_dir = Path("/workspace/gdn2-experiment/models") / repo_id.split("/")[-1]
    if not local_dir.exists():
        snapshot_download(repo_id=repo_id, local_dir=str(local_dir))
    index_path = local_dir / "model.safetensors.index.json"
    import json

    with open(index_path, "r") as f:
        index = json.load(f)

    weights = {}
    for filename in sorted(set(index["weight_map"].values())):
        shard = load_file(local_dir / filename)
        weights.update(shard)
    return weights


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Loading HF weights...")
    weights = load_hf_weights()

    print("Building GDN2 model...")
    model = Qwen3_5GDN2Model(QWEN3_5_CONFIG).to(device=device, dtype=torch.bfloat16)
    load_weights_into_qwen3_5_gdn2(model, weights)
    model.eval()

    print("Loading HF reference model...")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hf_model = AutoModelForCausalLM.from_pretrained(
        "/workspace/gdn2-experiment/models/Qwen3.5-0.8B",
        torch_dtype=torch.bfloat16,
        device_map=None,
        trust_remote_code=True,
    ).to(device)
    hf_model.eval()

    tokenizer = AutoTokenizer.from_pretrained("/workspace/gdn2-experiment/models/Qwen3.5-0.8B", trust_remote_code=True)
    prompt = "The capital of France is"
    base_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    # Repeat to make sure we can test a range of lengths.
    base_ids = base_ids.repeat(1, 12)
    for length in [8, 16, 32, 64]:
        if base_ids.shape[1] < length:
            continue
        ids = base_ids[:, :length]
        with torch.no_grad():
            ours = model(ids)
            theirs = hf_model(ids, use_cache=False).logits
        diff = (ours - theirs).abs()
        print(
            f"seq_len={length}: max_diff={diff.max().item():.3f}, "
            f"mean_diff={diff.mean().item():.4f}, "
            f"top1_agree={(ours.argmax(-1) == theirs.argmax(-1)).float().mean().item():.3f}"
        )


if __name__ == "__main__":
    main()
