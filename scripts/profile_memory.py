import json, sys
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qwen_gdn2 import QWEN3_5_CONFIG, Qwen3_5GDN2Model, load_weights_into_qwen3_5_gdn2
from safetensors.torch import load_file

def mem(label):
    alloc = torch.cuda.memory_allocated() / 1e9
    reserved = torch.cuda.memory_reserved() / 1e9
    print(f"{label}: allocated={alloc:.2f} GiB, reserved={reserved:.2f} GiB")

def main():
    device = torch.device("cuda")
    model = Qwen3_5GDN2Model(QWEN3_5_CONFIG)
    local_dir = Path("/workspace/gdn2-experiment/models/Qwen3.5-0.8B")
    with open(local_dir / "model.safetensors.index.json") as f:
        index = json.load(f)
    weights = {}
    for fn in sorted(set(index["weight_map"].values())):
        weights.update(load_file(local_dir / fn))
    load_weights_into_qwen3_5_gdn2(model, weights)
    model.to(device=device, dtype=torch.bfloat16)
    model.train()
    model.gradient_checkpointing = True
    mem("after load")

    seq_len = 65536
    input_ids = torch.randint(0, QWEN3_5_CONFIG["vocab_size"], (1, seq_len), device=device)
    labels = input_ids.clone()
    mem("after input")

    hidden = model(input_ids, return_hidden=True)
    mem("after forward")

    # chunked CE
    shift_hidden = hidden[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    flat_hidden = shift_hidden.view(-1, shift_hidden.size(-1))
    flat_labels = shift_labels.view(-1)
    chunk_size = 4096
    total_loss = 0.0
    for i, start in enumerate(range(0, flat_hidden.size(0), chunk_size)):
        end = min(start + chunk_size, flat_hidden.size(0))
        logits_chunk = F.linear(flat_hidden[start:end], model.out_head.weight)
        loss_chunk = F.cross_entropy(logits_chunk.float(), flat_labels[start:end], ignore_index=-100, reduction="sum")
        total_loss = total_loss + loss_chunk
        if i == 0:
            mem(f"after chunk {i}")
    mem("after ce")

    total_loss.backward()
    mem("after backward")

if __name__ == "__main__":
    main()
