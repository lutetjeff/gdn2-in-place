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

def chunked_ce_with_backward(hidden, labels, lm_head, chunk_size=2048):
    shift_hidden = hidden[:, :-1, :]
    shift_labels = labels[:, 1:].contiguous()
    b, seq_len, d = shift_hidden.shape
    hidden_grad = torch.zeros_like(shift_hidden)
    total_loss = 0.0
    total_count = 0
    flat_labels = shift_labels.view(-1)
    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        h_chunk = shift_hidden[:, start:end, :].reshape(-1, d).detach().requires_grad_(True)
        l_chunk = flat_labels[start:end]
        logits = F.linear(h_chunk, lm_head.weight)
        loss = F.cross_entropy(logits.float(), l_chunk, ignore_index=-100, reduction='sum')
        loss.backward()
        hidden_grad[:, start:end, :] += h_chunk.grad.view(b, end-start, d)
        total_loss += loss.item()
        total_count += int((l_chunk != -100).sum().item())
    avg = total_loss / max(total_count, 1)
    hidden_grad /= max(total_count, 1)
    shift_hidden.backward(hidden_grad)
    return avg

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

    seq_len = 262144
    input_ids = torch.randint(0, QWEN3_5_CONFIG["vocab_size"], (1, seq_len), device=device)
    labels = input_ids.clone()
    mem("after input")

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        hidden = model(input_ids, return_hidden=True)
    mem("after forward")

    avg_loss = chunked_ce_with_backward(hidden, labels, model.out_head, chunk_size=2048)
    mem(f"after ce backward, loss={avg_loss:.4f}")

if __name__ == "__main__":
    main()
