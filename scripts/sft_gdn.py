"""SFT script for the GDN2-swapped Qwen3.5 model on long-context datasets."""

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_from_disk
from safetensors.torch import load_file
from torch.optim import AdamW
from torch.utils.data import DataLoader

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qwen_gdn2_original import Qwen3_5OriginalModel, load_weights_into_qwen3_5_original
from qwen_gdn2.config import QWEN3_5_CONFIG


def build_model(device):
    model = Qwen3_5OriginalModel(QWEN3_5_CONFIG)
    local_dir = Path("/workspace/gdn2-experiment/models/Qwen3.5-0.8B")
    from safetensors.torch import load_file
    with open(local_dir / "model.safetensors.index.json") as f:
        index = json.load(f)
    weights = {}
    for fn in sorted(set(index["weight_map"].values())):
        weights.update(load_file(local_dir / fn))
    load_weights_into_qwen3_5_original(model, weights)
    return model.to(device=device, dtype=torch.bfloat16)


def get_gate_param_groups(model, gate_lr, backbone_lr):
    gate_names = ["b_proj", "w_proj", "f_proj", "A_log", "dt_bias"]
    gate_params = []
    backbone_params = []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(g in n for g in gate_names):
            gate_params.append(p)
        else:
            backbone_params.append(p)
    return [
        {"params": gate_params, "lr": gate_lr, "weight_decay": 0.0},
        {"params": backbone_params, "lr": backbone_lr, "weight_decay": 0.01},
    ]


def freeze_backbone(model):
    gate_names = ["b_proj", "w_proj", "f_proj", "A_log", "dt_bias"]
    for n, p in model.named_parameters():
        p.requires_grad = any(g in n for g in gate_names)


def collate_fn(batch):
    max_len = max(len(b["input_ids"]) for b in batch)
    input_ids = []
    labels = []
    for b in batch:
        ids = b["input_ids"]
        lbl = b["labels"]
        pad_len = max_len - len(ids)
        if pad_len > 0:
            ids = [0] * pad_len + ids
            lbl = [-100] * pad_len + lbl
        input_ids.append(ids)
        labels.append(lbl)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def chunked_cross_entropy_with_backward(hidden_states, labels, lm_head, chunk_size=2048, ignore_index=-100, loss_scale=1.0):
    """Memory-efficient cross-entropy that never materialises full logits or retains all chunk graphs.

    Computes per-chunk losses and gradients w.r.t. the language-modeling head, accumulates
    the hidden-state gradient, and back-propagates through the model once.
    Returns the scalar average loss (unscaled).
    """
    # Shift so that position t predicts token t+1.
    shift_hidden = hidden_states[:, :-1, :]
    shift_labels = labels[:, 1:].contiguous()
    b, seq_len, d = shift_hidden.shape

    # Accumulator for the gradient of the loss w.r.t. shift_hidden.
    hidden_grad = torch.zeros_like(shift_hidden)
    total_loss = 0.0
    total_count = 0

    flat_labels = shift_labels.view(-1)
    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        # Work on a detached chunk so the per-chunk logits graph can be freed
        # immediately after its backward pass.
        h_chunk = shift_hidden[:, start:end, :].reshape(-1, d).detach().requires_grad_(True)
        l_chunk = flat_labels[start:end]

        logits_chunk = F.linear(h_chunk, lm_head.weight)
        loss_chunk = F.cross_entropy(
            logits_chunk.float(),
            l_chunk,
            ignore_index=ignore_index,
            reduction="sum",
        )
        (loss_chunk * loss_scale).backward()

        hidden_grad[:, start:end, :] += h_chunk.grad.view(b, end - start, d)
        total_loss += loss_chunk.item()
        total_count += int((l_chunk != ignore_index).sum().item())

    if total_count == 0:
        avg_loss = 0.0
    else:
        avg_loss = total_loss / total_count
        hidden_grad *= loss_scale / total_count

    # Propagate the accumulated hidden gradient back into the model.
    if shift_hidden.requires_grad:
        shift_hidden.backward(hidden_grad)

    return avg_loss


def chunked_cross_entropy_eval(hidden_states, labels, lm_head, chunk_size=2048, ignore_index=-100):
    """Like chunked_cross_entropy_with_backward but without any backward pass."""
    shift_hidden = hidden_states[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    flat_hidden = shift_hidden.view(-1, shift_hidden.size(-1))
    flat_labels = shift_labels.view(-1)

    total_loss = torch.tensor(0.0, device=flat_hidden.device, dtype=torch.float32)
    total_count = torch.tensor(0, device=flat_hidden.device, dtype=torch.int64)

    for start in range(0, flat_hidden.size(0), chunk_size):
        end = min(start + chunk_size, flat_hidden.size(0))
        logits_chunk = F.linear(flat_hidden[start:end], lm_head.weight)
        loss_chunk = F.cross_entropy(
            logits_chunk.float(),
            flat_labels[start:end],
            ignore_index=ignore_index,
            reduction="sum",
        )
        total_loss += loss_chunk
        total_count += (flat_labels[start:end] != ignore_index).sum()

    if total_count == 0:
        return total_loss.item()
    return (total_loss / total_count.float()).item()


def compute_loss(model, batch, chunk_size=2048, do_backward=False, loss_scale=1.0):
    input_ids = batch["input_ids"]
    labels = batch["labels"]
    hidden_states = model(input_ids, return_hidden=True)
    if do_backward:
        return chunked_cross_entropy_with_backward(
            hidden_states,
            labels,
            model.out_head,
            chunk_size=chunk_size,
            loss_scale=loss_scale,
        )
    return chunked_cross_entropy_eval(
        hidden_states,
        labels,
        model.out_head,
        chunk_size=chunk_size,
    )


def evaluate(model, dataloader, max_batches=10, chunk_size=2048):
    model.eval()
    total = 0
    count = 0
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if i >= max_batches:
                break
            batch = {k: v.to(next(model.parameters()).device) for k, v in batch.items()}
            loss = compute_loss(model, batch, chunk_size=chunk_size, do_backward=False)
            total += loss
            count += 1
    model.train()
    return total / max(count, 1)


def save_checkpoint(model, optimizer, step, output_dir):
    ckpt_dir = Path(output_dir) / f"checkpoint-{step}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state_dict = model.state_dict()
    # torch.save handles tied weights; safetensors does not allow shared tensors.
    torch.save(state_dict, ckpt_dir / "model.pt")
    torch.save({
        "step": step,
        "optimizer": optimizer.state_dict(),
    }, ckpt_dir / "optimizer.pt")
    with open(ckpt_dir / "config.json", "w") as f:
        json.dump({
            "vocab_size": model.cfg["vocab_size"],
            "context_length": model.cfg["context_length"],
            "emb_dim": model.cfg["emb_dim"],
            "n_heads": model.cfg["n_heads"],
            "n_layers": model.cfg["n_layers"],
            "hidden_dim": model.cfg["hidden_dim"],
            "head_dim": model.cfg["head_dim"],
            "qk_norm": model.cfg["qk_norm"],
            "n_kv_groups": model.cfg["n_kv_groups"],
            "rope_base": model.cfg["rope_base"],
            "partial_rotary_factor": model.cfg["partial_rotary_factor"],
            "rms_norm_eps": model.cfg["rms_norm_eps"],
            "linear_conv_kernel_dim": model.cfg["linear_conv_kernel_dim"],
            "linear_key_head_dim": model.cfg["linear_key_head_dim"],
            "linear_value_head_dim": model.cfg["linear_value_head_dim"],
            "linear_num_key_heads": model.cfg["linear_num_key_heads"],
            "linear_num_value_heads": model.cfg["linear_num_value_heads"],
            "dtype": str(model.cfg["dtype"]),
            "layer_types": model.cfg["layer_types"],
        }, f)


def find_latest_checkpoint(output_dir):
    ckpts = list(Path(output_dir).glob("checkpoint-*"))
    if not ckpts:
        return None
    latest = max(ckpts, key=lambda p: int(p.name.split("-")[1]))
    return latest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--mode", choices=["gate_only", "full"], default="gate_only")
    parser.add_argument("--gate_lr", type=float, default=2e-4)
    parser.add_argument("--backbone_lr", type=float, default=2e-5)
    parser.add_argument("--full_lr", type=float, default=1e-5)
    parser.add_argument("--num_steps", type=int, default=500)
    parser.add_argument("--grad_accum_steps", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--eval_every", type=int, default=250)
    parser.add_argument("--save_every", type=int, default=250)
    parser.add_argument("--warmup_gate_steps", type=int, default=0)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ce_chunk_size", type=int, default=2048)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "args.json", "w") as f:
        json.dump(vars(args), f)

    print("Building model...")
    model = build_model(device)
    model.train()
    model.gradient_checkpointing = True

    if args.mode == "gate_only":
        freeze_backbone(model)
        print("Gate-only mode: backbone frozen.")
        param_groups = get_gate_param_groups(model, args.gate_lr, args.backbone_lr)
    else:
        param_groups = [
            {"params": [p for p in model.parameters() if p.requires_grad], "lr": args.full_lr, "weight_decay": 0.01}
        ]

    optimizer = AdamW(param_groups)

    # Resume from latest checkpoint if one exists.
    latest_ckpt = find_latest_checkpoint(out_dir)
    start_global_step = 0
    if latest_ckpt is not None:
        print(f"Resuming from checkpoint {latest_ckpt.name}...")
        state_dict = torch.load(latest_ckpt / "model.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
        opt_state = torch.load(latest_ckpt / "optimizer.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(opt_state["optimizer"])
        start_global_step = opt_state.get("step", 0)
        print(f"Resumed at global step {start_global_step}.")

    print("Loading datasets...")
    train_ds = load_from_disk(Path(args.data_dir) / "train")
    val_ds = load_from_disk(Path(args.data_dir) / "validation")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    total_micro_steps = args.num_steps * args.grad_accum_steps
    train_iter = iter(train_loader)
    step = start_global_step * args.grad_accum_steps
    accum_loss = 0.0
    start = time.time()
    while step < total_micro_steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        batch = {k: v.to(device) for k, v in batch.items()}

        # Optional gate-only warmup at the start of full fine-tuning.
        if args.mode == "full" and args.warmup_gate_steps > 0 and step < args.warmup_gate_steps:
            for g in optimizer.param_groups:
                if g.get("is_gate", False):
                    g["lr"] = args.gate_lr
                else:
                    g["lr"] = 0.0
        elif args.mode == "full" and args.warmup_gate_steps > 0 and step == args.warmup_gate_steps:
            for g in optimizer.param_groups:
                g["lr"] = args.full_lr if not g.get("is_gate", False) else args.full_lr

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = compute_loss(
                model,
                batch,
                chunk_size=args.ce_chunk_size,
                do_backward=True,
                loss_scale=1.0 / args.grad_accum_steps,
            )
        accum_loss += loss

        if (step + 1) % args.grad_accum_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad()
            torch.cuda.empty_cache()

            global_step = (step + 1) // args.grad_accum_steps
            if global_step % 10 == 0:
                print(f"Step {global_step}: loss={accum_loss / args.grad_accum_steps:.4f}, time={time.time()-start:.1f}s")
            accum_loss = 0.0

            if global_step % args.eval_every == 0:
                val_loss = evaluate(model, val_loader, chunk_size=args.ce_chunk_size)
                print(f"Step {global_step}: val_loss={val_loss:.4f}")
                torch.cuda.empty_cache()

            if global_step % args.save_every == 0:
                save_checkpoint(model, optimizer, global_step, out_dir)
                print(f"Saved checkpoint at step {global_step}")
                torch.cuda.empty_cache()
        else:
            # Clear per-micro-step graph memory even when not stepping.
            torch.cuda.empty_cache()

        step += 1

    # Final checkpoint.
    final_step = (step + 1) // args.grad_accum_steps
    save_checkpoint(model, optimizer, final_step, out_dir)
    print(f"Training complete. Final checkpoint at step {final_step}.")


if __name__ == "__main__":
    main()
