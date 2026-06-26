import math
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .gdn2_layer import GatedDeltaNet2, build_gdn2_layer
from .model_components import (
    FeedForward,
    GroupedQueryAttention,
    RMSNorm,
    apply_rope,
    compute_rope_params,
)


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
            self.token_mixer = build_gdn2_layer(cfg, layer_idx)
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


class Qwen3_5GDN2Model(nn.Module):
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
        # The attention implementation builds its own compact causal mask, so we
        # do not need to materialise a dense (end_pos, end_pos) boolean matrix
        # here.  Materialising it for long sequences (e.g. 131k) costs ~16 GiB
        # and triggers an OOM before attention even runs.
        return None

    def forward(self, in_idx, cache=None, use_cache=False, return_hidden=False, return_hidden_before_norm=False, last_logits_only=False):
        x = self.tok_emb(in_idx)
        batch_size, num_tokens, _ = x.shape

        if cache is not None or use_cache:
            start_pos = self.current_pos
            self.current_pos = start_pos + num_tokens
            mask = self._create_mask(num_tokens, x.device, start_pos=start_pos)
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

    def forward_hybrid(self, in_idx, hidden_states, cache, start_pos):
        """Process new tokens while recomputing GDN2 layers over the full prefix.

        Full-attention layers use the provided KV cache (only new positions are
        computed), so long-context generation stays memory-efficient.  GDN2
        layers are recomputed over the entire hidden-state sequence, which
        avoids the bfloat16 recurrent-state drift of cached incremental decode.
        """
        x_new = self.tok_emb(in_idx)
        x = torch.cat([hidden_states, x_new], dim=1)
        num_new = in_idx.size(1)

        # Mask is ignored by GroupedQueryAttention, but keep the interface happy.
        mask = self._create_mask(num_new, x.device, start_pos=start_pos)

        for i, block in enumerate(self.trf_blocks):
            kv_cache = cache.get(i)
            shortcut = x
            x_norm = block.norm1(x)

            if block.layer_type == "full_attention":
                # Only compute new-token queries/keys/values; attend to cached KV.
                h, new_kv_cache = block.token_mixer(
                    x_norm[:, start_pos:],
                    mask=mask,
                    cos=self.cos,
                    sin=self.sin,
                    start_pos=start_pos,
                    cache=kv_cache,
                    use_cache=True,
                )
                # Update only the new positions, leaving the prefix unchanged.
                x_new_block = h + shortcut[:, start_pos:]
                x = torch.cat([shortcut[:, :start_pos], x_new_block], dim=1)
                cache.update(i, new_kv_cache)
            else:
                # Recompute GDN2 over the whole sequence; no linear cache.
                h, _, _ = block.token_mixer(
                    x_norm,
                    past_key_values=None,
                    use_cache=False,
                )
                x = h + shortcut
                # KV cache not used by GDN2 layers.
                cache.update(i, None)

            shortcut = x
            if block.layer_type == "full_attention":
                x[:, start_pos:] = (
                    block.ff(block.norm2(x[:, start_pos:])) + x[:, start_pos:]
                )
            else:
                x = block.ff(block.norm2(x)) + shortcut

        logits = self.out_head(
            self.final_norm(x).to(self.cfg["dtype"])[:, -1:, :]
        )
        return logits.squeeze(1), x

    def generate(
        self,
        input_ids,
        max_new_tokens,
        eos_token_id=None,
        temperature=0.0,
        top_k=1,
        top_p=1.0,
        use_cache=True,
        periodic_reset_interval: int | None = None,
    ):
        """Greedy generation."""

        self.reset_cache_state()
        generated = []
        prefix = input_ids
        with torch.no_grad():
            if use_cache:
                cache = GDN2Cache(
                    len(self.trf_blocks), linear_cache_window_size=None
                )
                # One exact forward over the prefix fills the full-attention KV
                # cache and the linear-attention recurrent states, and gives us
                # the first next-token distribution.
                logits = self(
                    prefix,
                    cache=cache,
                    use_cache=True,
                    last_logits_only=True,
                )
                next_token = self._sample_next(logits, temperature, top_k, top_p)
                generated.append(next_token)
                prefix = torch.cat([prefix, next_token], dim=1)
                if eos_token_id is not None and next_token.item() == eos_token_id:
                    return prefix

                for _ in range(max_new_tokens - 1):
                    logits = self(
                        next_token,
                        cache=cache,
                        use_cache=True,
                        last_logits_only=True,
                    )
                    next_token = self._sample_next(
                        logits, temperature, top_k, top_p
                    )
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
        # Greedy sampling only; temperature/top_p/top_k ignored for deterministic output.
        return logits.argmax(dim=-1, keepdim=True)

    def reset_cache_state(self):
        self.current_pos = 0


class GDN2WindowCache:
    """FLA-compatible cache that stores rolling input windows for linear layers.

    The vanilla FLA cache keeps only the latest recurrent state, so incremental
    decode with bfloat16 kernels accumulates rounding drift.  This cache keeps a
    rolling buffer of the last ``window_size`` layer inputs plus the recurrent
    state at the start of the buffer.  During decode the layer runs chunk mode
    over the buffered window, which is numerically identical to a full chunk
    forward but only processes up to ``window_size`` tokens per generated token.
    """

    def __init__(self, n_layers: int, window_size: int = 64):
        self.n_layers = n_layers
        self.window_size = window_size
        self.layers = [None] * n_layers

    def _init_layer(self, layer_idx: int, example: torch.Tensor):
        B, T, D = example.shape
        device, dtype = example.device, example.dtype
        state = {
            "recurrent_state": None,
            "conv_state": None,
            "input_buffer": torch.zeros(
                B, self.window_size, D, device=device, dtype=dtype
            ),
            "buffer_len": 0,
        }
        self.layers[layer_idx] = state
        return state

    def __getitem__(self, layer_idx: int):
        return self.layers[layer_idx]

    def __len__(self):
        return len(self.layers)

    def update(
        self,
        recurrent_state: torch.Tensor | None = None,
        conv_state: tuple | None = None,
        input_buffer: torch.Tensor | None = None,
        buffer_len: int | None = None,
        layer_idx: int = 0,
        offset: int = 1,
        cache_kwargs: dict | None = None,
    ):
        if layer_idx >= len(self.layers):
            while len(self.layers) <= layer_idx:
                self.layers.append(None)
        state = self.layers[layer_idx]
        if state is None:
            if input_buffer is None:
                raise RuntimeError(
                    "GDN2WindowCache.update called before the layer state was initialized"
                )
            state = self._init_layer(layer_idx, input_buffer)
        if recurrent_state is not None:
            state["recurrent_state"] = recurrent_state
        if conv_state is not None:
            state["conv_state"] = conv_state
        if input_buffer is not None:
            state["input_buffer"] = input_buffer
        if buffer_len is not None:
            state["buffer_len"] = buffer_len
        return state

    def get_seq_length(self, layer_idx: int | None = 0) -> int:
        # Not used by our code path; satisfy interface.
        return 0

    def reset(self):
        self.layers = [None] * self.n_layers


class GDN2Cache:
    """Simple cache container for full-attention KV states and linear-attention states."""

    def __init__(self, n_layers, linear_cache_window_size: int | None = None):
        self._kv = [None] * n_layers
        from fla.models.utils import Cache as FLACache

        # Use a rolling-window cache for linear layers so incremental decoding
        # does not suffer from bfloat16 recurrent-state drift.
        if linear_cache_window_size is not None and linear_cache_window_size > 0:
            self.linear_cache = GDN2WindowCache(n_layers, linear_cache_window_size)
        else:
            self.linear_cache = FLACache()

    def get(self, layer_idx):
        return self._kv[layer_idx]

    def update(self, layer_idx, value):
        self._kv[layer_idx] = value

    def reset(self):
        self._kv = [None] * len(self._kv)
        self.linear_cache.reset()
