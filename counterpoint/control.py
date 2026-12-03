"""Strong modern Vanilla Transformer control (Llama/Qwen3-style: RMSNorm, QK-Norm, RoPE, GQA, SwiGLU)
with preallocated static KV cache for fair wall-clock decode comparisons."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from counterpoint.config import ControlTransformerConfig
from counterpoint.nn import RMSNorm, TokenEmbeddingHead, apply_rope, build_rope_cache


@dataclass
class TransformerKVCache:
    k_bufs: list[torch.Tensor | None] = field(default_factory=list)
    v_bufs: list[torch.Tensor | None] = field(default_factory=list)
    length: int = 0

    @classmethod
    def empty(cls, n_layers: int) -> "TransformerKVCache":
        return cls(k_bufs=[None] * n_layers, v_bufs=[None] * n_layers, length=0)

    def kv_bytes(self) -> int:
        total = 0
        for kb in self.k_bufs:
            if kb is not None:
                b, h, _, d = kb.shape
                total += 2 * b * h * self.length * d * kb.element_size()
        return total


class _TransformerBlock(nn.Module):
    def __init__(self, cfg: ControlTransformerConfig):
        super().__init__()
        d = cfg.d_model
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.max_seq_len = cfg.max_seq_len
        self.dropout_p = cfg.dropout

        self.attn_norm = RMSNorm(d, cfg.rms_eps)
        self.qkv_proj = nn.Linear(d, self.q_dim + 2 * self.kv_dim, bias=False)
        self.out_proj = nn.Linear(self.q_dim, d, bias=False)
        self.q_norm = RMSNorm(self.head_dim, cfg.rms_eps) if cfg.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim, cfg.rms_eps) if cfg.qk_norm else nn.Identity()

        self.ffn_norm = RMSNorm(d, cfg.rms_eps)
        self.gate_up_proj = nn.Linear(d, 2 * cfg.ffn_hidden_dim, bias=False)
        self.down_proj = nn.Linear(cfg.ffn_hidden_dim, d, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        layer_idx: int,
        cache: TransformerKVCache | None = None,
        use_cache: bool = False,
        past_len: int = 0,
    ) -> torch.Tensor:
        B, T, _ = h.shape
        x = self.attn_norm(h)
        q_raw, k_raw, v_raw = torch.split(self.qkv_proj(x), [self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
        q = apply_rope(self.q_norm(q_raw.view(B, T, self.num_heads, self.head_dim)), cos, sin).transpose(1, 2)
        k = apply_rope(self.k_norm(k_raw.view(B, T, self.num_kv_heads, self.head_dim)), cos, sin).transpose(1, 2)
        v = v_raw.view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if use_cache and cache is not None:
            if cache.k_bufs[layer_idx] is None:
                cache.k_bufs[layer_idx] = torch.empty(
                    (B, self.num_kv_heads, self.max_seq_len, self.head_dim),
                    device=h.device, dtype=k.dtype,
                )
                cache.v_bufs[layer_idx] = torch.empty_like(cache.k_bufs[layer_idx])
            end = past_len + T
            cache.k_bufs[layer_idx][:, :, past_len:end] = k
            cache.v_bufs[layer_idx][:, :, past_len:end] = v
            k = cache.k_bufs[layer_idx][:, :, :end]
            v = cache.v_bufs[layer_idx][:, :, :end]

        if self.num_kv_heads != self.num_heads:
            g = self.num_heads // self.num_kv_heads
            k_rep = k.repeat_interleave(g, dim=1)
            v_rep = v.repeat_interleave(g, dim=1)
        else:
            k_rep, v_rep = k, v

        if past_len == 0:
            attn = F.scaled_dot_product_attention(
                q, k_rep, v_rep,
                dropout_p=self.dropout_p if self.training else 0.0,
                is_causal=True,
            )
        elif T == 1:
            attn = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=False)
        else:
            total = past_len + T
            allowed = torch.arange(total, device=h.device).unsqueeze(0) <= torch.arange(
                past_len, total, device=h.device
            ).unsqueeze(1)
            attn = F.scaled_dot_product_attention(
                q, k_rep, v_rep,
                attn_mask=allowed.unsqueeze(0).unsqueeze(0),
                dropout_p=self.dropout_p if self.training else 0.0,
                is_causal=False,
            )

        h = h + self.dropout(self.out_proj(attn.transpose(1, 2).reshape(B, T, self.q_dim)))
        u = self.ffn_norm(h)
        gate, up = self.gate_up_proj(u).chunk(2, dim=-1)
        h = h + self.dropout(self.down_proj(F.silu(gate) * up))
        return h


class ControlTransformerLM(nn.Module):
    def __init__(self, cfg: ControlTransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = TokenEmbeddingHead(
            cfg.vocab_size,
            cfg.d_model,
            tie_embeddings=cfg.tie_embeddings,
            embed_rank=cfg.embed_rank,
            init_std=cfg.init_std,
        )
        self.layers = nn.ModuleList([_TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self._rope_cos: torch.Tensor | None = None
        self._rope_sin: torch.Tensor | None = None
        self._init_weights()

    def _init_weights(self) -> None:
        std = self.cfg.init_std
        res_std = std / ((2.0 * self.cfg.n_layers) ** 0.5)
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                s = res_std if name.endswith(("out_proj", "down_proj")) else std
                nn.init.normal_(module.weight, mean=0.0, std=s)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _get_rope(self, total_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self._rope_cos is None
            or self._rope_cos.shape[0] < total_len
            or self._rope_cos.device != device
        ):
            length = max(self.cfg.max_seq_len, total_len)
            self._rope_cos, self._rope_sin = build_rope_cache(
                length, self.cfg.head_dim, self.cfg.rope_theta, device
            )
        return self._rope_cos, self._rope_sin

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        targets: torch.Tensor | None = None,
        cache: TransformerKVCache | None = None,
        use_cache: bool = False,
    ) -> dict[str, Any]:
        B, T = input_ids.shape
        past_len = cache.length if cache is not None else 0
        total_len = past_len + T
        if total_len > self.cfg.max_seq_len:
            raise ValueError(f"total sequence length {total_len} exceeds max_seq_len={self.cfg.max_seq_len}")

        cos_all, sin_all = self._get_rope(total_len, input_ids.device)
        cos = cos_all[past_len:total_len]
        sin = sin_all[past_len:total_len]

        h = self.embed.embed_tokens(input_ids)
        next_cache = (
            cache if (use_cache and cache is not None) else TransformerKVCache.empty(self.cfg.n_layers)
            if use_cache
            else None
        )
        for i, layer in enumerate(self.layers):
            h = layer(
                h, cos, sin,
                layer_idx=i, cache=next_cache, use_cache=use_cache, past_len=past_len,
            )
        if use_cache and next_cache is not None:
            next_cache.length = total_len

        logits = self.embed.project_logits(self.final_norm(h))
        out: dict[str, Any] = {"logits": logits, "cache": next_cache}
        if targets is not None:
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1))
            out["task_loss"] = loss
            out["loss"] = loss
        return out

    @torch.no_grad()
    def generate(self, prompt_ids: torch.Tensor, max_new_tokens: int, *, temperature: float = 0.0) -> torch.Tensor:
        out = self.forward(prompt_ids, use_cache=True)
        cache = out["cache"]
        logits = out["logits"][:, -1, :]
        generated = [prompt_ids]
        for _ in range(max_new_tokens):
            if temperature <= 0.0:
                next_tok = logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits.float() / temperature, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
            generated.append(next_tok)
            step = self.forward(next_tok, cache=cache, use_cache=True)
            cache = step["cache"]
            logits = step["logits"][:, -1, :]
        return torch.cat(generated, dim=1)
