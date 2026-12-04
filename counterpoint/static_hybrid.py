"""Static GDN + MQA + SwiGLU Hybrid control (Qwen3-Next / Nemotron-H / Falcon-H1 style).

Purpose: Isolate the value of Counterpoint's learned causal scheduler, weight reuse,
and elastic COMMIT halting from the value of Gated DeltaNet + 2-bank MQA alone.

Architecture:
- `n_layers` distinct pre-norm residual blocks (default 6, matching ControlTransformerLM).
- Layers in `attn_layers` (default `(1, 4)`) run MQA Attention (RoPE + QK-Norm + Output Gate) + SwiGLU.
- All other layers run Gated DeltaNet (Triton WY / C++20 AVX-512) + SwiGLU.
- Exact same KV cache footprint as Counterpoint v3 2-bank MQA (`512 B/tok` = 9.0x smaller than 6L Transformer)
  and exact same parameter count (~29.05M), with ZERO scheduler and fixed 12 ops/token.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from counterpoint.config import OperatorConfig
from counterpoint.nn import RMSNorm, TokenEmbeddingHead
from counterpoint.operators.global_attn import GlobalAttentionOp, GlobalTickCache
from counterpoint.operators.local import GatedDeltaNetOp, LocalTickCache
from counterpoint.operators.refine import RefineOp


@dataclass(frozen=True)
class StaticHybridConfig:
    vocab_size: int = 50304
    d_model: int = 384
    n_layers: int = 6
    attn_layers: tuple[int, ...] = (1, 4)
    max_seq_len: int = 512
    tie_embeddings: bool = True
    embed_rank: int = 0
    init_std: float = 0.02
    # Operator dimensions (matched to Counterpoint v3's exact hardware primitives)
    local_heads: int = 6
    local_key_head_dim: int = 64
    local_value_head_dim: int = 64
    local_conv_kernel: int = 4
    local_alpha_bias: float = 3.0
    local_beta_bias: float = -1.5
    local_chunk_size: int = 64
    use_triton_wy: bool = True
    num_heads: int = 12
    num_kv_heads: int = 1
    head_dim: int = 64
    rope_theta: float = 10000.0
    global_output_gate: bool = True
    ffn_hidden_dim: int = 1024
    rms_eps: float = 1e-6
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if isinstance(self.attn_layers, list):
            object.__setattr__(self, "attn_layers", tuple(int(i) for i in self.attn_layers))
        if self.n_layers < 1 or self.d_model < 2:
            raise ValueError("n_layers and d_model must be positive")
        if any(not (0 <= i < self.n_layers) for i in self.attn_layers):
            raise ValueError("attn_layers indices must be in [0, n_layers)")


@dataclass
class StaticHybridCache:
    local_caches: list[LocalTickCache | None] = field(default_factory=list)
    global_caches: list[GlobalTickCache | None] = field(default_factory=list)

    @classmethod
    def empty(cls, n_layers: int) -> "StaticHybridCache":
        return cls(local_caches=[None] * n_layers, global_caches=[None] * n_layers)

    def kv_bytes(self) -> int:
        return sum(gc.active_bytes() for gc in self.global_caches if gc is not None)

    def local_state_bytes(self) -> int:
        total = 0
        for lc in self.local_caches:
            if lc is not None:
                total += (
                    lc.state.numel() * lc.state.element_size()
                    + lc.conv_buf.numel() * lc.conv_buf.element_size()
                )
        return total


class _StaticHybridBlock(nn.Module):
    def __init__(self, cfg: StaticHybridConfig, *, is_attn: bool):
        super().__init__()
        self.is_attn = is_attn
        op_cfg = OperatorConfig(
            local_heads=cfg.local_heads,
            local_key_head_dim=cfg.local_key_head_dim,
            local_value_head_dim=cfg.local_value_head_dim,
            local_conv_kernel=cfg.local_conv_kernel,
            local_alpha_bias=cfg.local_alpha_bias,
            local_beta_bias=cfg.local_beta_bias,
            local_chunk_size=cfg.local_chunk_size,
            use_triton_wy=cfg.use_triton_wy,
            num_heads=cfg.num_heads,
            num_kv_heads=cfg.num_kv_heads,
            head_dim=cfg.head_dim,
            rope_theta=cfg.rope_theta,
            global_output_gate=cfg.global_output_gate,
            refine_hidden_dim=cfg.ffn_hidden_dim,
            rms_eps=cfg.rms_eps,
            dropout=cfg.dropout,
        )
        self.mix_norm = RMSNorm(cfg.d_model, cfg.rms_eps)
        if is_attn:
            self.mixer: nn.Module = GlobalAttentionOp(cfg.d_model, op_cfg, cfg.max_seq_len, max_ticks=1)
        else:
            self.mixer = GatedDeltaNetOp(cfg.d_model, op_cfg, max_ticks=1)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.ffn = RefineOp(cfg.d_model, op_cfg)

    def forward(
        self,
        h: torch.Tensor,
        *,
        local_cache: LocalTickCache | None = None,
        global_cache: GlobalTickCache | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, LocalTickCache | None, GlobalTickCache | None]:
        u = self.mix_norm(h)
        if self.is_attn:
            delta, g_out = self.mixer(u, tick=0, cache=global_cache, use_cache=use_cache)
            l_out = None
        else:
            delta, l_out = self.mixer(u, tick=0, cache=local_cache, use_cache=use_cache)
            g_out = None
        h = h + delta
        h = h + self.ffn(self.ffn_norm(h))
        return h, l_out, g_out


class StaticHybridLM(nn.Module):
    """Distinct-layer Static GDN + 2-MQA + SwiGLU hybrid baseline (no learned scheduler)."""

    def __init__(self, cfg: StaticHybridConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = TokenEmbeddingHead(
            cfg.vocab_size,
            cfg.d_model,
            tie_embeddings=cfg.tie_embeddings,
            embed_rank=cfg.embed_rank,
            init_std=cfg.init_std,
        )
        attn_set = set(cfg.attn_layers)
        self.layers = nn.ModuleList(
            [_StaticHybridBlock(cfg, is_attn=(i in attn_set)) for i in range(cfg.n_layers)]
        )
        self.final_norm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self._init_weights()

    def _init_weights(self) -> None:
        std = self.cfg.init_std
        res_std = std / ((2.0 * self.cfg.n_layers) ** 0.5)
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                s = res_std if name.endswith(("out_proj", "down_proj")) else std
                nn.init.normal_(module.weight, mean=0.0, std=s)
                if module.bias is not None and not name.endswith("qkvab_proj"):
                    nn.init.zeros_(module.bias)
        for layer in self.layers:
            if not layer.is_attn:
                layer.mixer.reset_gate_biases()

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        targets: torch.Tensor | None = None,
        cache: StaticHybridCache | None = None,
        use_cache: bool = False,
    ) -> dict[str, Any]:
        h = self.embed.embed_tokens(input_ids)
        next_cache = (
            cache
            if (use_cache and cache is not None)
            else StaticHybridCache.empty(self.cfg.n_layers)
            if use_cache
            else None
        )
        for i, layer in enumerate(self.layers):
            lc = next_cache.local_caches[i] if next_cache is not None else None
            gc = next_cache.global_caches[i] if next_cache is not None else None
            h, lo, go = layer(h, local_cache=lc, global_cache=gc, use_cache=use_cache)
            if use_cache and next_cache is not None:
                next_cache.local_caches[i] = lo
                next_cache.global_caches[i] = go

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
