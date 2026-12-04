"""Drop-in Hugging Face PreTrainedModel wrapper for pure CounterpointLM (v14).

Enables `AutoModelForCausalLM.from_pretrained("...", trust_remote_code=True)`
with standard HF `save_pretrained`, incremental `use_cache=True`, runtime elastic
`compute_price`, test-time depth scaling `active_max_ticks`, `repetition_penalty`,
and zero-extra-param `self_speculative` coarse->fine decoding.
"""
from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import GenerationMixin, PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

from counterpoint.config import CounterpointConfig
from counterpoint.model import CounterpointCache, CounterpointLM


class CounterpointHFConfig(PretrainedConfig):
    model_type = "counterpoint_vm"

    def __init__(
        self,
        counterpoint: dict[str, Any] | None = None,
        vocab_size: int = 49152,
        hidden_size: int = 768,
        max_position_embeddings: int = 2048,
        tie_word_embeddings: bool = True,
        h0_spring_k: float | None = None,
        implicit_adjoint_tail_ticks: int | None = None,
        implicit_adjoint_neumann: bool | None = None,
        **kwargs: Any,
    ) -> None:
        if counterpoint is not None:
            cp_dict = dict(counterpoint)
            if h0_spring_k is not None:
                cp_dict["h0_spring_k"] = float(h0_spring_k)
            else:
                cp_dict.setdefault("h0_spring_k", 0.0)
            if implicit_adjoint_tail_ticks is not None:
                cp_dict["implicit_adjoint_tail_ticks"] = int(implicit_adjoint_tail_ticks)
            else:
                cp_dict.setdefault("implicit_adjoint_tail_ticks", 0)
            if implicit_adjoint_neumann is not None:
                cp_dict["implicit_adjoint_neumann"] = bool(implicit_adjoint_neumann)
            else:
                cp_dict.setdefault("implicit_adjoint_neumann", True)
        else:
            cp_dict = CounterpointConfig(
                vocab_size=vocab_size,
                d_model=hidden_size,
                max_seq_len=max_position_embeddings,
                tie_embeddings=tie_word_embeddings,
                h0_spring_k=0.0 if h0_spring_k is None else float(h0_spring_k),
                implicit_adjoint_tail_ticks=(
                    0 if implicit_adjoint_tail_ticks is None else int(implicit_adjoint_tail_ticks)
                ),
                implicit_adjoint_neumann=(
                    True if implicit_adjoint_neumann is None else bool(implicit_adjoint_neumann)
                ),
            ).to_dict()
        self.counterpoint = cp_dict
        super().__init__(
            vocab_size=int(cp_dict.get("vocab_size", vocab_size)),
            hidden_size=int(cp_dict.get("d_model", hidden_size)),
            max_position_embeddings=int(cp_dict.get("max_seq_len", max_position_embeddings)),
            tie_word_embeddings=bool(cp_dict.get("tie_embeddings", tie_word_embeddings)),
            h0_spring_k=float(cp_dict.get("h0_spring_k", 0.0)),
            implicit_adjoint_tail_ticks=int(cp_dict.get("implicit_adjoint_tail_ticks", 0)),
            implicit_adjoint_neumann=bool(cp_dict.get("implicit_adjoint_neumann", True)),
            **kwargs,
        )

    def to_counterpoint_config(self) -> CounterpointConfig:
        return CounterpointConfig.from_dict(self.counterpoint)


@dataclass
class CounterpointHFCausalLMOutput(CausalLMOutputWithPast):
    compute_loss: torch.FloatTensor | None = None
    entropy_loss: torch.FloatTensor | None = None
    trace: dict[str, Any] | None = None


class CounterpointHFForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = CounterpointHFConfig
    base_model_prefix = "vm"
    _tied_weights_keys: dict[str, str] = {}

    def __init__(self, config: CounterpointHFConfig) -> None:
        super().__init__(config)
        self.cp_config = config.to_counterpoint_config()
        self.vm = CounterpointLM(self.cp_config)
        self.post_init()

    def _init_weights(self, module: Any) -> None:
        # CounterpointLM initializes all weights and buffers deterministically in __init__.
        return

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: Any, *model_args: Any, **kwargs: Any):
        # Preserve non-persistent RoPE / Fourier / scheduler buffers across all transformers versions
        # (transformers >= 5.20 may instantiate via meta device even when low_cpu_mem_usage=False).
        kwargs.setdefault("low_cpu_mem_usage", False)
        model = super().from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)
        fresh = CounterpointLM(model.cp_config)
        fresh_bufs = dict(fresh.named_buffers())
        with torch.no_grad():
            for name, buf in model.vm.named_buffers():
                if name in fresh_bufs and buf.shape == fresh_bufs[name].shape:
                    buf.copy_(fresh_bufs[name].to(device=buf.device, dtype=buf.dtype))
        return model

    def get_input_embeddings(self):
        return self.vm.embed.embed if hasattr(self.vm.embed, "embed") else self.vm.embed

    def set_input_embeddings(self, value) -> None:
        if hasattr(self.vm.embed, "embed"):
            self.vm.embed.embed = value
        else:
            self.vm.embed = value

    def get_output_embeddings(self):
        if hasattr(self.vm.embed, "lm_head"):
            return self.vm.embed.lm_head
        return self.vm.embed.embed if hasattr(self.vm.embed, "embed") else self.vm.embed

    def tie_weights(self, *args: Any, **kwargs: Any) -> None:
        # Weight tying is handled natively inside TokenEmbeddingHead.
        return

    def forward(
        self,
        input_ids: torch.LongTensor,
        *,
        labels: torch.LongTensor | None = None,
        past_key_values: CounterpointCache | None = None,
        use_cache: bool = False,
        compute_price: float | torch.Tensor | None = None,
        active_max_ticks: int | None = None,
        fp_cos_halt_thresh: float | None = None,
        loopcd_omega: float = 0.0,
        loopcd_early_tick: int | None = None,
        loopcd_mode: str = "hidden_postnorm",
        h0_spring_k: float | None = None,
        implicit_adjoint_tail_ticks: int | None = None,
        return_trace: bool = False,
        **kwargs: Any,
    ) -> CounterpointHFCausalLMOutput:
        targets = None
        if labels is not None:
            # HF CausalLM convention: labels align with input_ids; shift by 1 internally.
            targets = torch.full_like(labels, -100)
            targets[:, :-1] = labels[:, 1:]

        out = self.vm(
            input_ids,
            targets=targets,
            cache=past_key_values,
            use_cache=use_cache,
            noise_scale=1.0 if self.training else 0.0,
            use_balance_bias=self.training,
            compute_price=compute_price,
            active_max_ticks=active_max_ticks,
            fp_cos_halt_thresh=fp_cos_halt_thresh,
            loopcd_omega=loopcd_omega,
            loopcd_early_tick=loopcd_early_tick,
            loopcd_mode=loopcd_mode,
            h0_spring_k=h0_spring_k,
            implicit_adjoint_tail_ticks=implicit_adjoint_tail_ticks,
            return_trace=return_trace,
        )
        return CounterpointHFCausalLMOutput(
            loss=out.get("loss"),
            logits=out["logits"],
            past_key_values=out["cache"],
            compute_loss=out["compute_loss"],
            entropy_loss=out["entropy_loss"],
            trace=out.get("trace"),
        )

    @torch.no_grad()
    def generate(  # type: ignore[override]
        self,
        input_ids: torch.LongTensor,
        max_new_tokens: int = 64,
        *,
        compute_price: float = 0.0,
        active_max_ticks: int | None = None,
        fp_cos_halt_thresh: float | None = None,
        loopcd_omega: float = 0.0,
        loopcd_early_tick: int | None = None,
        loopcd_mode: str = "hidden_postnorm",
        temperature: float = 0.0,
        top_k: int | None = None,
        top_p: float | None = None,
        repetition_penalty: float = 1.0,
        eos_token_id: int | None = None,
        return_routing_stats: bool = False,
    ) -> torch.LongTensor | tuple[torch.LongTensor, dict[str, Any]]:
        """Autoregressive generation with persistent-bank KV cache and runtime depth/price control."""
        self.eval()
        out = self.forward(
            input_ids,
            use_cache=True,
            compute_price=compute_price,
            active_max_ticks=active_max_ticks,
            fp_cos_halt_thresh=fp_cos_halt_thresh,
            loopcd_omega=loopcd_omega,
            loopcd_early_tick=loopcd_early_tick,
            loopcd_mode=loopcd_mode,
            return_trace=return_routing_stats,
        )
        cache = out.past_key_values
        logits = out.logits[:, -1, :]
        generated = [input_ids]
        op_counts = torch.zeros(4, device=input_ids.device, dtype=torch.long)
        tok_ops: list[float] = []

        for _ in range(max_new_tokens):
            step_logits = logits.float()
            if repetition_penalty != 1.0:
                seen = torch.cat(generated, dim=1)
                for b_i in range(step_logits.shape[0]):
                    uniq = torch.unique(seen[b_i])
                    vals = step_logits[b_i, uniq]
                    step_logits[b_i, uniq] = torch.where(
                        vals > 0.0, vals / float(repetition_penalty), vals * float(repetition_penalty)
                    )
            if temperature <= 0.0:
                next_tok = step_logits.argmax(dim=-1, keepdim=True)
            else:
                scaled = step_logits / float(temperature)
                if top_k is not None and top_k > 0:
                    k_val = min(top_k, scaled.shape[-1])
                    thresh = torch.topk(scaled, k_val, dim=-1).values[..., -1, None]
                    scaled = scaled.masked_fill(scaled < thresh, float("-inf"))
                if top_p is not None and 0.0 < top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
                    probs_s = F.softmax(sorted_logits, dim=-1)
                    remove = torch.cumsum(probs_s, dim=-1) - probs_s > top_p
                    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                    scaled = torch.empty_like(scaled).scatter_(-1, sorted_idx, sorted_logits)
                next_tok = torch.multinomial(F.softmax(scaled, dim=-1), num_samples=1)

            generated.append(next_tok)
            if eos_token_id is not None and bool((next_tok == eos_token_id).all()):
                break

            step = self.forward(
                next_tok,
                past_key_values=cache,
                use_cache=True,
                compute_price=compute_price,
                active_max_ticks=active_max_ticks,
                fp_cos_halt_thresh=fp_cos_halt_thresh,
                loopcd_omega=loopcd_omega,
                loopcd_early_tick=loopcd_early_tick,
                loopcd_mode=loopcd_mode,
                return_trace=return_routing_stats,
            )
            cache = step.past_key_values
            logits = step.logits[:, -1, :]
            if return_routing_stats and step.trace is not None:
                progs = torch.stack(step.trace["programs"], dim=0)
                alives = torch.stack(step.trace["alive_masks"], dim=0)
                op_counts += torch.bincount(progs[alives], minlength=4)
                tok_ops.append(float(alives.float().sum(dim=0).mean().item()))

        seqs = torch.cat(generated, dim=1)
        if not return_routing_stats:
            return seqs  # type: ignore[return-value]
        tot = op_counts.float().sum().clamp_min(1.0)
        stats = {
            "mean_ops_per_tok": round(sum(tok_ops) / max(len(tok_ops), 1), 3),
            "op_shares": {k: round((op_counts[i] / tot).item(), 4) for i, k in enumerate("LGRC")},
            "kv_bytes_per_tok": round(cache.kv_bytes() / max(seqs.shape[1], 1), 1) if cache is not None else 0.0,
        }
        return seqs, stats  # type: ignore[return-value]


def export_counterpoint_hf(
    model: CounterpointLM,
    out_dir: str | Path,
    *,
    tokenizer_name: str | None = None,
    save_dtype: torch.dtype = torch.bfloat16,
) -> Path:
    """Export a trained CounterpointLM into a standalone Hugging Face directory."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    hf_cfg = CounterpointHFConfig(counterpoint=model.cfg.to_dict())
    hf_model = CounterpointHFForCausalLM(hf_cfg)
    hf_model.vm.load_state_dict(model.state_dict(), strict=True)
    hf_model.to(dtype=save_dtype)
    hf_model.save_pretrained(str(out_path), safe_serialization=True)

    if tokenizer_name:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
        tok.save_pretrained(str(out_path))
    return out_path
