"""Stage 1 & Stage 2 Counterpoint-Qwen3.8-VM Upcycle Trainer and Evaluator.

Stage 1 (Control Calibration):
  Freezes folded core operator weights (`local_ops`, `global_ops`, `refine_ops`,
  `embed_tokens`, `lm_head`, `final_norm`), and trains the VM control plane:
  `scheduler`, `tick_modulator`, per-tick norms, `tick_scale`, `h0_recall`,
  `beta_ext`, and Hymba `sinks`, with CE + gentle `[L, G, R, ...]` schedule prior
  and `compute_price=0.0`.

Stage 2 (Co-Adaptation + Elastic Pricing):
  Unfreezes LoRA adapters on core linear projections (or full core weights with
  `--full-unfreeze`), removes the schedule prior, and trains end-to-end with
  ST counterfactual credit + sampled `compute_price ~ Uniform(0, 0.05)`.

Evaluates before Stage 1, after Stage 1, and after Stage 2 on disjoint holdout data:
NLL/PPL, shuffled-program ablation, elastic compute dial sweep (0.0, 0.015, 0.05),
exact KV bytes/token, and live sample generations with per-token VM traces (`L/G/R/C`).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any

import numpy as np
from safetensors.torch import save_file
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hf_upcycle.modeling_counterpoint_qwen3_8 import default_rhythm_schedule  # noqa: E402


DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}

OP_CHARS = ("L", "G", "R", "C")
LOCAL = 0
GLOBAL = 1
REFINE = 2
COMMIT = 3
ELASTIC_PRICES = (0.0, 0.004, 0.008, 0.015, 0.05)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class LoRALinear(nn.Module):
    """Lightweight LoRA adapter wrapping a frozen nn.Linear (zero-init B = exact identity)."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float | None = None):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.scaling = (float(alpha) if alpha is not None else float(rank)) / float(rank)
        dev = base.weight.device
        # Keep LoRA weights in fp32 so small AdamW steps never underflow bf16 mantissa ULPs.
        dt = torch.float32
        self.lora_a = nn.Parameter(torch.empty((rank, base.in_features), device=dev, dtype=dt))
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, rank), device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x.to(self.lora_a.dtype), self.lora_a), self.lora_b)
        return out + (delta * self.scaling).to(out.dtype)

    def merge_to_linear(self) -> nn.Linear:
        with torch.no_grad():
            delta_w = (self.lora_b.float() @ self.lora_a.float()) * self.scaling
            self.base.weight.data.add_(delta_w.to(self.base.weight.dtype))
        return self.base


def apply_core_lora(model: nn.Module, rank: int) -> int:
    """Attach LoRALinear adapters to all nn.Linear layers inside local_ops, global_ops, refine_ops."""
    if rank <= 0:
        return 0
    replaced = 0
    root_obj = model.model if hasattr(model, "model") else model
    for root_name in ("local_ops", "global_ops", "refine_ops"):
        root = getattr(root_obj, root_name, None)
        if root is None:
            continue
        for _, parent in list(root.named_modules()):
            for child_name, child in list(parent.named_children()):
                if isinstance(child, nn.Linear) and not isinstance(child, LoRALinear):
                    setattr(parent, child_name, LoRALinear(child, rank=rank))
                    replaced += 1
    return replaced


def merge_core_lora(model: nn.Module) -> int:
    """Merge all LoRALinear adapters back into base nn.Linear modules."""
    merged = 0
    for _, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                setattr(parent, child_name, child.merge_to_linear())
                merged += 1
    return merged


class _Uint16DataSource:
    """Deterministic disjoint train/val loader over a uint16 .bin token memmap."""

    def __init__(self, bin_path: Path, *, batch_size: int, seq_len: int, eval_batches: int, seed: int):
        raw = np.memmap(bin_path, dtype="<u2", mode="r")
        self._mmap: np.memmap | None = raw
        total = int(raw.shape[0])
        self.batch_size = batch_size
        self.seq_len = seq_len
        window = seq_len + 1
        min_val = batch_size * window
        val_len = max(int(total * 0.15), min_val)
        if val_len >= total:
            raise ValueError(f"Token shard {bin_path} too small ({total} tokens) for seq_len={seq_len}")
        self.train_tokens = raw[: total - val_len]
        self.val_tokens = raw[total - val_len :]
        self.rng = np.random.default_rng(seed)

        self.val_batches: list[torch.Tensor] = []
        stride = max(1, (len(self.val_tokens) - window) // max(eval_batches * batch_size, 1))
        cursor = 0
        for _ in range(eval_batches):
            seqs = []
            for _b in range(batch_size):
                if cursor + window > len(self.val_tokens):
                    cursor = 0
                chunk = np.asarray(self.val_tokens[cursor : cursor + window], dtype=np.int64)
                seqs.append(chunk)
                cursor += max(stride, 1)
                if cursor + window > len(self.val_tokens):
                    cursor = 0
            self.val_batches.append(torch.from_numpy(np.stack(seqs)))

    def next_train_batch(self, device: torch.device) -> torch.Tensor:
        window = self.seq_len + 1
        max_start = len(self.train_tokens) - window
        starts = self.rng.integers(0, max(max_start, 1), size=self.batch_size)
        seqs = [np.asarray(self.train_tokens[s : s + window], dtype=np.int64) for s in starts]
        return torch.from_numpy(np.stack(seqs)).to(device, non_blocking=True)

    def get_val_batch(self, idx: int, device: torch.device) -> torch.Tensor:
        return self.val_batches[idx % len(self.val_batches)].to(device, non_blocking=True)

    def close(self) -> None:
        self.train_tokens = None
        self.val_tokens = None
        self.val_batches = []
        if self._mmap is not None:
            mmap_obj = getattr(self._mmap, "_mmap", None)
            if mmap_obj is not None and hasattr(mmap_obj, "close"):
                try:
                    mmap_obj.close()
                except Exception:
                    pass
            self._mmap = None
        gc.collect()


class _StreamingHFDataSource:
    """Streaming HF dataset loader tokenized on-the-fly with disjoint held-out val buffer."""

    def __init__(
        self,
        dataset_name: str,
        dataset_config: str | None,
        tokenizer: Any,
        *,
        batch_size: int,
        seq_len: int,
        eval_batches: int,
    ):
        from datasets import load_dataset

        if ":" in dataset_name and dataset_config is None:
            dataset_name, dataset_config = dataset_name.split(":", 1)

        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.ds = load_dataset(dataset_name, dataset_config, split="train", streaming=True)
        self._iter = iter(self.ds)
        self._buf: list[int] = []
        self._eos_id = int(getattr(tokenizer, "eos_token_id", None) or 0)

        self.val_batches: list[torch.Tensor] = [self._pull_batch() for _ in range(eval_batches)]

    def _refill(self, min_tokens: int) -> None:
        while len(self._buf) < min_tokens:
            try:
                row = next(self._iter)
            except StopIteration:
                self._iter = iter(self.ds)
                row = next(self._iter)
            text = row.get("text") or row.get("content") or ""
            if not text:
                continue
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            self._buf.extend(ids)
            self._buf.append(self._eos_id)

    def _pull_batch(self) -> torch.Tensor:
        window = self.seq_len + 1
        need = self.batch_size * window
        self._refill(need)
        seqs = []
        for _ in range(self.batch_size):
            chunk = self._buf[:window]
            del self._buf[:window]
            seqs.append(chunk)
        return torch.tensor(seqs, dtype=torch.long)

    def next_train_batch(self, device: torch.device) -> torch.Tensor:
        return self._pull_batch().to(device, non_blocking=True)

    def get_val_batch(self, idx: int, device: torch.device) -> torch.Tensor:
        return self.val_batches[idx % len(self.val_batches)].to(device, non_blocking=True)

    def close(self) -> None:
        if getattr(self, "_iter", None) is not None:
            if hasattr(self._iter, "close"):
                try:
                    self._iter.close()
                except Exception:
                    pass
            self._iter = None
        if getattr(self, "ds", None) is not None:
            if hasattr(self.ds, "close"):
                try:
                    self.ds.close()
                except Exception:
                    pass
            self.ds = None
        self._buf = []
        self.val_batches = []
        gc.collect()


def _load_model_and_tokenizer(model_dir: Path, dtype: torch.dtype, device: torch.device) -> tuple[Any, Any]:
    from hf_upcycle.configuration_counterpoint_qwen3_8 import CounterpointQwen3_8Config
    from hf_upcycle.modeling_counterpoint_qwen3_8 import CounterpointQwen3_8ForCausalLM

    cfg = CounterpointQwen3_8Config.from_pretrained(str(model_dir))
    model = CounterpointQwen3_8ForCausalLM.from_pretrained(
        str(model_dir),
        config=cfg,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.to(device)

    tokenizer = None
    if (model_dir / "tokenizer.json").is_file() or (model_dir / "tokenizer_config.json").is_file():
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    return model, tokenizer


def _is_stage1_control_param(name: str) -> bool:
    control_markers = (
        "scheduler.",
        "tick_modulator.",
        "local_norms.",
        "global_norms.",
        "refine_norms.",
        "local_norm.",
        "global_norm.",
        "refine_norm.",
        "tick_scale",
        "h0_recall",
        "h0_norm.",
        "beta_ext",
        "sink_k",
        "sink_v",
    )
    return any(m in name for m in control_markers)


def configure_stage1_trainable(model: nn.Module) -> int:
    count = 0
    for name, p in model.named_parameters():
        train_it = _is_stage1_control_param(name)
        if train_it and p.dtype != torch.float32:
            # Promote control plane (scheduler, norms, tick_scale, modulators) to fp32 master
            # weights so AdamW updates never underflow bf16 ULPs (e.g., bias=-2.0 ULP=0.0156).
            p.data = p.data.float()
        p.requires_grad_(train_it)
        if train_it:
            count += p.numel()
    return count


def configure_stage2_trainable(model: nn.Module, *, lora_rank: int, full_unfreeze: bool) -> int:
    if full_unfreeze:
        count = 0
        for name, p in model.named_parameters():
            freeze_embed = any(k in name for k in ("embed_tokens", "lm_head"))
            if _is_stage1_control_param(name) and p.dtype != torch.float32:
                p.data = p.data.float()
            p.requires_grad_(not freeze_embed)
            if p.requires_grad:
                count += p.numel()
        return count

    if lora_rank > 0:
        apply_core_lora(model, rank=lora_rank)

    count = 0
    for name, p in model.named_parameters():
        train_it = _is_stage1_control_param(name) or ("lora_a" in name) or ("lora_b" in name)
        if train_it and p.dtype != torch.float32:
            p.data = p.data.float()
        p.requires_grad_(train_it)
        if train_it:
            count += p.numel()
    return count


def _shifted_ce(logits: torch.Tensor, seq: torch.Tensor) -> float:
    shift_logits = logits[:, :-1, :].float().reshape(-1, logits.shape[-1])
    shift_labels = seq[:, 1:].reshape(-1)
    return float(F.cross_entropy(shift_logits, shift_labels).item())


def _load_teacher_model(
    teacher_source: str,
    device: torch.device,
    dtype: torch.dtype,
    load_in_4bit: bool = False,
) -> nn.Module:
    """Load either a local Counterpoint-Qwen3.8-VM dir or any HF AutoModelForCausalLM as frozen teacher."""
    src_path = Path(teacher_source)
    is_counterpoint = False
    if src_path.is_dir() and (src_path / "config.json").is_file():
        cfg_obj = json.loads((src_path / "config.json").read_text(encoding="utf-8"))
        is_counterpoint = (
            cfg_obj.get("model_type") == "counterpoint_qwen3_8"
            or "CounterpointQwen3_8ForCausalLM" in (cfg_obj.get("architectures") or [])
        )

    quant_cfg = None
    if load_in_4bit and device.type == "cuda":
        from transformers import BitsAndBytesConfig

        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )

    if is_counterpoint:
        from hf_upcycle.configuration_counterpoint_qwen3_8 import CounterpointQwen3_8Config
        from hf_upcycle.modeling_counterpoint_qwen3_8 import CounterpointQwen3_8ForCausalLM

        cfg = CounterpointQwen3_8Config.from_pretrained(str(src_path))
        kwargs: dict[str, Any] = {"config": cfg, "low_cpu_mem_usage": True}
        if quant_cfg is not None:
            kwargs["quantization_config"] = quant_cfg
            kwargs["device_map"] = "auto"
        else:
            kwargs["torch_dtype"] = dtype
        teacher = CounterpointQwen3_8ForCausalLM.from_pretrained(str(src_path), **kwargs)
        if quant_cfg is None:
            teacher.to(device)
    else:
        from transformers import AutoModelForCausalLM

        kwargs = {"trust_remote_code": True, "low_cpu_mem_usage": True}
        if quant_cfg is not None:
            kwargs["quantization_config"] = quant_cfg
            kwargs["device_map"] = "auto"
        else:
            kwargs["torch_dtype"] = dtype
        teacher = AutoModelForCausalLM.from_pretrained(teacher_source, **kwargs)
        if quant_cfg is None:
            teacher.to(device)

    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


def _chunked_kl_div(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temp: float = 1.5,
    chunk_tokens: int = 128,
) -> torch.Tensor:
    """Memory-safe forward KL `T^2 * KL(softmax(t/T) || softmax(s/T))` chunked over tokens."""
    vocab_size = student_logits.shape[-1]
    s_flat = student_logits.reshape(-1, vocab_size)
    t_flat = teacher_logits.detach().reshape(-1, vocab_size)
    n_tokens = int(s_flat.shape[0])
    if n_tokens == 0:
        return student_logits.new_zeros((), dtype=torch.float32)

    inv_t = 1.0 / float(temp)
    step = max(int(chunk_tokens), 1)
    use_ckpt = s_flat.requires_grad and n_tokens > step

    def _kl_chunk(s_c: torch.Tensor, t_c: torch.Tensor) -> torch.Tensor:
        log_p_s = F.log_softmax(s_c.float() * inv_t, dim=-1)
        log_p_t = F.log_softmax(t_c.float() * inv_t, dim=-1)
        return F.kl_div(log_p_s, log_p_t, reduction="sum", log_target=True)

    kl_sum = student_logits.new_zeros((), dtype=torch.float32)
    for start in range(0, n_tokens, step):
        end = min(start + step, n_tokens)
        s_c = s_flat[start:end]
        t_c = t_flat[start:end]
        if use_ckpt:
            chunk_kl = torch_checkpoint(_kl_chunk, s_c, t_c, use_reentrant=False)
        else:
            chunk_kl = _kl_chunk(s_c, t_c)
        kl_sum = kl_sum + chunk_kl

    return kl_sum * ((float(temp) ** 2) / float(n_tokens))


@torch.no_grad()
def calibrate_operator_rms(
    model: nn.Module,
    data: _Uint16DataSource | _StreamingHFDataSource,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    n_batches: int = 2,
) -> dict[str, float]:
    """Calibrate per-tick `tick_scale` so L/G/R operators share equal output RMS at Step 0."""
    was_training = model.training
    model.eval()
    max_ticks = int(getattr(model, "max_ticks", getattr(model.config, "max_ticks", 32)))
    batches = max(int(n_batches), 1)
    sq_sums = torch.zeros((max_ticks, 3), dtype=torch.float64)

    use_kv_banks = len(getattr(model, "kv_write_ticks", ())) > 0
    for _ in range(batches):
        seq = data.next_train_batch(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            h0 = model.embed_tokens(seq)
            h0_anchor = (
                model.h0_norm(h0)
                if (getattr(model, "use_h0_recall", False) and getattr(model, "h0_norm", None) is not None)
                else None
            )
            h = h0
            B, T, _ = h.shape
            alive = torch.ones((B, T), dtype=torch.bool, device=device)
            exec_counts = torch.zeros((B, T, 3), dtype=torch.float32, device=device)
            prev_op = torch.zeros((B, T, 4), dtype=torch.float32, device=device)
            residual_ratio = (
                torch.zeros((B, T, 1), dtype=torch.float32, device=device)
                if getattr(model.config, "use_residual_norm", True)
                else None
            )
            bank_kv: list[tuple[torch.Tensor, torch.Tensor] | None] = (
                [None] * len(model.kv_write_ticks) if use_kv_banks else []
            )

            for tick in range(max_ticks):
                tick_idx = min(tick, max_ticks - 1)
                core = model.core_of_tick(tick)
                local_op = model.local_ops[core]
                global_op = model.global_ops[core]
                refine_op = model.refine_ops[core]

                decision = model.scheduler(
                    h,
                    h0,
                    exec_counts,
                    prev_op,
                    alive,
                    tick,
                    noise_scale=0.0,
                    use_balance_bias=False,
                    compute_entropy=False,
                    compute_price=0.0,
                    residual_ratio=residual_ratio,
                )
                op = decision.op

                h_in = (
                    model.tick_modulator.apply_in(h, prev_op, tick)
                    if getattr(model, "tick_modulator", None) is not None
                    else h
                )
                if h0_anchor is not None and tick > 0 and getattr(model, "h0_recall", None) is not None:
                    h_in = h_in + model.h0_recall[tick_idx].to(h_in.dtype) * h0_anchor

                u_local = model.local_norms[tick_idx](h_in)
                u_global = model.global_norms[tick_idx](h_in)
                u_refine = model.refine_norms[tick_idx](h_in)

                s_local = model.tick_scale[tick_idx, LOCAL].to(h.dtype)
                s_global = model.tick_scale[tick_idx, GLOBAL].to(h.dtype)
                s_refine = model.tick_scale[tick_idx, REFINE].to(h.dtype)

                d_local, _ = local_op(u_local, use_cache=False)
                d_local = d_local * s_local

                if use_kv_banks:
                    write_bank = model._kv_write_map.get(tick)
                    if write_bank is not None:
                        k_b, v_b, _ = global_op.write_kv(u_global, use_cache=False)
                        bank_kv[write_bank] = (k_b, v_b)
                    read_bank = model.kv_bank_for_tick(tick)
                    if read_bank is None or bank_kv[read_bank] is None:
                        d_global = torch.zeros_like(h)
                    else:
                        k_full, v_full = bank_kv[read_bank]  # type: ignore[misc]
                        d_global = global_op.attend_with_kv(u_global, k_full, v_full, past_len=0) * s_global
                else:
                    d_global, _ = global_op(u_global, use_cache=False)
                    d_global = d_global * s_global

                d_refine = refine_op(u_refine) * s_refine

                sq_sums[tick_idx, LOCAL] += float(d_local.detach().float().square().mean().item())
                sq_sums[tick_idx, GLOBAL] += float(d_global.detach().float().square().mean().item())
                sq_sums[tick_idx, REFINE] += float(d_refine.detach().float().square().mean().item())

                stacked = torch.stack((d_local, d_global, d_refine), dim=-2)
                alive_f = alive.to(stacked.dtype).unsqueeze(-1)
                y_hard = F.one_hot(op, num_classes=4)[..., :3].to(stacked.dtype) * alive_f
                delta = (y_hard.unsqueeze(-1) * stacked).sum(dim=-2)
                commit_now = alive & (op == COMMIT)
                if getattr(model, "tick_modulator", None) is not None:
                    delta = model.tick_modulator.apply_out(delta, prev_op, tick)
                    delta = delta * (alive & ~commit_now).to(delta.dtype).unsqueeze(-1)

                h = h + delta
                if residual_ratio is not None:
                    d_rms = delta.detach().float().square().mean(dim=-1, keepdim=True).sqrt()
                    h_rms = h.detach().float().square().mean(dim=-1, keepdim=True).sqrt()
                    residual_ratio = torch.log((d_rms + 1e-4) / (h_rms + 1e-4))
                op_onehot = F.one_hot(op, num_classes=4).float()
                exec_counts = exec_counts + op_onehot[..., :3] * alive.float().unsqueeze(-1)
                prev_op = torch.where(alive.unsqueeze(-1), op_onehot, prev_op)
                alive = alive & ~commit_now

    rms_before = (sq_sums / float(batches)).sqrt()
    scales = torch.ones((max_ticks, 3), dtype=torch.float32)
    for t in range(max_ticks):
        r_l = float(rms_before[t, LOCAL].item())
        r_g = float(rms_before[t, GLOBAL].item())
        r_r = float(rms_before[t, REFINE].item())
        active = [r for r in (r_l, r_g, r_r) if r > 1e-6]
        if not active:
            continue
        target_rms = math.prod(active) ** (1.0 / float(len(active)))
        for op_idx, r_op in ((LOCAL, r_l), (GLOBAL, r_g), (REFINE, r_r)):
            if r_op <= 1e-6 and len(active) < 3:
                continue
            factor = max(0.25, min(4.0, target_rms / max(r_op, 1e-4)))
            model.tick_scale.data[t, op_idx] *= factor
            scales[t, op_idx] = factor

    rms_after = rms_before * scales.double()
    if was_training:
        model.train()

    return {
        "n_batches": float(batches),
        "mean_rms_local_before": float(rms_before[:, LOCAL].mean().item()),
        "mean_rms_global_before": float(rms_before[:, GLOBAL].mean().item()),
        "mean_rms_refine_before": float(rms_before[:, REFINE].mean().item()),
        "mean_rms_local_after": float(rms_after[:, LOCAL].mean().item()),
        "mean_rms_global_after": float(rms_after[:, GLOBAL].mean().item()),
        "mean_rms_refine_after": float(rms_after[:, REFINE].mean().item()),
        "mean_scale_local": float(scales[:, LOCAL].mean().item()),
        "mean_scale_global": float(scales[:, GLOBAL].mean().item()),
        "mean_scale_refine": float(scales[:, REFINE].mean().item()),
    }


def _run_stage(
    model: nn.Module,
    data: _Uint16DataSource | _StreamingHFDataSource,
    *,
    steps: int,
    grad_accum: int,
    lr: float,
    stage_name: str,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    use_schedule_prior: bool,
    prior_coef: float,
    price_max: float,
    price_delay_frac: float = 0.0,
    prior_decay_frac: float = 0.0,
    min_global_share: float = 0.0,
    global_floor_coef: float = 0.0,
    scheduler_lr_mult: float = 1.0,
    teacher_model: nn.Module | None = None,
    kl_coef: float = 0.5,
    kl_temp: float = 1.5,
    kl_chunk_tokens: int = 128,
    log_every: int = 25,
) -> list[dict[str, Any]]:
    if steps <= 0:
        return []
    model.train()
    sched_params = [p for n, p in model.named_parameters() if p.requires_grad and "scheduler." in n]
    other_params = [p for n, p in model.named_parameters() if p.requires_grad and "scheduler." not in n]
    param_groups: list[dict[str, Any]] = []
    if other_params:
        param_groups.append({"params": other_params, "lr": lr, "lr_mult": 1.0, "weight_decay": 0.01})
    if sched_params:
        param_groups.append({"params": sched_params, "lr": lr * scheduler_lr_mult, "lr_mult": float(scheduler_lr_mult), "weight_decay": 0.0})
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(param_groups, lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    max_ticks = int(getattr(model, "max_ticks", getattr(model.config, "max_ticks", 32)))
    num_cores = int(getattr(model, "num_cores", getattr(model.config, "num_cores", 8)))
    kv_write_ticks = getattr(model, "kv_write_ticks", getattr(model.config, "kv_write_ticks", ()))
    prior_ops = default_rhythm_schedule(max_ticks, num_cores, kv_write_ticks)
    schedule_prior = (
        torch.tensor(prior_ops, dtype=torch.long, device=device)
        if (use_schedule_prior or prior_coef > 0.0)
        else None
    )
    logs: list[dict[str, Any]] = []
    warmup_steps = min(20, max(steps // 10, 1))

    for step in range(steps):
        t0 = time.perf_counter()
        if step < warmup_steps:
            cur_lr = lr * float(step + 1) / float(warmup_steps)
        else:
            progress = (step - warmup_steps) / max(steps - warmup_steps - 1, 1)
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
            cur_lr = lr * lr_mult
        progress = step / max(steps - 1, 1)
        for g in optimizer.param_groups:
            g["lr"] = cur_lr * float(g.get("lr_mult", 1.0))

        # Optional linear prior decay in early Stage 2 (keeps GLOBAL alive while weights adapt)
        if prior_coef <= 0.0:
            cur_prior_coef = 0.0
        elif prior_decay_frac > 0.0:
            cur_prior_coef = prior_coef * max(0.0, 1.0 - progress / prior_decay_frac)
        else:
            cur_prior_coef = prior_coef
        step_prior = schedule_prior if cur_prior_coef > 0.0 else None

        # Delay elastic compute price until core weights stabilize across all ticks
        if price_max <= 0.0 or progress < price_delay_frac:
            cur_price_max = 0.0
        else:
            ramp = (progress - price_delay_frac) / max(1.0 - price_delay_frac, 1e-6)
            cur_price_max = price_max * min(1.0, max(0.0, ramp))

        optimizer.zero_grad(set_to_none=True)
        task_nll_acc = 0.0
        kl_loss_acc = 0.0
        total_loss_acc = 0.0

        for _ in range(grad_accum):
            seq = data.next_train_batch(device)
            if cur_price_max <= 0.0 or random.random() < 0.35:
                price = 0.0
            else:
                lo_p = min(0.004, cur_price_max * 0.25)
                if cur_price_max > lo_p * 1.05:
                    price = float(math.exp(random.uniform(math.log(lo_p), math.log(cur_price_max))))
                else:
                    price = float(random.uniform(0.0, cur_price_max))
            noise = 1.0 if use_schedule_prior else max(0.25, 1.0 - 0.75 * progress)

            teacher_logits: torch.Tensor | None = None
            if teacher_model is not None:
                with torch.no_grad():
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                        if hasattr(teacher_model, "scheduler"):
                            t_out = teacher_model(
                                input_ids=seq,
                                use_cache=False,
                                compute_price=0.0,
                                noise_scale=0.0,
                            )
                        else:
                            t_out = teacher_model(input_ids=seq, use_cache=False)
                        teacher_logits = t_out.logits

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                out = model(
                    input_ids=seq,
                    labels=seq,
                    use_cache=False,
                    compute_price=price,
                    noise_scale=noise,
                    schedule_prior=step_prior,
                    min_global_share=min_global_share,
                    global_floor_coef=global_floor_coef,
                )
                ce_loss = out.task_loss if out.task_loss is not None else out.loss
                g_floor_loss = (
                    out.global_floor_loss if getattr(out, "global_floor_loss", None) is not None else ce_loss.new_zeros(())
                )
                if teacher_logits is not None:
                    if seq.shape[1] > 1:
                        kl_loss = _chunked_kl_div(
                            out.logits[:, :-1, :],
                            teacher_logits[:, :-1, :],
                            temp=kl_temp,
                            chunk_tokens=kl_chunk_tokens,
                        )
                    else:
                        kl_loss = out.logits.new_zeros((), dtype=torch.float32)
                    compute_loss = (
                        out.compute_loss if out.compute_loss is not None else ce_loss.new_zeros(())
                    )
                    entropy_loss = (
                        out.entropy_loss if out.entropy_loss is not None else ce_loss.new_zeros(())
                    )
                    loss = (1.0 - kl_coef) * ce_loss + kl_coef * kl_loss + compute_loss + entropy_loss + g_floor_loss
                    kl_loss_acc += float(kl_loss.detach().item()) / float(grad_accum)
                else:
                    loss = out.loss
                if cur_prior_coef > 0.0 and out.prior_loss is not None:
                    loss = loss + cur_prior_coef * out.prior_loss
                scaled_loss = loss / float(grad_accum)

            scaled_loss.backward()
            task_nll_acc += float(ce_loss.detach().item()) / float(grad_accum)
            total_loss_acc += float(loss.detach().item()) / float(grad_accum)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0).item())
        optimizer.step()
        dt_ms = (time.perf_counter() - t0) * 1000.0

        if step == 0 or (step + 1) % log_every == 0 or step == steps - 1:
            row: dict[str, Any] = {
                "stage": stage_name,
                "step": step + 1,
                "lr": cur_lr,
                "task_nll": task_nll_acc,
                "total_loss": total_loss_acc,
                "grad_norm": grad_norm,
                "step_ms": dt_ms,
            }
            if teacher_model is not None:
                row["kl_loss"] = kl_loss_acc
            logs.append(row)
            kl_str = f" | kl={kl_loss_acc:.4f}" if teacher_model is not None else ""
            print(
                f"[{stage_name}] step {step+1:4d}/{steps} | nll={task_nll_acc:.4f}{kl_str} | "
                f"loss={total_loss_acc:.4f} | gnorm={grad_norm:.2f} | {dt_ms:.1f} ms",
                flush=True,
            )
    return logs


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    data: _Uint16DataSource | _StreamingHFDataSource,
    *,
    eval_batches: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    run_ablation_and_sweep: bool = True,
    tokenizer: Any = None,
) -> dict[str, Any]:
    was_training = model.training
    model.eval()
    max_ticks = int(getattr(model, "max_ticks", getattr(model.config, "max_ticks", 32)))

    nlls: list[float] = []
    tick_op_counts = np.zeros((max_ticks, 4), dtype=np.int64)
    halt_steps: list[np.ndarray] = []

    for i in range(eval_batches):
        seq = data.get_val_batch(i, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(input_ids=seq, use_cache=False, compute_price=0.0, noise_scale=0.0, return_trace=True)
        nlls.append(_shifted_ce(out.logits, seq))

        tr = out.trace or {}
        if "halt_step" in tr:
            halt_steps.append(tr["halt_step"].detach().cpu().numpy().reshape(-1))
        if "programs" in tr and "alive_masks" in tr:
            progs = torch.stack(tr["programs"], dim=0).cpu().numpy()
            alives = torch.stack(tr["alive_masks"], dim=0).cpu().numpy()
            for tk in range(min(progs.shape[0], max_ticks)):
                active = progs[tk][alives[tk]]
                if active.size > 0:
                    tick_op_counts[tk] += np.bincount(active, minlength=4)

    mean_nll = float(np.mean(nlls))
    res: dict[str, Any] = {
        "nll": mean_nll,
        "ppl": float(math.exp(min(mean_nll, 20.0))),
    }

    if halt_steps:
        halts = np.concatenate(halt_steps)
        exec_ops = int(tick_op_counts[:, :3].sum())
        total_dec = max(int(tick_op_counts.sum()), 1)
        res["routing"] = {
            "mean_halt_step": float(halts.mean()),
            "mean_ops_per_tok": float(exec_ops / max(halts.size, 1)),
            "op_shares": {
                OP_CHARS[k]: float(tick_op_counts[:, k].sum() / total_dec) for k in range(4)
            },
        }

    if run_ablation_and_sweep:
        ablate_n = min(8, eval_batches)
        learned_nlls: list[float] = []
        shuffled_nlls: list[float] = []
        rng = torch.Generator(device=device).manual_seed(12345)
        for i in range(ablate_n):
            seq = data.get_val_batch(i, device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                out_l = model(input_ids=seq, use_cache=False, compute_price=0.0, noise_scale=0.0, return_trace=True)
                learned_nlls.append(_shifted_ce(out_l.logits, seq))
                tr = out_l.trace or {}
                if "programs" in tr:
                    full_prog = torch.full((max_ticks, seq.shape[0], seq.shape[1]), COMMIT, dtype=torch.long, device=device)
                    for tk, p_tk in enumerate(tr["programs"]):
                        if tk < max_ticks:
                            full_prog[tk] = p_tk
                    perm = torch.randperm(seq.shape[1], generator=rng, device=device)
                    out_s = model(
                        input_ids=seq,
                        use_cache=False,
                        compute_price=0.0,
                        noise_scale=0.0,
                        force_program=full_prog[:, :, perm],
                    )
                    shuffled_nlls.append(_shifted_ce(out_s.logits, seq))
        if shuffled_nlls:
            res["routing_ablation"] = {
                "learned_nll": float(np.mean(learned_nlls)),
                "shuffled_nll": float(np.mean(shuffled_nlls)),
                "shuffled_penalty": float(np.mean(shuffled_nlls) - np.mean(learned_nlls)),
            }

        sweep: list[dict[str, Any]] = []
        for price in ELASTIC_PRICES:
            p_nlls, p_ops, p_halts = [], [], []
            for i in range(ablate_n):
                seq = data.get_val_batch(i, device)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    o = model(input_ids=seq, use_cache=False, compute_price=price, noise_scale=0.0, return_trace=True)
                p_nlls.append(_shifted_ce(o.logits, seq))
                tr = o.trace or {}
                if "exec_counts" in tr:
                    p_ops.append(float(tr["exec_counts"].sum(dim=-1).mean().item()))
                if "halt_step" in tr:
                    p_halts.append(float(tr["halt_step"].float().mean().item()))
            sweep.append({
                "compute_price": price,
                "nll": float(np.mean(p_nlls)),
                "mean_ops_per_tok": float(np.mean(p_ops)) if p_ops else 0.0,
                "mean_halt_step": float(np.mean(p_halts)) if p_halts else 0.0,
            })
        res["elastic_dial"] = sweep

        # Exact KV bytes/token + sample trace generation
        vocab_size = int(getattr(model.config, "vocab_size", 256))
        prompt_ids = torch.randint(0, vocab_size, (1, min(32, data.seq_len)), device=device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out_p = model(input_ids=prompt_ids, use_cache=True, compute_price=0.0, noise_scale=0.0, return_trace=True)
            cache = out_p.past_key_values
            next_tok = out_p.logits[:, -1:].argmax(dim=-1)
            gen_ids: list[int] = []
            gen_traces: list[str] = []
            decode_steps = 12
            for _ in range(decode_steps):
                gen_ids.append(int(next_tok.item()))
                step_o = model(
                    input_ids=next_tok,
                    past_key_values=cache,
                    use_cache=True,
                    compute_price=0.0,
                    noise_scale=0.0,
                    return_trace=True,
                )
                cache = step_o.past_key_values
                tr = step_o.trace or {}
                if "programs" in tr and "alive_masks" in tr:
                    prog = "".join(
                        OP_CHARS[int(pt[0, 0].item())]
                        for pt, al in zip(tr["programs"], tr["alive_masks"])
                        if bool(al[0, 0].item())
                    )
                    gen_traces.append(prog)
                next_tok = step_o.logits[:, -1:].argmax(dim=-1)

        total_seq = prompt_ids.shape[1] + decode_steps
        kv_bytes = int(cache.kv_bytes()) if (cache is not None and hasattr(cache, "kv_bytes")) else 0
        res["kv_bytes_per_tok"] = float(kv_bytes / max(total_seq, 1))
        res["sample_generation"] = {
            "prompt_len": int(prompt_ids.shape[1]),
            "generated_ids": gen_ids,
            "decoded_text": tokenizer.decode(gen_ids) if tokenizer is not None else "",
            "token_vm_traces": gen_traces,
        }

    if was_training:
        model.train()
    return res


def extract_delta_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Extract only trained VM control, norm, sink, beta_ext, modulator, and LoRA delta tensors."""
    delta: dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        if _is_stage1_control_param(name) or "lora_a" in name or "lora_b" in name:
            delta[name] = p.detach().cpu().contiguous()
    return delta


def run_upcycle_training(args: argparse.Namespace) -> dict[str, Any]:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = DTYPE_MAP[args.dtype] if device.type == "cuda" else None
    model_dtype = DTYPE_MAP[args.dtype] if device.type == "cuda" else torch.float32

    model_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = _load_model_and_tokenizer(model_dir, dtype=model_dtype, device=device)
    if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    ds_path = Path(args.dataset)
    if ds_path.is_file():
        data: _Uint16DataSource | _StreamingHFDataSource = _Uint16DataSource(
            ds_path,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            eval_batches=args.eval_batches,
            seed=args.seed,
        )
    else:
        if tokenizer is None:
            raise ValueError("Tokenizer is required in --model-dir when streaming a HuggingFace dataset")
        data = _StreamingHFDataSource(
            args.dataset,
            args.dataset_config,
            tokenizer,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            eval_batches=args.eval_batches,
        )

    teacher_source = getattr(args, "teacher_model", None)
    teacher_model: nn.Module | None = None
    if teacher_source:
        teacher_model = _load_teacher_model(
            teacher_source,
            device=device,
            dtype=model_dtype,
            load_in_4bit=bool(getattr(args, "teacher_4bit", False)),
        )

    try:
        # 0. Step-0 Operator-RMS Auto-Calibration
        rms_calibration: dict[str, float] | None = None
        if getattr(args, "rms_calibrate", True):
            rms_calibration = calibrate_operator_rms(model, data, device, amp_dtype, n_batches=2)
            print(
                f"[rms_cal] before L/G/R=({rms_calibration['mean_rms_local_before']:.4f}, "
                f"{rms_calibration['mean_rms_global_before']:.4f}, {rms_calibration['mean_rms_refine_before']:.4f}) | "
                f"scales=({rms_calibration['mean_scale_local']:.2f}, {rms_calibration['mean_scale_global']:.2f}, "
                f"{rms_calibration['mean_scale_refine']:.2f})",
                flush=True,
            )

        # 1. Step-0 Folded Evaluation
        eval_step0 = evaluate_model(
            model,
            data,
            eval_batches=args.eval_batches,
            device=device,
            amp_dtype=amp_dtype,
            run_ablation_and_sweep=False,
        )
        print(
            f"[eval_step0] nll={eval_step0['nll']:.4f} | ppl={eval_step0['ppl']:.2f} | "
            f"ops={eval_step0.get('routing', {}).get('mean_ops_per_tok', 0.0):.2f}",
            flush=True,
        )

        # 2. Stage 1: Freeze core ops, calibrate scheduler + modulators + norms + sinks + beta_ext
        kl_coef = float(getattr(args, "kl_coef", 0.5))
        kl_temp = float(getattr(args, "kl_temp", 1.5))
        kl_chunk_tokens = int(getattr(args, "kl_chunk_tokens", 128))
        stage1_prior_coef = float(getattr(args, "stage1_prior_coef", 1.50))
        stage2_prior_coef = float(getattr(args, "stage2_prior_coef", 0.25))
        stage2_price_delay = float(getattr(args, "stage2_price_delay", 0.35))
        price_sample_max = float(getattr(args, "price_sample_max", 0.035))
        min_global_share = float(getattr(args, "min_global_share", 0.12))
        global_floor_coef = float(getattr(args, "global_floor_coef", 2.0))
        scheduler_lr_mult = float(getattr(args, "scheduler_lr_mult", 3.0))
        min_ticks_override = getattr(args, "min_ticks", None)
        if min_ticks_override is not None and hasattr(model, "scheduler"):
            mt = int(min_ticks_override)
            model.scheduler.min_ticks = mt
            model.config.min_ticks = mt

        s1_params = configure_stage1_trainable(model)
        s1_logs = _run_stage(
            model,
            data,
            steps=args.stage1_steps,
            grad_accum=args.grad_accum,
            lr=args.lr,
            stage_name="stage1",
            device=device,
            amp_dtype=amp_dtype,
            use_schedule_prior=True,
            prior_coef=stage1_prior_coef,
            price_max=0.0,
            min_global_share=min_global_share,
            global_floor_coef=global_floor_coef,
            teacher_model=teacher_model,
            kl_coef=kl_coef,
            kl_temp=kl_temp,
            kl_chunk_tokens=kl_chunk_tokens,
        )
        eval_stage1 = evaluate_model(
            model,
            data,
            eval_batches=args.eval_batches,
            device=device,
            amp_dtype=amp_dtype,
            run_ablation_and_sweep=False,
        )
        print(
            f"[eval_stage1] nll={eval_stage1['nll']:.4f} | ppl={eval_stage1['ppl']:.2f} | "
            f"ops={eval_stage1.get('routing', {}).get('mean_ops_per_tok', 0.0):.2f}",
            flush=True,
        )

        # 3. Stage 2: Unfreeze LoRA (or full core), decay prior, preserve GLOBAL floor, ramp elastic price
        s2_params = configure_stage2_trainable(
            model, lora_rank=args.lora_rank, full_unfreeze=args.full_unfreeze
        )
        s2_logs = _run_stage(
            model,
            data,
            steps=args.stage2_steps,
            grad_accum=args.grad_accum,
            lr=args.lr * 0.5,
            stage_name="stage2",
            device=device,
            amp_dtype=amp_dtype,
            use_schedule_prior=False,
            prior_coef=stage2_prior_coef,
            price_max=price_sample_max,
            price_delay_frac=stage2_price_delay,
            prior_decay_frac=stage2_price_delay,
            min_global_share=min_global_share,
            global_floor_coef=global_floor_coef,
            scheduler_lr_mult=scheduler_lr_mult,
            teacher_model=teacher_model,
            kl_coef=kl_coef,
            kl_temp=kl_temp,
            kl_chunk_tokens=kl_chunk_tokens,
        )
        eval_stage2 = evaluate_model(
            model,
            data,
            eval_batches=args.eval_batches,
            device=device,
            amp_dtype=amp_dtype,
            run_ablation_and_sweep=True,
            tokenizer=tokenizer,
        )
        print(
            f"[eval_stage2] nll={eval_stage2['nll']:.4f} | ppl={eval_stage2['ppl']:.2f} | "
            f"ops={eval_stage2.get('routing', {}).get('mean_ops_per_tok', 0.0):.2f} | "
            f"kv={eval_stage2.get('kv_bytes_per_tok', 0.0):.0f} B/tok",
            flush=True,
        )

        # 4. Save compact delta checkpoint
        delta_sd = extract_delta_state_dict(model)
        delta_path = out_dir / "counterpoint_vm_delta.safetensors"
        save_file(delta_sd, str(delta_path), metadata={"format": "pt"})

        # 5. Optionally merge LoRA and save full HF checkpoint
        if args.save_merged:
            merge_core_lora(model)
            model.to(dtype=model_dtype)
            merged_dir = out_dir / "merged_hf"
            merged_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(merged_dir), safe_serialization=True)
            for py_name in ("__init__.py", "configuration_counterpoint_qwen3_8.py", "modeling_counterpoint_qwen3_8.py"):
                src_py = model_dir / py_name
                if src_py.is_file():
                    shutil.copy2(src_py, merged_dir / py_name)
            if tokenizer is not None:
                tokenizer.save_pretrained(str(merged_dir))

        results = {
            "model_dir": str(model_dir),
            "dataset": str(args.dataset),
            "teacher_model": teacher_source,
            "rms_calibration": rms_calibration,
            "stage1_trainable_params": s1_params,
            "stage2_trainable_params": s2_params,
            "delta_checkpoint": str(delta_path),
            "delta_bytes": int(delta_path.stat().st_size),
            "step0_eval": eval_step0,
            "stage1_eval": eval_stage1,
            "stage2_eval": eval_stage2,
            "stage1_logs": s1_logs,
            "stage2_logs": s2_logs,
        }
        (out_dir / "upcycle_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        return results
    finally:
        if teacher_model is not None:
            del teacher_model
        data.close()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 1-2 Upcycle Trainer for Counterpoint-Qwen3.8-VM")
    parser.add_argument("--model-dir", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True, help="Local uint16 .bin path or HF dataset ID")
    parser.add_argument("--dataset-config", type=str, default=None, help="Optional HF dataset config (e.g. sample-10BT)")
    parser.add_argument("--stage1-steps", type=int, default=300)
    parser.add_argument("--stage2-steps", type=int, default=500)
    parser.add_argument("--stage1-prior-coef", type=float, default=1.50)
    parser.add_argument("--stage2-prior-coef", type=float, default=0.25)
    parser.add_argument("--stage2-price-delay", type=float, default=0.35)
    parser.add_argument("--price-sample-max", type=float, default=0.035)
    parser.add_argument("--min-global-share", type=float, default=0.12)
    parser.add_argument("--global-floor-coef", type=float, default=2.0)
    parser.add_argument("--scheduler-lr-mult", type=float, default=3.0)
    parser.add_argument("--min-ticks", type=int, default=None)
    parser.add_argument("--rms-calibrate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--teacher-model", type=str, default=None)
    parser.add_argument("--teacher-4bit", action="store_true")
    parser.add_argument("--kl-coef", type=float, default=0.5)
    parser.add_argument("--kl-temp", type=float, default=1.5)
    parser.add_argument("--kl-chunk-tokens", type=int, default=128)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--full-unfreeze", action="store_true")
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=sorted(DTYPE_MAP))
    parser.add_argument("--eval-batches", type=int, default=32)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--save-merged", action="store_true")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    results = run_upcycle_training(args)
    print(
        f"[upcycle_train] Done. step0 NLL={results['step0_eval']['nll']:.4f} -> "
        f"stage1 NLL={results['stage1_eval']['nll']:.4f} -> "
        f"stage2 NLL={results['stage2_eval']['nll']:.4f} | "
        f"KV={results['stage2_eval']['kv_bytes_per_tok']:.1f} B/tok",
        flush=True,
    )
    sys.stdout.flush()
    sys.stderr.flush()
    if not Path(args.dataset).is_file():
        os._exit(0)


if __name__ == "__main__":
    main()
