"""Production Muon + WSD pretraining, context-extension, and Instruct SFT trainer for Counterpoint-135M-Max.

Features:
- Newton-Schulz 5-step Muon optimizer (Moonlight RMS-matched scaling) for 2D operator matrices,
  paired with AdamW for embeddings, norms, scheduler, and continuous Fourier depth modules.
- Warmup-Stable-Decay (WSD) LR schedule with automatic `stable_end.pt` snapshot for context extension.
- Weighted multi-source Hugging Face streaming mixer (FineWeb-Edu + Cosmopedia-v2 + Python-Edu)
  plus fast offline `--local-bin` mode for local RTX 4000 smoke tests.
- Built-in `--sft-dataset` mode with assistant-only label masking (SmolTalk / chat format).
- Periodic evaluation of test-time depth scaling (`K=6, 12, 16, 20`), zero-extra-param
  self-speculative acceptance (`K_draft=5 -> K_target=16`), elastic `compute_price` dial,
  op shares (`L/G/R/C`), and automatic standalone HF export (`--export-hf`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import queue
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from counterpoint.config import CounterpointConfig
from counterpoint.hf_export import export_counterpoint_hf
from counterpoint.model import CounterpointLM


# ---------------------------------------------------------------------------
# Muon Optimizer (Newton-Schulz 5-step polar orthogonalization + Aux AdamW)
# ---------------------------------------------------------------------------
@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Compute approximate orthogonal polar factor U V^T of 2D matrix G via quintic Newton-Schulz."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16() if G.is_cuda else G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class MuonAdamW:
    """Hybrid optimizer: Muon for 2D operator matrices + AdamW for embeddings/control/norms."""

    def __init__(
        self,
        model: nn.Module,
        *,
        muon_lr: float = 0.02,
        muon_momentum: float = 0.95,
        adamw_lr: float = 1.5e-3,
        weight_decay: float = 0.05,
        betas: tuple[float, float] = (0.9, 0.95),
        ns_steps: int = 5,
    ) -> None:
        self.muon_base_lr = float(muon_lr)
        self.adamw_base_lr = float(adamw_lr)
        self.muon_momentum = float(muon_momentum)
        self.weight_decay = float(weight_decay)
        self.ns_steps = int(ns_steps)

        muon_params: list[torch.nn.Parameter] = []
        adam_decay: list[torch.nn.Parameter] = []
        adam_nodecay: list[torch.nn.Parameter] = []

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            is_op_matrix = (
                p.ndim == 2
                and any(k in name for k in ("local_ops.", "global_ops.", "refine_ops."))
                and "embed" not in name
                and "norm" not in name
                and min(p.shape) >= 32
            )
            if is_op_matrix:
                muon_params.append(p)
            elif p.ndim >= 2 and "norm" not in name and "embed" not in name and "bias" not in name:
                adam_decay.append(p)
            else:
                adam_nodecay.append(p)

        self.muon_params = muon_params
        self.muon_bufs: list[torch.Tensor] = [torch.zeros_like(p) for p in muon_params]
        self.adamw = torch.optim.AdamW(
            [
                {"params": adam_decay, "weight_decay": weight_decay},
                {"params": adam_nodecay, "weight_decay": 0.0},
            ],
            lr=adamw_lr,
            betas=betas,
            eps=1e-8,
        )
        self.cur_scale = 1.0
        self.n_muon_params = sum(p.numel() for p in muon_params)
        self.n_adam_params = sum(p.numel() for p in adam_decay) + sum(p.numel() for p in adam_nodecay)

    def set_lr_scale(self, scale: float) -> None:
        self.cur_scale = float(scale)
        for pg in self.adamw.param_groups:
            pg["lr"] = self.adamw_base_lr * self.cur_scale

    def zero_grad(self) -> None:
        self.adamw.zero_grad(set_to_none=True)
        for p in self.muon_params:
            p.grad = None

    @torch.no_grad()
    def step_muon(self) -> None:
        lr = self.muon_base_lr * self.cur_scale
        wd = self.weight_decay
        mom = self.muon_momentum
        for p, buf in zip(self.muon_params, self.muon_bufs):
            g = p.grad
            if g is None:
                continue
            if buf.device != g.device or buf.dtype != g.dtype:
                buf.data = buf.data.to(device=g.device, dtype=g.dtype)
            buf.mul_(mom).add_(g)
            # Nesterov momentum lookahead
            g_nesterov = g.add(buf, alpha=mom)
            ortho = zeropower_via_newtonschulz5(g_nesterov, steps=self.ns_steps)
            # Moonlight RMS-matched scaling: 0.2 * sqrt(max(m, n)) aligns update RMS with AdamW
            rms_scale = 0.2 * math.sqrt(float(max(p.shape[0], p.shape[1])))
            if wd > 0.0:
                p.mul_(1.0 - lr * wd)
            p.add_(ortho, alpha=-lr * rms_scale)

    @torch.no_grad()
    def step(self) -> None:
        self.step_muon()
        self.adamw.step()

    def state_dict(self) -> dict[str, Any]:
        return {
            "muon_bufs": [b.cpu() for b in self.muon_bufs],
            "adamw": self.adamw.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.adamw.load_state_dict(state["adamw"])
        for buf, saved in zip(self.muon_bufs, state["muon_bufs"]):
            buf.copy_(saved.to(device=buf.device, dtype=buf.dtype))


def wsd_lr_scale(
    step: int, total_steps: int, *, warmup_frac: float = 0.02, decay_frac: float = 0.20, min_ratio: float = 0.02
) -> float:
    """Warmup-Stable-Decay multiplier in [min_ratio, 1.0]."""
    warmup_steps = max(1, int(round(total_steps * warmup_frac)))
    decay_steps = max(1, int(round(total_steps * decay_frac)))
    stable_end = max(warmup_steps, total_steps - decay_steps)
    if step <= warmup_steps:
        return float(step) / float(warmup_steps)
    if step <= stable_end:
        return 1.0
    prog = min(max((step - stable_end) / float(max(total_steps - stable_end, 1)), 0.0), 1.0)
    # Cosine decay tail (smooth down to min_ratio)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))


# ---------------------------------------------------------------------------
# Data Sources: Local uint16 .bin | Streaming Multi-Source HF | Instruct SFT
# ---------------------------------------------------------------------------
class LocalBinStream:
    def __init__(
        self, path: str | Path, seq_len: int, batch_size: int, seed: int = 7, vocab_size: int = 0
    ) -> None:
        self.arr = np.memmap(str(path), dtype=np.uint16, mode="r")
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.vocab_size = int(vocab_size)
        self.n = len(self.arr)
        self.val_start = int(self.n * 0.90)
        self.pos = 0
        self.rng = np.random.default_rng(seed)

    def _slice(self, start: int) -> tuple[torch.Tensor, torch.Tensor]:
        need = self.batch_size * (self.seq_len + 1)
        raw = np.array(self.arr[start : start + need], dtype=np.int64)
        if self.vocab_size > 0:
            raw = raw % self.vocab_size
        chunk = torch.from_numpy(raw).view(self.batch_size, self.seq_len + 1)
        return chunk[:, :-1], chunk[:, 1:]

    def next_train_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        need = self.batch_size * (self.seq_len + 1)
        if self.pos + need >= self.val_start:
            self.pos = int(self.rng.integers(0, max(1, self.val_start - need - 1)))
        pair = self._slice(self.pos)
        self.pos += need
        return pair

    def get_val_batches(self, n_batches: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        out = []
        need = self.batch_size * (self.seq_len + 1)
        off = self.val_start
        for _ in range(n_batches):
            if off + need > self.n:
                off = self.val_start
            out.append(self._slice(off))
            off += need
        return out


class DirectParquetMixerStream:
    """Fast zero-overhead multi-source Parquet mixer using HfApi + parallel hf_hub_download + pyarrow.

    Avoids datasets.load_dataset's multi-minute/48GB metadata scan on trillion-token repos.
    Downloads 1 shard per source in parallel into cache_dir (e.g. /tmp/cp_data) and streams
    via pyarrow.parquet.ParquetFile.iter_batches with batched Rust BPE tokenization.
    """

    def __init__(
        self,
        sources: list[dict[str, Any]],
        tokenizer_name: str,
        seq_len: int,
        batch_size: int,
        seed: int = 7,
        val_batches: int = 8,
        cache_dir: str = "/tmp/cp_data",
    ) -> None:
        from concurrent.futures import ThreadPoolExecutor
        from huggingface_hub import HfApi, hf_hub_download
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
        self.eos_id = int(self.tok.eos_token_id if self.tok.eos_token_id is not None else 0)
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self.rng = np.random.default_rng(seed)

        api = HfApi()
        self.sources = list(sources)
        self.shard_lists: list[list[str]] = []
        self.shard_pos: list[int] = []
        self.text_keys: list[str] = []
        weights: list[float] = []

        def _list_shards(src: dict[str, Any]) -> list[str]:
            items = list(api.list_repo_tree(src["name"], path_in_repo=src["parquet_dir"], repo_type="dataset"))
            return [x.path for x in items if getattr(x, "path", "").endswith(".parquet")]

        t_init = time.perf_counter()
        with ThreadPoolExecutor(max_workers=max(1, len(sources))) as ex:
            self.shard_lists = list(ex.map(_list_shards, sources))

        for i, src in enumerate(sources):
            assert self.shard_lists[i], f"No parquet shards found for {src['name']}/{src['parquet_dir']}"
            start_idx = (seed // 13) % len(self.shard_lists[i]) if seed > 10 else 0
            self.shard_pos.append(start_idx)
            self.text_keys.append(src.get("text_key", "content"))
            weights.append(float(src.get("weight", 1.0)))

        # Download starting shard of every source in parallel
        def _dl_first(i: int) -> str:
            repo = self.sources[i]["name"]
            fname = self.shard_lists[i][self.shard_pos[i]]
            print(f"[DirectParquet] Downloading {repo}/{fname} ...", flush=True)
            return hf_hub_download(repo_id=repo, filename=fname, repo_type="dataset", cache_dir=self.cache_dir)

        with ThreadPoolExecutor(max_workers=max(1, len(sources))) as ex:
            first_paths = list(ex.map(_dl_first, range(len(sources))))
        print(f"[DirectParquet] Ready ({len(sources)} shards downloaded in {time.perf_counter()-t_init:.1f}s)", flush=True)

        self.iters = [self._iter_parquet(p, self.text_keys[i]) for i, p in enumerate(first_paths)]
        w = np.asarray(weights, dtype=np.float64)
        self.probs = w / w.sum()
        self.buf: list[int] = []
        self._val_cache = [self.next_train_batch() for _ in range(val_batches)]

    def _iter_parquet(self, local_path: str, text_key: str):
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(local_path)
        cols = pf.schema_arrow.names
        col = text_key if text_key in cols else ("content" if "content" in cols else ("text" if "text" in cols else cols[0]))
        for rb in pf.iter_batches(batch_size=128, columns=[col]):
            texts = [t for t in rb.column(0).to_pylist() if isinstance(t, str) and len(t) >= 32]
            if not texts:
                continue
            enc = self.tok(texts, add_special_tokens=False)["input_ids"]
            for ids in enc:
                if ids:
                    ids.append(self.eos_id)
                    yield ids

    def _advance_shard(self, si: int) -> None:
        from huggingface_hub import hf_hub_download

        self.shard_pos[si] = (self.shard_pos[si] + 1) % len(self.shard_lists[si])
        repo = self.sources[si]["name"]
        fname = self.shard_lists[si][self.shard_pos[si]]
        print(f"[DirectParquet] Advancing source {si} -> {repo}/{fname}", flush=True)
        path = hf_hub_download(repo_id=repo, filename=fname, repo_type="dataset", cache_dir=self.cache_dir)
        self.iters[si] = self._iter_parquet(path, self.text_keys[si])

    def next_train_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        need = self.batch_size * (self.seq_len + 1)
        while len(self.buf) < need:
            si = int(self.rng.choice(len(self.iters), p=self.probs))
            try:
                ids = next(self.iters[si])
            except StopIteration:
                self._advance_shard(si)
                ids = next(self.iters[si])
            self.buf.extend(ids)
        chunk = torch.tensor(self.buf[:need], dtype=torch.long).view(self.batch_size, self.seq_len + 1)
        del self.buf[:need]
        return chunk[:, :-1], chunk[:, 1:]

    def get_val_batches(self, n_batches: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return self._val_cache[:n_batches]

    def close(self) -> None:
        self.iters = []


class HFWeightedMixerStream:
    """Weighted multi-source HF streaming packer (FineWeb-Edu + Cosmopedia + Python-Edu)."""

    def __init__(
        self,
        sources: list[dict[str, Any]],
        tokenizer_name: str,
        seq_len: int,
        batch_size: int,
        seed: int = 7,
        val_batches: int = 16,
    ) -> None:
        from datasets import load_dataset
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
        self.eos_id = int(self.tok.eos_token_id if self.tok.eos_token_id is not None else 0)
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)

        self.iters = []
        self.datasets = []
        self.text_keys = []
        weights = []
        for idx, src in enumerate(sources):
            ds = load_dataset(
                src["name"],
                src.get("config"),
                split=src.get("split", "train"),
                streaming=True,
            )
            ds = ds.shuffle(seed=seed + idx * 101, buffer_size=256)
            self.datasets.append(ds)
            self.iters.append(iter(ds))
            self.text_keys.append(src.get("text_key", "text"))
            weights.append(float(src.get("weight", 1.0)))
        w = np.asarray(weights, dtype=np.float64)
        self.probs = w / w.sum()
        self.buf: list[int] = []
        self._val_cache = [self.next_train_batch() for _ in range(val_batches)]

    def _pull_doc(self) -> list[int]:
        for attempt in range(24):
            si = int(self.rng.choice(len(self.iters), p=self.probs))
            try:
                row = next(self.iters[si])
            except StopIteration:
                self.iters[si] = iter(self.datasets[si])
                row = next(self.iters[si])
            except Exception as exc:
                time.sleep(min(1.0 * (attempt + 1), 10.0))
                try:
                    self.iters[si] = iter(self.datasets[si])
                    row = next(self.iters[si])
                except Exception:
                    if attempt == 23:
                        print(f"[HFWeightedMixerStream] warn: stream error {exc}", flush=True)
                    continue
            text = row.get(self.text_keys[si]) or row.get("text") or row.get("content") or ""
            if isinstance(text, str) and len(text) >= 32:
                ids = self.tok.encode(text, add_special_tokens=False)
                if ids:
                    ids.append(self.eos_id)
                    return ids
        return [self.eos_id] * 64

    def next_train_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        need = self.batch_size * (self.seq_len + 1)
        while len(self.buf) < need:
            self.buf.extend(self._pull_doc())
        chunk = torch.tensor(self.buf[:need], dtype=torch.long).view(self.batch_size, self.seq_len + 1)
        del self.buf[:need]
        return chunk[:, :-1], chunk[:, 1:]

    def get_val_batches(self, n_batches: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return self._val_cache[:n_batches]

    def close(self) -> None:
        import gc

        for it in getattr(self, "iters", []):
            if hasattr(it, "close"):
                try:
                    it.close()
                except Exception:
                    pass
        self.iters = []
        self.datasets = []
        gc.collect()


class HFSFTStream:
    """Chat/Instruct SFT streaming packer with assistant-only target masking."""

    def __init__(
        self,
        dataset_name: str,
        dataset_config: str | None,
        tokenizer_name: str,
        seq_len: int,
        batch_size: int,
        seed: int = 7,
        val_batches: int = 8,
        dataset_split: str = "train",
    ) -> None:
        from datasets import load_dataset
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
        self.eos_id = int(self.tok.eos_token_id if self.tok.eos_token_id is not None else 0)
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.ds = load_dataset(dataset_name, dataset_config, split=dataset_split, streaming=True).shuffle(
            seed=seed, buffer_size=2048
        )
        self.it = iter(self.ds)
        self.x_buf: list[int] = []
        self.y_buf: list[int] = []
        self._val_cache = [self.next_train_batch() for _ in range(val_batches)]

    def _encode_messages(self, msgs: list[dict[str, str]]) -> tuple[list[int], list[int]]:
        x_ids: list[int] = []
        y_ids: list[int] = []
        for m in msgs:
            role = m.get("role", "user")
            content = m.get("content", "")
            prefix = f"<|im_start|>{role}\n"
            body = f"{content}<|im_end|>\n"
            p_toks = self.tok.encode(prefix, add_special_tokens=False)
            b_toks = self.tok.encode(body, add_special_tokens=False)
            x_ids.extend(p_toks)
            x_ids.extend(b_toks)
            if role == "assistant":
                y_ids.extend([-100] * len(p_toks))
                y_ids.extend(b_toks)
            else:
                y_ids.extend([-100] * (len(p_toks) + len(b_toks)))
        x_ids.append(self.eos_id)
        y_ids.append(-100)
        return x_ids, y_ids

    def next_train_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        need = self.batch_size * (self.seq_len + 1)
        while len(self.x_buf) < need:
            try:
                row = next(self.it)
            except StopIteration:
                self.it = iter(self.ds)
                row = next(self.it)
            except Exception:
                time.sleep(2.0)
                self.it = iter(self.ds)
                continue
            msgs = row.get("messages") or row.get("conversations")
            if isinstance(msgs, list) and msgs:
                xi, yi = self._encode_messages(msgs)
                self.x_buf.extend(xi)
                self.y_buf.extend(yi)
        x_full = torch.tensor(self.x_buf[:need], dtype=torch.long).view(self.batch_size, self.seq_len + 1)
        y_full = torch.tensor(self.y_buf[:need], dtype=torch.long).view(self.batch_size, self.seq_len + 1)
        del self.x_buf[:need]
        del self.y_buf[:need]
        return x_full[:, :-1], y_full[:, 1:]

    def get_val_batches(self, n_batches: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return self._val_cache[:n_batches]

    def close(self) -> None:
        import gc

        it = getattr(self, "it", None)
        if it is not None and hasattr(it, "close"):
            try:
                it.close()
            except Exception:
                pass
        self.it = None
        self.ds = None
        gc.collect()


class PrefetchStream:
    """Background daemon thread prefetching CPU batches to eliminate HF HTTP/tokenization stalls on H100."""

    def __init__(self, inner: Any, maxsize: int = 32) -> None:
        self.inner = inner
        self._q: queue.Queue[tuple[torch.Tensor, torch.Tensor] | BaseException] = queue.Queue(maxsize=maxsize)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        while not self._stop.is_set():
            try:
                batch = self.inner.next_train_batch()
            except BaseException as exc:
                self._q.put(exc)
                return
            while not self._stop.is_set():
                try:
                    self._q.put(batch, timeout=0.5)
                    break
                except queue.Full:
                    continue

    def next_train_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        item = self._q.get()
        if isinstance(item, BaseException):
            raise item
        return item

    def get_val_batches(self, n_batches: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return self.inner.get_val_batches(n_batches)

    def close(self) -> None:
        self._stop.set()
        try:
            while not self._q.empty():
                self._q.get_nowait()
        except Exception:
            pass
        self._thread.join(timeout=5.0)
        if hasattr(self.inner, "close"):
            self.inner.close()


# ---------------------------------------------------------------------------
# Diagnostics: Test-Time Scaling, Self-Speculative Acceptance, Elastic Dial
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_vm(
    model: CounterpointLM,
    val_batches: list[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    amp_dtype: torch.dtype,
    *,
    ticks_grid: tuple[int, ...] = (6, 12, 16, 20),
    draft_k: int = 5,
) -> dict[str, Any]:
    model.eval()
    target_k = model.max_ticks
    grid_metrics: dict[str, Any] = {}
    op_counts = torch.zeros(4, device=device, dtype=torch.long)

    for K in ticks_grid:
        nll_sum = 0.0
        ops_sum = 0.0
        for x_cpu, y_cpu in val_batches:
            x, y = x_cpu.to(device), y_cpu.to(device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model(x, compute_price=0.0, noise_scale=0.0, active_max_ticks=K, return_trace=True)
            nll_sum += F.cross_entropy(out["logits"].float().reshape(-1, out["logits"].shape[-1]), y.reshape(-1)).item()
            al = torch.stack(out["trace"]["alive_masks"], dim=0)
            ops_sum += al.float().sum(dim=0).mean().item()
            if K == target_k:
                pr = torch.stack(out["trace"]["programs"], dim=0)
                op_counts += torch.bincount(pr[al], minlength=4)
        mn = nll_sum / max(len(val_batches), 1)
        grid_metrics[f"K={K}"] = {
            "nll": round(mn, 4),
            "ppl": round(math.exp(min(mn, 20.0)), 2),
            "ops": round(ops_sum / max(len(val_batches), 1), 2),
        }

    # Self-speculative coarse->fine acceptance rate (K_draft -> K_target)
    alpha_sum = 0.0
    top1_sum = 0.0
    n_spec = min(len(val_batches), 8)
    for bi in range(n_spec):
        x = val_batches[bi][0].to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            z_d = model(x, compute_price=0.0, noise_scale=0.0, active_max_ticks=draft_k)["logits"].float()
            z_t = model(x, compute_price=0.0, noise_scale=0.0, active_max_ticks=target_k)["logits"].float()
        p_d = F.softmax(z_d, dim=-1)
        p_t = F.softmax(z_t, dim=-1)
        alpha_sum += torch.minimum(p_d, p_t).sum(dim=-1).mean().item()
        top1_sum += (z_d.argmax(dim=-1) == z_t.argmax(dim=-1)).float().mean().item()
    alpha = alpha_sum / max(n_spec, 1)
    tot_ops = op_counts.float().sum().clamp_min(1.0)
    shares = {c: round((op_counts[i] / tot_ops).item(), 4) for i, c in enumerate("LGRC")}

    # Elastic price dial at K=target_k
    dial: list[dict[str, Any]] = []
    for p in (0.0, 0.003, 0.006):
        x, y = val_batches[0][0].to(device), val_batches[0][1].to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            o = model(x, compute_price=p, noise_scale=0.0, active_max_ticks=target_k, return_trace=True)
        nll_p = F.cross_entropy(o["logits"].float().reshape(-1, o["logits"].shape[-1]), y.reshape(-1)).item()
        ops_p = torch.stack(o["trace"]["alive_masks"], dim=0).float().sum(dim=0).mean().item()
        dial.append({"price": p, "nll": round(nll_p, 4), "ops": round(ops_p, 2)})

    model.train()
    return {
        "grid": grid_metrics,
        "op_shares": shares,
        "self_spec": {
            "draft_k": draft_k,
            "target_k": target_k,
            "accept_prob": round(alpha, 4),
            "top1_match": round(top1_sum / max(n_spec, 1), 4),
        },
        "elastic_dial": dial,
    }


def compute_mbe_residual_loss(
    logits_deep: torch.Tensor,
    logits_shallow: torch.Tensor,
    targets: torch.Tensor,
    *,
    alpha: float = 0.5,
    hinge_weight: float = 0.1,
    hinge_margin: float = 0.0,
    soft_clamp_tau: float = 10.0,
    top_entropy_frac: float = 0.3,
) -> torch.Tensor:
    """PENNe Many-Body Expansion (MBE) residual-weighted CE + S1.7 soft-clamp + depth hinge.

    Weights tokens by shallow-to-deep residual gain `w_i = 1 + alpha * clip(CE_shallow - CE_deep.detach(), 0, 5)`
    normalized by the valid batch mean, applies the smooth C^1 outlier soft-clamp above `soft_clamp_tau`,
    and adds a hinge pushing `CE_deep < CE_shallow - hinge_margin` on the top `top_entropy_frac`
    highest-entropy shallow tokens.
    """
    flat_deep = logits_deep.float().reshape(-1, logits_deep.shape[-1])
    flat_shallow = logits_shallow.detach().float().reshape(-1, logits_shallow.shape[-1])
    flat_targets = targets.reshape(-1)
    valid = flat_targets != -100
    valid_f = valid.float()
    n_valid = valid_f.sum().clamp_min(1.0)

    with torch.no_grad():
        ce_shallow = F.cross_entropy(flat_shallow, flat_targets, reduction="none", ignore_index=-100)
        p_shallow = F.softmax(flat_shallow, dim=-1)
        h_shallow = -(p_shallow * p_shallow.clamp_min(1e-12).log()).sum(dim=-1)

    ce_deep = F.cross_entropy(flat_deep, flat_targets, reduction="none", ignore_index=-100)

    delta_res = (ce_shallow - ce_deep.detach()).clamp(0.0, 5.0)
    w_raw = 1.0 + float(alpha) * delta_res
    w_mean = (w_raw * valid_f).sum().div(n_valid).detach().clamp_min(1e-6)
    w_norm = w_raw / w_mean

    if soft_clamp_tau > 0.0:
        tau = float(soft_clamp_tau)
        ce_clamped = torch.where(
            ce_deep > tau,
            tau + torch.log1p((ce_deep - tau).clamp_min(0.0)),
            ce_deep,
        )
    else:
        ce_clamped = ce_deep
    weighted_ce = (w_norm * ce_clamped * valid_f).sum() / n_valid

    if float(hinge_weight) > 0.0 and bool(valid.any()) and float(top_entropy_frac) > 0.0:
        q = min(max(1.0 - float(top_entropy_frac), 0.0), 1.0)
        h_thresh = torch.quantile(h_shallow[valid], q)
        high_ent = valid & (h_shallow >= h_thresh)
        hinge_tok = F.relu(ce_deep - ce_shallow + float(hinge_margin))
        loss_hinge = (hinge_tok * high_ent.float()).sum() / high_ent.float().sum().clamp_min(1.0)
    else:
        loss_hinge = weighted_ce.new_zeros(())

    return weighted_ce + float(hinge_weight) * loss_hinge


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Muon + WSD trainer for Counterpoint-135M-Max")
    ap.add_argument("--config", type=str, default="configs/counterpoint_135m_max.yaml")
    ap.add_argument("--out-dir", type=str, default="runs/counterpoint_135m_max")
    ap.add_argument("--local-bin", type=str, default="", help="Optional local uint16 .bin dataset for offline/smoke runs")
    ap.add_argument("--sft-dataset", type=str, default="", help="Optional HF chat dataset (e.g. HuggingFaceTB/smoltalk or smoltalk2)")
    ap.add_argument("--sft-config", type=str, default="all")
    ap.add_argument("--sft-split", type=str, default="train")
    ap.add_argument("--teacher-model", type=str, default="", help="Optional frozen HF teacher (e.g. HuggingFaceTB/SmolLM2-1.7B) for KL distillation")
    ap.add_argument("--kl-coef", type=float, default=0.5, help="Blend weight for teacher KL when --teacher-model is set")
    ap.add_argument("--kl-temp", type=float, default=1.5)
    ap.add_argument("--total-tokens", type=int, default=0, help="Override train.total_tokens")
    ap.add_argument("--max-steps", type=int, default=0, help="Explicit step override (useful for smoke tests)")
    ap.add_argument("--max-seconds", type=float, default=0.0, help="Optional graceful wall-clock time cap in seconds")
    ap.add_argument("--seq-len", type=int, default=0, help="Override sequence length (e.g. 4096 for ctx ext)")
    ap.add_argument("--micro-batch-size", type=int, default=0)
    ap.add_argument("--grad-accum", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=0)
    ap.add_argument("--val-batches", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0, help="Optional seed override (seed > 10 advances starting parquet shard)")
    ap.add_argument("--dtype", type=str, default="", choices=["", "bfloat16", "float16", "float32"])
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--grad-ckpt", action="store_true", help="Enable per-tick operator gradient checkpointing to slash VRAM")
    ap.add_argument("--resume", type=str, default="", help="Path to checkpoint .pt to resume training or start SFT/ctx-ext")
    ap.add_argument("--weights-only-init", action="store_true", help="Load only model weights from --resume (fresh optimizer/step for SFT or ctx-ext)")
    ap.add_argument("--reset-scheduler", action="store_true", help="Re-initialize scheduler weights/balance_bias after --resume (for uncollapse rescue)")
    ap.add_argument("--mbe-residual", action="store_true", help="Enable opt-in PENNe MBE residual supervision across shallow vs deep ticks")
    ap.add_argument("--mbe-shallow-ticks", type=int, default=4, help="Shallow tick count K_shallow for MBE residual supervision")
    ap.add_argument("--mbe-alpha", type=float, default=0.5, help="MBE residual difficulty weighting coefficient")
    ap.add_argument("--mbe-hinge-weight", type=float, default=0.1, help="Depth-improvement hinge weight on high-entropy shallow tokens")
    ap.add_argument("--mbe-soft-clamp", type=float, default=10.0, help="PENNe S1.7 smooth C^1 outlier soft-clamp threshold (<=0 disables)")
    ap.add_argument("--export-hf", type=str, default="", help="Export standalone HF PreTrainedModel dir at end")
    return ap


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    tcfg = dict(raw.get("train", {}))
    cp_cfg = CounterpointConfig.from_dict(raw["counterpoint"])
    tokenizer_name = raw.get("tokenizer_name", "HuggingFaceTB/SmolLM2-135M")

    seq_len = int(args.seq_len or tcfg.get("seq_len", cp_cfg.max_seq_len))
    if seq_len > cp_cfg.max_seq_len:
        cp_cfg = replace(cp_cfg, max_seq_len=seq_len)

    micro_b = int(args.micro_batch_size or tcfg.get("micro_batch_size", 8))
    grad_accum = int(args.grad_accum or tcfg.get("grad_accum", 8))
    toks_per_step = micro_b * grad_accum * seq_len

    total_tokens = int(args.total_tokens or tcfg.get("total_tokens", 6_000_000_000))
    total_steps = int(args.max_steps) if args.max_steps > 0 else max(1, total_tokens // toks_per_step)
    eval_every = int(args.eval_every or tcfg.get("eval_every", 500))
    save_every = int(args.save_every or tcfg.get("save_every", 1000))
    log_every = int(args.log_every or tcfg.get("log_every", 25))
    seed = int(args.seed or tcfg.get("seed", 7))

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    dtype_str = args.dtype or tcfg.get("dtype", "bfloat16")
    amp_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype_str]
    if device.type == "cuda" and amp_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        amp_dtype = torch.float16

    model = CounterpointLM(cp_cfg).to(device)
    if args.grad_ckpt:
        model.gradient_checkpointing = True
    n_params = sum(p.numel() for p in model.parameters())
    kv_b = len(cp_cfg.operators.kv_write_ticks) * 2 * cp_cfg.operators.num_kv_heads * cp_cfg.operators.head_dim * 2

    opt = MuonAdamW(
        model,
        muon_lr=float(tcfg.get("muon_lr", 0.02)),
        muon_momentum=float(tcfg.get("muon_momentum", 0.95)),
        adamw_lr=float(tcfg.get("adamw_lr", 1.5e-3)),
        weight_decay=float(tcfg.get("weight_decay", 0.05)),
    )
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"], strict=True)
        if args.reset_scheduler:
            from counterpoint.scheduler import CausalInstructionScheduler

            model.scheduler = CausalInstructionScheduler(cp_cfg.d_model, cp_cfg.max_ticks, cp_cfg.scheduler).to(device)
            # Rebuild optimizer so AdamW holds the fresh scheduler parameters
            opt = MuonAdamW(
                model,
                muon_lr=float(tcfg.get("muon_lr", 0.02)),
                muon_momentum=float(tcfg.get("muon_momentum", 0.95)),
                adamw_lr=float(tcfg.get("adamw_lr", 1.5e-3)),
                weight_decay=float(tcfg.get("weight_decay", 0.05)),
            )
            print("Re-initialized CausalInstructionScheduler for balanced L/G/R rescue!", flush=True)
        if not args.weights_only_init and not args.reset_scheduler:
            if "opt" in ckpt:
                opt.load_state_dict(ckpt["opt"])
            start_step = int(ckpt.get("step", 0))
        print(f"Loaded checkpoint {args.resume} (start_step={start_step}, weights_only={args.weights_only_init}, reset_sched={args.reset_scheduler})", flush=True)

    run_model: nn.Module = model
    if bool(tcfg.get("compile", False)) and not args.no_compile and device.type == "cuda":
        if hasattr(torch, "_dynamo"):
            torch._dynamo.config.cache_size_limit = 32
            if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
                torch._dynamo.config.accumulated_cache_size_limit = 64
        run_model = torch.compile(model)  # type: ignore[assignment]

    teacher: nn.Module | None = None
    if args.teacher_model:
        from transformers import AutoModelForCausalLM

        teacher = AutoModelForCausalLM.from_pretrained(
            args.teacher_model, dtype=amp_dtype, trust_remote_code=True
        ).to(device).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(f"Loaded frozen KL teacher: {args.teacher_model} (kl_coef={args.kl_coef}, temp={args.kl_temp})", flush=True)

    if args.local_bin:
        stream: Any = LocalBinStream(
            args.local_bin, seq_len=seq_len, batch_size=micro_b, seed=seed, vocab_size=cp_cfg.vocab_size
        )
    elif args.sft_dataset:
        stream = PrefetchStream(
            HFSFTStream(
                args.sft_dataset,
                args.sft_config if args.sft_config != "none" else None,
                tokenizer_name=tokenizer_name,
                seq_len=seq_len,
                batch_size=micro_b,
                seed=seed,
                val_batches=args.val_batches,
                dataset_split=args.sft_split,
            ),
            maxsize=32,
        )
    else:
        use_direct = all(isinstance(s, dict) and s.get("parquet_dir") for s in tcfg["data_mix"])
        inner_stream: Any = (
            DirectParquetMixerStream(
                tcfg["data_mix"],
                tokenizer_name=tokenizer_name,
                seq_len=seq_len,
                batch_size=micro_b,
                seed=seed,
                val_batches=args.val_batches,
            )
            if use_direct
            else HFWeightedMixerStream(
                tcfg["data_mix"],
                tokenizer_name=tokenizer_name,
                seq_len=seq_len,
                batch_size=micro_b,
                seed=seed,
                val_batches=args.val_batches,
            )
        )
        stream = PrefetchStream(inner_stream, maxsize=32)
    val_batches = stream.get_val_batches(args.val_batches)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Counterpoint-135M-Max | params={n_params:,} (muon={opt.n_muon_params:,}, adamw={opt.n_adam_params:,}) "
        f"| KV={kv_b} B/tok | steps={total_steps:,} ({total_steps*toks_per_step/1e9:.3f}B tok, {toks_per_step:,} tok/step) "
        f"| dtype={amp_dtype} | device={device}",
        flush=True,
    )
    if args.mbe_residual:
        print(
            f"[PENNe-MBE] Enabled | K_shallow={args.mbe_shallow_ticks} alpha={args.mbe_alpha} "
            f"hinge_weight={args.mbe_hinge_weight} soft_clamp_tau={args.mbe_soft_clamp}",
            flush=True,
        )

    warmup_frac = float(tcfg.get("warmup_frac", 0.02))
    decay_frac = float(tcfg.get("decay_frac", 0.20))
    min_lr_ratio = float(tcfg.get("min_lr_ratio", 0.02))
    grad_clip = float(tcfg.get("grad_clip", 1.0))
    stable_end_step = max(1, total_steps - max(1, int(round(total_steps * decay_frac))))
    rng = np.random.default_rng(seed + start_step)

    logs: list[dict[str, Any]] = []
    eval_history: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    model.train()

    for step in range(start_step + 1, total_steps + 1):
        lr_scale = wsd_lr_scale(
            step, total_steps, warmup_frac=warmup_frac, decay_frac=decay_frac, min_ratio=min_lr_ratio
        )
        opt.set_lr_scale(lr_scale)

        price_max = cp_cfg.scheduler.price_sample_max
        price = float(rng.uniform(0.0, price_max)) if step > max(20, int(total_steps * warmup_frac)) else 0.0
        noise = max(0.10, 1.0 - 0.90 * (step / float(max(total_steps, 1))))

        opt.zero_grad()
        loss_acc = 0.0
        for _ in range(grad_accum):
            x_cpu, y_cpu = stream.next_train_batch()
            x, y = x_cpu.to(device, non_blocking=True), y_cpu.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                shallow_logits: torch.Tensor | None = None
                if args.mbe_residual:
                    was_training = model.training
                    model.eval()
                    with torch.no_grad():
                        shallow_logits = model(
                            x,
                            compute_price=0.0,
                            noise_scale=0.0,
                            use_balance_bias=False,
                            active_max_ticks=args.mbe_shallow_ticks,
                        )["logits"].detach()
                    model.train(was_training)
                out = run_model(x, targets=y, compute_price=price, noise_scale=noise)
                if args.mbe_residual and shallow_logits is not None:
                    task_loss_for_step = compute_mbe_residual_loss(
                        out["logits"],
                        shallow_logits,
                        y,
                        alpha=args.mbe_alpha,
                        hinge_weight=args.mbe_hinge_weight,
                        soft_clamp_tau=args.mbe_soft_clamp,
                    )
                    step_loss = task_loss_for_step + (out["loss"] - out["task_loss"])
                else:
                    task_loss_for_step = out["task_loss"]
                    step_loss = out["loss"]
                if teacher is not None and args.kl_coef > 0.0:
                    with torch.no_grad():
                        t_logits = teacher(x, use_cache=False).logits
                    s_logits = out["logits"]
                    valid = (y != -100)
                    if bool(valid.any()):
                        inv_t = 1.0 / float(args.kl_temp)
                        s_v = s_logits[valid].float() * inv_t
                        t_v = t_logits[valid].float() * inv_t
                        # Chunked KL over tokens to keep peak memory tiny
                        kl_acc = s_v.new_zeros(())
                        chunk_n = 512
                        n_tok = s_v.shape[0]
                        for c0 in range(0, n_tok, chunk_n):
                            c1 = min(c0 + chunk_n, n_tok)
                            lp_s = F.log_softmax(s_v[c0:c1], dim=-1)
                            p_t = F.softmax(t_v[c0:c1], dim=-1)
                            kl_acc = kl_acc + F.kl_div(lp_s, p_t, reduction="sum")
                        kl_loss = (kl_acc / float(n_tok)) * (float(args.kl_temp) ** 2)
                        step_loss = (1.0 - args.kl_coef) * task_loss_for_step + args.kl_coef * kl_loss + out["compute_loss"] + out["entropy_loss"]
                loss = step_loss / float(grad_accum)
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            loss_acc += float(out["task_loss"].item()) / float(grad_accum)

        if use_scaler:
            scaler.unscale_(opt.adamw)
            inv_scale = 1.0 / max(float(scaler.get_scale()), 1e-12)
            for p in opt.muon_params:
                if p.grad is not None:
                    p.grad.mul_(inv_scale)
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).item())
        if use_scaler:
            if math.isfinite(gnorm):
                opt.step_muon()
            scaler.step(opt.adamw)
            scaler.update()
        else:
            if math.isfinite(gnorm):
                opt.step()
            else:
                print(f"[WARN] Non-finite grad_norm={gnorm} at step {step}; skipping optimizer step!", flush=True)

        def _save_atomic(path: Path) -> None:
            tmp = path.with_suffix(path.suffix + ".tmp")
            torch.save(
                {"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "config": cp_cfg.to_dict()},
                tmp,
            )
            os.replace(tmp, path)

        hit_time_cap = bool(args.max_seconds > 0.0 and (time.perf_counter() - t0) >= args.max_seconds)
        is_last = (step == total_steps) or hit_time_cap

        if step == 1 or step % log_every == 0 or is_last:
            elapsed = time.perf_counter() - t0
            tok_s = ((step - start_step) * toks_per_step) / max(elapsed, 1e-6)
            rec = {
                "step": step,
                "tokens": step * toks_per_step,
                "lr_scale": round(lr_scale, 5),
                "task_nll": round(loss_acc, 4),
                "grad_norm": round(gnorm, 3),
                "tok_per_s": round(tok_s, 1),
            }
            logs.append(rec)
            print(
                f"step {step:6d}/{total_steps} | tok={step*toks_per_step/1e6:7.1f}M | nll={loss_acc:.4f} "
                f"| gnorm={gnorm:.2f} | lr_s={lr_scale:.3f} | {tok_s:,.0f} tok/s",
                flush=True,
            )

        if step == stable_end_step and total_steps >= 100:
            _save_atomic(out_dir / "stable_end.pt")

        if step % eval_every == 0 or is_last:
            ev = evaluate_vm(model, val_batches, device, amp_dtype)
            ev["step"] = step
            ev["tokens"] = step * toks_per_step
            eval_history.append(ev)
            g = ev["grid"]
            print(
                f"  [EVAL step={step}] K=6:{g['K=6']['nll']:.4f} K=12:{g['K=12']['nll']:.4f} "
                f"K=16:{g['K=16']['nll']:.4f} (PPL {g['K=16']['ppl']:.1f}, {g['K=16']['ops']:.1f}op) "
                f"K=20:{g['K=20']['nll']:.4f} | spec_a={ev['self_spec']['accept_prob']:.3f} "
                f"shares={ev['op_shares']}",
                flush=True,
            )

        if step % save_every == 0 or is_last:
            _save_atomic(out_dir / "latest.pt")

        if hit_time_cap:
            print(f"[TIME CAP] Reached --max-seconds={args.max_seconds:.0f}s at step {step}/{total_steps}; wrapping up cleanly.", flush=True)
            total_steps = step
            break

    summary = {
        "name": raw.get("name", "counterpoint_135m_max"),
        "params": n_params,
        "muon_params": opt.n_muon_params,
        "adamw_params": opt.n_adam_params,
        "kv_bytes_per_tok": kv_b,
        "total_steps": total_steps,
        "total_tokens": total_steps * toks_per_step,
        "train_sec": round(time.perf_counter() - t0, 1),
        "logs": logs,
        "eval_history": eval_history,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if args.export_hf:
        export_path = export_counterpoint_hf(
            model,
            args.export_hf,
            tokenizer_name=(None if args.local_bin else tokenizer_name),
            save_dtype=(torch.bfloat16 if amp_dtype != torch.float32 else torch.float32),
        )
        summary["hf_export"] = str(export_path)
        print(f"Exported standalone HF model to {export_path}", flush=True)

    if hasattr(stream, "close"):
        stream.close()
    return summary


def main() -> None:
    args = build_arg_parser().parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
