"""Deterministic uint16 binary token shard loader (DataDecide DCLM) with strict train/val isolation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


class Uint16TokenDataset:
    """Memory-mapped sequential uint16 token stream with explicit [start, end) token bounds."""

    def __init__(self, path: str | Path, *, start_token: int = 0, end_token: int | None = None):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Token shard not found: {self.path}")
        raw = np.memmap(self.path, dtype="<u2", mode="r")
        total = int(raw.shape[0])
        end = total if end_token is None else min(end_token, total)
        if not (0 <= start_token < end <= total):
            raise ValueError(f"Invalid token range [{start_token}, {end}) for shard of length {total}")
        self.tokens = raw[start_token:end]
        self.start_token = start_token
        self.end_token = end

    def __len__(self) -> int:
        return int(self.tokens.shape[0])

    def get_batch(self, step: int, *, batch_size: int, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        stride = batch_size * (seq_len + 1)
        offset = (step * stride) % max(len(self.tokens) - stride, 1)
        chunk = np.asarray(self.tokens[offset : offset + stride], dtype=np.int64)
        arr = torch.from_numpy(chunk).view(batch_size, seq_len + 1)
        x = arr[:, :-1].to(device, non_blocking=True)
        y = arr[:, 1:].to(device, non_blocking=True)
        return x, y
