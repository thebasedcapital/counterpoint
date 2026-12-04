"""REFINE operator: token-local SwiGLU with physically sparse packed execution at eval."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from counterpoint.config import OperatorConfig


class RefineOp(nn.Module):
    """Shared REFINE channel-mixing hardware operator."""

    def __init__(self, d_model: int, cfg: OperatorConfig):
        super().__init__()
        self.d_model = d_model
        self.hidden_dim = cfg.refine_hidden_dim
        self.gate_up_proj = nn.Linear(d_model, 2 * self.hidden_dim, bias=False)
        self.down_proj = nn.Linear(self.hidden_dim, d_model, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def _apply_dense(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.dropout(self.down_proj(F.silu(gate) * up))

    def forward(
        self,
        x: torch.Tensor,
        *,
        selected_mask: torch.Tensor | None = None,
        check_empty: bool = False,
    ) -> torch.Tensor:
        if selected_mask is not None and not torch.is_grad_enabled():
            if x.shape[1] == 1:
                return self._apply_dense(x) * selected_mask.to(x.dtype).unsqueeze(-1)
            if check_empty and not bool(selected_mask.any()):
                return torch.zeros_like(x)
            sel_out = self._apply_dense(x[selected_mask])
            delta = torch.zeros_like(x, dtype=sel_out.dtype)
            delta[selected_mask] = sel_out
            return delta
        return self._apply_dense(x)
