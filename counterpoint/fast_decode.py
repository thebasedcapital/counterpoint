"""CUDA-Graph single-token decode runner for CounterpointLM and ControlTransformerLM."""
from __future__ import annotations

import contextlib
import time
from typing import Any

import torch
import torch.nn.functional as F

from counterpoint.control import ControlTransformerLM, TransformerKVCache
from counterpoint.model import CounterpointCache, CounterpointLM
from counterpoint.nn import apply_rope
from counterpoint.operators.local import LocalTickCache
from counterpoint.scheduler import COMMIT, GLOBAL, LOCAL, REFINE


def _autocast_ctx(device: torch.device, dtype: torch.dtype | None):
    if dtype is not None:
        return torch.autocast(device_type=device.type, dtype=dtype)
    return contextlib.nullcontext()


class StaticDecodeRunner:
    """Reusable CUDA-Graph single-token decode runner with static KV/state buffers.

    Supports both `CounterpointLM` and `ControlTransformerLM` with identical graph-capture
    and buffer-update mechanics for apples-to-apples wall-clock decode benchmarks.
    """

    def __init__(
        self,
        model: CounterpointLM | ControlTransformerLM,
        *,
        batch_size: int = 1,
        max_seq_len: int | None = None,
        dtype: torch.dtype | None = torch.float16,
        global_active_ticks: set[int] | None = None,
        local_active_ticks: set[int] | None = None,
        active_max_ticks: int | None = None,
        compute_price: float | torch.Tensor | None = None,
        loopcd_omega: float = 0.0,
        loopcd_early_tick: int | None = None,
        loopcd_mode: str = "hidden_postnorm",
        warmup_steps: int = 3,
    ) -> None:
        if not isinstance(model, (CounterpointLM, ControlTransformerLM)):
            raise TypeError(
                f"StaticDecodeRunner supports CounterpointLM and ControlTransformerLM, got {type(model).__name__}"
            )
        param = next(model.parameters())
        if not param.is_cuda:
            raise ValueError("StaticDecodeRunner requires model to be on a CUDA device")

        self.model = model
        self.is_counterpoint = isinstance(model, CounterpointLM)
        self.device = param.device
        self.batch_size = int(batch_size)
        self.max_seq_len = int(max_seq_len if max_seq_len is not None else model.cfg.max_seq_len)
        self.global_active_ticks = global_active_ticks
        self.local_active_ticks = local_active_ticks
        self.active_max_ticks = active_max_ticks
        self.loopcd_omega = float(loopcd_omega)
        self.loopcd_early_tick = loopcd_early_tick
        self.loopcd_mode = loopcd_mode
        if self.is_counterpoint:
            assert isinstance(model, CounterpointLM)
            _nt = self.active_max_ticks if self.active_max_ticks is not None else model.max_ticks
            _ds = 1.0 / float(_nt)
            _s_vals = [(t + 1) * _ds for t in range(_nt)]
            _s_vals[-1] = 1.0
            self._s_tensors = [torch.tensor(s, device=self.device, dtype=torch.float32) for s in _s_vals]
        else:
            self._s_tensors = []

        if dtype is None:
            self.autocast_dtype = (
                torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else None
            )
        elif param.dtype == dtype or dtype == torch.float32:
            self.autocast_dtype = None
        else:
            self.autocast_dtype = dtype

        self.compute_price_buf: torch.Tensor | None = None
        if self.is_counterpoint and compute_price is not None:
            if isinstance(compute_price, torch.Tensor):
                self.compute_price_buf = compute_price.to(device=self.device, dtype=torch.float32).clone()
            else:
                self.compute_price_buf = torch.full(
                    (1, 1, 1), float(compute_price), device=self.device, dtype=torch.float32
                )

        # Static graph I/O and position/mask state
        self.static_input_ids = torch.zeros((self.batch_size, 1), device=self.device, dtype=torch.long)
        self.static_cur_pos = torch.zeros((1,), device=self.device, dtype=torch.long)
        self.static_attn_mask = torch.zeros(
            (self.batch_size, 1, 1, self.max_seq_len), device=self.device, dtype=torch.bool
        )
        self._pos = 0

        # Allocate static caches matching exact eager cache dtypes/shapes
        self._init_static_caches()

        # Warmup and capture CUDA graph
        self.graph = torch.cuda.CUDAGraph()
        self.static_logits: torch.Tensor
        self.static_next_tok: torch.Tensor
        self._capture(warmup_steps=max(warmup_steps, 2))

    @torch.no_grad()
    def _init_static_caches(self) -> None:
        B = self.batch_size
        M = self.max_seq_len
        dummy_tok = torch.zeros((B, 1), device=self.device, dtype=torch.long)

        if self.is_counterpoint:
            model = self.model
            assert isinstance(model, CounterpointLM)
            for gop in model.global_ops:
                gop._get_rope(M, self.device)
            with _autocast_ctx(self.device, self.autocast_dtype):
                dry = model(
                    dummy_tok,
                    use_cache=True,
                    compute_price=self.compute_price_buf,
                    active_max_ticks=self.active_max_ticks,
                    global_active_ticks=self.global_active_ticks,
                    local_active_ticks=self.local_active_ticks,
                    loopcd_omega=self.loopcd_omega,
                    loopcd_early_tick=self.loopcd_early_tick,
                    loopcd_mode=self.loopcd_mode,
                )
            dry_cache: CounterpointCache = dry["cache"]
            self.use_kv_banks = len(model.kv_write_ticks) > 0
            bank_list = dry_cache.global_banks if self.use_kv_banks else dry_cache.global_ticks
            kv_dtype = next(
                (gc.k_buf.dtype for gc in bank_list if gc is not None),
                self.autocast_dtype or next(model.parameters()).dtype,
            )
            conv_dtype = next(
                (lc.conv_buf.dtype for lc in dry_cache.local_ticks if lc is not None),
                next(model.parameters()).dtype,
            )
            g_op = model.global_op
            l_op = model.local_op
            pad_len = max(l_op.conv_kernel - 1, 0)
            num_ticks = self.active_max_ticks if self.active_max_ticks is not None else model.max_ticks

            self.k_bufs: list[torch.Tensor | None] = []
            self.v_bufs: list[torch.Tensor | None] = []
            self.conv_bufs: list[torch.Tensor | None] = []
            self.local_states: list[torch.Tensor | None] = []

            if self.use_kv_banks:
                for _ in range(len(model.kv_write_ticks)):
                    self.k_bufs.append(
                        torch.zeros(
                            (B, g_op.num_kv_heads, M, g_op.head_dim),
                            device=self.device,
                            dtype=kv_dtype,
                        )
                    )
                    self.v_bufs.append(
                        torch.zeros(
                            (B, g_op.num_kv_heads, M, g_op.head_dim),
                            device=self.device,
                            dtype=kv_dtype,
                        )
                    )
            else:
                for tick in range(num_ticks):
                    allow_g = self.global_active_ticks is None or tick in self.global_active_ticks
                    if allow_g:
                        self.k_bufs.append(
                            torch.zeros(
                                (B, g_op.num_kv_heads, M, g_op.head_dim),
                                device=self.device,
                                dtype=kv_dtype,
                            )
                        )
                        self.v_bufs.append(
                            torch.zeros(
                                (B, g_op.num_kv_heads, M, g_op.head_dim),
                                device=self.device,
                                dtype=kv_dtype,
                            )
                        )
                    else:
                        self.k_bufs.append(None)
                        self.v_bufs.append(None)

            for tick in range(num_ticks):
                allow_l = self.local_active_ticks is None or tick in self.local_active_ticks
                if allow_l:
                    self.conv_bufs.append(
                        torch.zeros((B, l_op.d_model, pad_len), device=self.device, dtype=conv_dtype)
                    )
                    self.local_states.append(
                        torch.zeros(
                            (B, l_op.num_heads, l_op.key_head_dim, l_op.value_head_dim),
                            device=self.device,
                            dtype=torch.float32,
                        )
                    )
                else:
                    self.conv_bufs.append(None)
                    self.local_states.append(None)
        else:
            model = self.model
            assert isinstance(model, ControlTransformerLM)
            model._get_rope(M, self.device)
            with _autocast_ctx(self.device, self.autocast_dtype):
                dry = model(dummy_tok, use_cache=True)
            dry_cache_tfm: TransformerKVCache = dry["cache"]
            kv_dtype = dry_cache_tfm.k_bufs[0].dtype
            cfg = model.cfg
            self.k_bufs = [
                torch.zeros((B, cfg.num_kv_heads, M, cfg.head_dim), device=self.device, dtype=kv_dtype)
                for _ in range(cfg.n_layers)
            ]
            self.v_bufs = [
                torch.zeros((B, cfg.num_kv_heads, M, cfg.head_dim), device=self.device, dtype=kv_dtype)
                for _ in range(cfg.n_layers)
            ]
            self.conv_bufs = []
            self.local_states = []

    def _step_control(self) -> torch.Tensor:
        model = self.model
        assert isinstance(model, ControlTransformerLM)
        B = self.batch_size
        pos = self.static_cur_pos

        cos_all, sin_all = model._get_rope(self.max_seq_len, self.device)
        cos = cos_all.index_select(0, pos)
        sin = sin_all.index_select(0, pos)

        h = model.embed.embed_tokens(self.static_input_ids)
        for i, layer in enumerate(model.layers):
            x = layer.attn_norm(h)
            q_raw, k_raw, v_raw = torch.split(
                layer.qkv_proj(x), [layer.q_dim, layer.kv_dim, layer.kv_dim], dim=-1
            )
            q = apply_rope(
                layer.q_norm(q_raw.view(B, 1, layer.num_heads, layer.head_dim)), cos, sin
            ).transpose(1, 2)
            k_new = apply_rope(
                layer.k_norm(k_raw.view(B, 1, layer.num_kv_heads, layer.head_dim)), cos, sin
            ).transpose(1, 2)
            v_new = v_raw.view(B, 1, layer.num_kv_heads, layer.head_dim).transpose(1, 2)

            k_buf = self.k_bufs[i]
            v_buf = self.v_bufs[i]
            assert k_buf is not None and v_buf is not None
            k_buf.index_copy_(2, pos, k_new)
            v_buf.index_copy_(2, pos, v_new)

            if layer.num_kv_heads != layer.num_heads:
                g = layer.num_heads // layer.num_kv_heads
                k_rep = k_buf.repeat_interleave(g, dim=1)
                v_rep = v_buf.repeat_interleave(g, dim=1)
            else:
                k_rep, v_rep = k_buf, v_buf

            attn = F.scaled_dot_product_attention(
                q, k_rep, v_rep, attn_mask=self.static_attn_mask, is_causal=False
            )
            h = h + layer.dropout(layer.out_proj(attn.transpose(1, 2).reshape(B, 1, layer.q_dim)))
            u = layer.ffn_norm(h)
            gate, up = layer.gate_up_proj(u).chunk(2, dim=-1)
            h = h + layer.dropout(layer.down_proj(F.silu(gate) * up))

        return model.embed.project_logits(model.final_norm(h))

    def _global_static_step(
        self,
        x: torch.Tensor,
        tick_idx: int,
        selected_mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos: torch.Tensor,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
    ) -> torch.Tensor:
        model = self.model
        assert isinstance(model, CounterpointLM)
        g_op = model.global_op
        B = self.batch_size

        proj = g_op.qkvg_proj(x)
        if g_op.use_output_gate:
            q_raw, k_raw, v_raw, gate_raw = torch.split(
                proj, [g_op.q_dim, g_op.kv_dim, g_op.kv_dim, g_op.q_dim], dim=-1
            )
        else:
            q_raw, k_raw, v_raw = torch.split(proj, [g_op.q_dim, g_op.kv_dim, g_op.kv_dim], dim=-1)
            gate_raw = None

        k_new = g_op.k_norm(k_raw.view(B, 1, g_op.num_kv_heads, g_op.head_dim))
        k_new = apply_rope(k_new, cos, sin).transpose(1, 2)
        v_new = v_raw.view(B, 1, g_op.num_kv_heads, g_op.head_dim).transpose(1, 2)

        k_buf.index_copy_(2, pos, k_new)
        v_buf.index_copy_(2, pos, v_new)

        k_rep = g_op._repeat_kv(k_buf)
        v_rep = g_op._repeat_kv(v_buf)
        q = g_op.q_norm(q_raw.view(B, 1, g_op.num_heads, g_op.head_dim))
        q = apply_rope(q, cos, sin).transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(
            q, k_rep, v_rep, attn_mask=self.static_attn_mask, is_causal=False
        )
        head_scale = g_op.tick_head_scale[tick_idx].to(attn_out.dtype).view(1, g_op.num_heads, 1, 1)
        attn_out = (attn_out * head_scale).transpose(1, 2).reshape(B, 1, g_op.q_dim)
        if gate_raw is not None:
            attn_out = attn_out * torch.sigmoid(gate_raw)

        delta = g_op.out_proj(attn_out)
        return delta * selected_mask.to(delta.dtype).unsqueeze(-1)

    def _step_counterpoint(self) -> torch.Tensor:
        model = self.model
        assert isinstance(model, CounterpointLM)
        B = self.batch_size
        pos = self.static_cur_pos

        h0 = model.embed.embed_tokens(self.static_input_ids)
        h0_anchor = (
            model.h0_norm(h0)
            if ((model.use_h0_recall or model.molo_h0_reinject) and model.h0_norm is not None)
            else None
        )
        h = h0
        alive = torch.ones((B, 1), dtype=torch.bool, device=self.device)
        exec_counts = torch.zeros((B, 1, 3), dtype=torch.float32, device=self.device)
        op_depths = (
            torch.zeros((B, 1, 3), dtype=torch.float32, device=self.device)
            if model.decoupled_op_clocks
            else None
        )
        prev_op = torch.zeros((B, 1, 4), dtype=torch.float32, device=self.device)
        residual_ratio = (
            torch.zeros((B, 1, 1), dtype=torch.float32, device=self.device)
            if model.cfg.scheduler.use_residual_norm
            else None
        )
        taps_state = None

        cos_all, sin_all = model.global_op._get_rope(self.max_seq_len, self.device)
        cos = cos_all.index_select(0, pos)
        sin = sin_all.index_select(0, pos)

        num_ticks = self.active_max_ticks if self.active_max_ticks is not None else model.max_ticks
        ds = 1.0 / float(num_ticks)
        s_vals = [(t + 1) * ds for t in range(num_ticks)]
        s_vals[-1] = 1.0
        ds_vals = [ds] * num_ticks
        bank_written = [False] * len(model.kv_write_ticks)

        use_loopcd = (self.loopcd_omega != 0.0) and (num_ticks >= 2)
        lcd_early = (
            max(0, min(num_ticks - 2, int(self.loopcd_early_tick)))
            if self.loopcd_early_tick is not None
            else max(0, num_ticks // 2 - 1)
        )
        h_loopcd_early: torch.Tensor | None = None

        for tick in range(num_ticks):
            tick_idx = min(tick, model.max_ticks - 1)
            s_val = s_vals[tick]
            ds_val = ds_vals[tick]
            s_mid = s_val - 0.5 * ds_val
            s_tensor = self._s_tensors[tick] if model.continuous_depth else None
            step_ratio = (ds_val * float(model.max_ticks)) if model.ode_step_scaling else 1.0

            core = model.core_of_depth(s_mid) if model.continuous_depth else model.core_of_tick(tick)
            local_op = model.local_ops[core]
            global_op = model.global_ops[core]
            refine_op = model.refine_ops[core]

            write_banks_now: list[int] = []
            if self.use_kv_banks:
                if model.continuous_depth:
                    for b_idx, d_thresh in enumerate(model.kv_write_depths):
                        if not bank_written[b_idx] and (s_val >= d_thresh or tick == num_ticks - 1):
                            write_banks_now.append(b_idx)
                    has_kv_ready = any(bank_written) or len(write_banks_now) > 0
                else:
                    wb = model._kv_write_map.get(tick)
                    if wb is not None:
                        write_banks_now.append(wb)
                    has_kv_ready = True
            else:
                has_kv_ready = True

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
                compute_price=self.compute_price_buf,
                active_max_ticks=num_ticks if (self.active_max_ticks is not None or model.cfg.random_depth_grid) else None,
                residual_ratio=residual_ratio,
                depth_s=s_tensor,
                op_depths=op_depths,
                allow_global=has_kv_ready,
            )
            op = decision.op
            commit_now = alive & (op == COMMIT)
            local_mask = alive & (op == LOCAL)
            global_mask = alive & (op == GLOBAL)
            refine_mask = alive & (op == REFINE)

            h_in = (
                model.tick_modulator.apply_in(h, prev_op, tick)
                if model.tick_modulator is not None
                else h
            )
            if model.molo_h0_reinject and tick > 0 and h0_anchor is not None and model.molo_in_norm is not None:
                h_in = model.molo_in_norm(h_in) + model.molo_reinject_gate.to(h_in.dtype) * h0_anchor
            elif h0_anchor is not None and tick > 0 and model.h0_recall is not None:
                h_in = h_in + model.h0_recall[tick_idx].to(h_in.dtype) * h0_anchor

            if model.continuous_depth:
                assert s_tensor is not None
                if op_depths is not None:
                    u_local = model.local_norm(h_in, s_tensor, op_depths[..., LOCAL])
                    u_global = model.global_norm(h_in, s_tensor, op_depths[..., GLOBAL])
                    u_refine = model.refine_norm(h_in, s_tensor, op_depths[..., REFINE])
                else:
                    u_local = model.local_norm(h_in, s_tensor)
                    u_global = model.global_norm(h_in, s_tensor)
                    u_refine = model.refine_norm(h_in, s_tensor)
                scales = model.depth_scale(s_tensor).to(h.dtype)
                s_local = scales[LOCAL]
                s_global = scales[GLOBAL]
                s_refine = scales[REFINE]
            else:
                u_local = model.local_norm(h_in, tick)
                u_global = model.global_norm(h_in, tick)
                u_refine = model.refine_norm(h_in, tick)
                s_local = model.tick_scale[tick_idx, LOCAL].to(h.dtype)
                s_global = model.tick_scale[tick_idx, GLOBAL].to(h.dtype)
                s_refine = model.tick_scale[tick_idx, REFINE].to(h.dtype)

            allow_local_cache = self.local_active_ticks is None or tick in self.local_active_ticks

            if not allow_local_cache:
                d_local = torch.zeros_like(h)
            else:
                c_buf = self.conv_bufs[tick]
                l_state = self.local_states[tick]
                assert c_buf is not None and l_state is not None
                l_cache = LocalTickCache(conv_buf=c_buf, state=l_state)
                d_local, l_out = local_op(
                    u_local,
                    tick=tick,
                    selected_mask=local_mask,
                    cache=l_cache,
                    use_cache=True,
                    check_empty=False,
                )
                d_local = d_local * s_local
                if l_out is not None:
                    if l_out.conv_buf.numel() > 0:
                        c_buf.copy_(l_out.conv_buf)
                    l_state.copy_(l_out.state)

            if self.use_kv_banks:
                for wb in write_banks_now:
                    k_buf = self.k_bufs[wb]
                    v_buf = self.v_bufs[wb]
                    assert k_buf is not None and v_buf is not None
                    from counterpoint.operators.global_attn import GlobalTickCache
                    b_cache = GlobalTickCache(k_buf=k_buf, v_buf=v_buf, length=0)
                    global_op.write_kv(u_global, cache=b_cache, use_cache=True, pos_offset=pos)
                    bank_written[wb] = True

                if model.continuous_depth:
                    written_indices = [i for i, w in enumerate(bank_written) if w]
                    read_bank = written_indices[-1] if written_indices else None
                else:
                    read_bank = model.kv_bank_for_tick(tick)
                if read_bank is None:
                    d_global = torch.zeros_like(h)
                else:
                    k_buf = self.k_bufs[read_bank]
                    v_buf = self.v_bufs[read_bank]
                    assert k_buf is not None and v_buf is not None
                    d_global = global_op.attend_with_kv(
                        u_global,
                        k_buf,
                        v_buf,
                        tick=tick,
                        selected_mask=global_mask,
                        check_empty=False,
                        attn_mask=self.static_attn_mask,
                        pos_idx=pos,
                    ) * s_global
            else:
                allow_global_cache = self.global_active_ticks is None or tick in self.global_active_ticks
                if not allow_global_cache:
                    d_global = torch.zeros_like(h)
                else:
                    k_buf = self.k_bufs[tick]
                    v_buf = self.v_bufs[tick]
                    assert k_buf is not None and v_buf is not None
                    d_global = self._global_static_step(
                        u_global, tick_idx, global_mask, cos, sin, pos, k_buf, v_buf
                    ) * s_global

            d_refine = refine_op(
                u_refine,
                selected_mask=refine_mask,
                check_empty=False,
            ) * s_refine

            delta = d_local + d_global + d_refine
            if model.tick_modulator is not None:
                delta = model.tick_modulator.apply_out(delta, prev_op, tick)
                delta = delta * (alive & ~commit_now).to(delta.dtype).unsqueeze(-1)

            if model.taps is not None:
                delta, taps_state = model.taps.apply(delta, taps_state, tick=tick, alive_mask=(alive & ~commit_now))

            h = h + (delta * step_ratio if model.ode_step_scaling else delta)

            if residual_ratio is not None:
                d_rms = delta.detach().float().square().mean(dim=-1, keepdim=True).sqrt()
                h_rms = h.detach().float().square().mean(dim=-1, keepdim=True).sqrt()
                residual_ratio = torch.log((d_rms + 1e-4) / (h_rms + 1e-4))

            op_onehot = F.one_hot(op, num_classes=4).float()
            alive_mask_f = alive.float().unsqueeze(-1)
            exec_counts = exec_counts + op_onehot[..., :3] * alive_mask_f
            if op_depths is not None:
                op_depths = op_depths + op_onehot[..., :3] * (alive_mask_f * ds_val)
            prev_op = torch.where(alive.unsqueeze(-1), op_onehot, prev_op)
            alive = alive & ~commit_now
            if use_loopcd and tick == lcd_early:
                h_loopcd_early = h

        if use_loopcd and h_loopcd_early is not None:
            om = self.loopcd_omega
            if self.loopcd_mode == "hidden_prenorm":
                return model.embed.project_logits(model.final_norm(h + om * (h - h_loopcd_early)))
            elif self.loopcd_mode == "hidden_rms":
                hf_f, he_f = h.float(), h_loopcd_early.float()
                push = hf_f + om * (hf_f - he_f)
                rms_f = hf_f.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
                rms_p = push.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
                return model.embed.project_logits(model.final_norm((push * (rms_f / rms_p)).to(h.dtype)))
            elif self.loopcd_mode == "logits_adaptive":
                zf = model.embed.project_logits(model.final_norm(h)).float()
                ze = model.embed.project_logits(model.final_norm(h_loopcd_early)).float()
                pf = F.softmax(zf, dim=-1)
                top2 = torch.topk(pf, k=2, dim=-1).values
                margin = (top2[..., 0] - top2[..., 1]).unsqueeze(-1)
                return (zf + (om * (1.0 - margin)) * (zf - ze)).to(h.dtype)
            else:
                uf = model.final_norm(h)
                ue = model.final_norm(h_loopcd_early)
                return model.embed.project_logits(uf + om * (uf - ue))
        return model.embed.project_logits(model.final_norm(h))

    def _step_fn(self) -> torch.Tensor:
        with _autocast_ctx(self.device, self.autocast_dtype):
            if self.is_counterpoint:
                return self._step_counterpoint()
            return self._step_control()

    @torch.no_grad()
    def _capture(self, *, warmup_steps: int) -> None:
        self.static_cur_pos.zero_()
        self.static_attn_mask.zero_()
        self.static_attn_mask[:, :, :, :1].fill_(True)

        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(warmup_steps):
                _ = self._step_fn()
        torch.cuda.current_stream(self.device).wait_stream(stream)

        # Reset KV/state buffers after warmup before capture
        self._zero_state_buffers()

        with torch.cuda.graph(self.graph):
            self.static_logits = self._step_fn()
            self.static_next_tok = self.static_logits[:, -1, :].argmax(dim=-1, keepdim=True)

    def _zero_state_buffers(self) -> None:
        for kb, vb in zip(self.k_bufs, self.v_bufs):
            if kb is not None:
                kb.zero_()
            if vb is not None:
                vb.zero_()
        for cb, ls in zip(self.conv_bufs, self.local_states):
            if cb is not None:
                cb.zero_()
            if ls is not None:
                ls.zero_()

    @torch.no_grad()
    def set_compute_price(self, price: float) -> None:
        if self.compute_price_buf is None:
            raise RuntimeError("Runner was initialized with compute_price=None; pass an initial compute_price")
        self.compute_price_buf.fill_(float(price))

    @torch.no_grad()
    def prefill(self, prompt_ids: torch.Tensor) -> torch.Tensor:
        """Run prefill on `prompt_ids` [B, prompt_len] and populate static decode caches."""
        if prompt_ids.ndim != 2 or prompt_ids.shape[0] != self.batch_size:
            raise ValueError(
                f"Expected prompt_ids shape [{self.batch_size}, prompt_len], got {tuple(prompt_ids.shape)}"
            )
        prompt_len = prompt_ids.shape[1]
        if prompt_len < 1 or prompt_len > self.max_seq_len:
            raise ValueError(f"prompt_len={prompt_len} must be in [1, {self.max_seq_len}]")

        self._zero_state_buffers()
        self.static_attn_mask.zero_()
        self.static_attn_mask[:, :, :, :prompt_len].fill_(True)
        self._pos = prompt_len

        with _autocast_ctx(self.device, self.autocast_dtype):
            if self.is_counterpoint:
                model = self.model
                assert isinstance(model, CounterpointLM)
                out = model(
                    prompt_ids,
                    use_cache=True,
                    noise_scale=0.0,
                    use_balance_bias=False,
                    compute_price=self.compute_price_buf,
                    active_max_ticks=self.active_max_ticks,
                    global_active_ticks=self.global_active_ticks,
                    local_active_ticks=self.local_active_ticks,
                    loopcd_omega=self.loopcd_omega,
                    loopcd_early_tick=self.loopcd_early_tick,
                    loopcd_mode=self.loopcd_mode,
                )
                cache: CounterpointCache = out["cache"]
                src_kv = cache.global_banks if self.use_kv_banks else cache.global_ticks
                for idx, gc in enumerate(src_kv):
                    if gc is not None and idx < len(self.k_bufs) and self.k_bufs[idx] is not None:
                        self.k_bufs[idx][:, :, :prompt_len].copy_(gc.k_buf[:, :, :prompt_len])
                        self.v_bufs[idx][:, :, :prompt_len].copy_(gc.v_buf[:, :, :prompt_len])
                for tick, lc in enumerate(cache.local_ticks):
                    if lc is not None and tick < len(self.conv_bufs) and self.conv_bufs[tick] is not None:
                        if lc.conv_buf.numel() > 0:
                            self.conv_bufs[tick].copy_(lc.conv_buf)
                        self.local_states[tick].copy_(lc.state)
            else:
                model = self.model
                assert isinstance(model, ControlTransformerLM)
                out = model(prompt_ids, use_cache=True)
                tfm_cache: TransformerKVCache = out["cache"]
                for i, (kb, vb) in enumerate(zip(tfm_cache.k_bufs, tfm_cache.v_bufs)):
                    assert kb is not None and vb is not None
                    self.k_bufs[i][:, :, :prompt_len].copy_(kb[:, :, :prompt_len])
                    self.v_bufs[i][:, :, :prompt_len].copy_(vb[:, :, :prompt_len])

        return out["logits"][:, -1, :]

    @torch.no_grad()
    def step(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Execute one CUDA-Graph decode step for `token_ids` [B, 1], returning logits [B, V]."""
        if self._pos >= self.max_seq_len:
            raise ValueError(f"Decode position {self._pos} reached max_seq_len={self.max_seq_len}")
        self.static_input_ids.copy_(token_ids.view(self.batch_size, 1))
        self.static_cur_pos.fill_(self._pos)
        self.static_attn_mask[:, :, :, self._pos : self._pos + 1].fill_(True)
        self.graph.replay()
        self._pos += 1
        return self.static_logits[:, -1, :]

    @torch.no_grad()
    def step_greedy(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Execute one CUDA-Graph decode step and return greedy next_tok [B, 1]."""
        self.step(token_ids)
        return self.static_next_tok

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        temperature: float = 0.0,
    ) -> torch.Tensor:
        """Autoregressively generate `max_new_tokens` tokens using prefill + CUDA-Graph decode."""
        prompt_len = prompt_ids.shape[1]
        if prompt_len + max_new_tokens > self.max_seq_len:
            raise ValueError(
                f"prompt_len ({prompt_len}) + max_new_tokens ({max_new_tokens}) "
                f"exceeds max_seq_len ({self.max_seq_len})"
            )
        out_tokens = torch.empty(
            (self.batch_size, prompt_len + max_new_tokens), device=self.device, dtype=torch.long
        )
        out_tokens[:, :prompt_len].copy_(prompt_ids)
        if max_new_tokens == 0:
            return out_tokens

        logits = self.prefill(prompt_ids)
        if temperature <= 0.0:
            next_tok = logits.argmax(dim=-1, keepdim=True)
        else:
            probs = F.softmax(logits.float() / temperature, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)

        for i in range(max_new_tokens):
            out_tokens[:, prompt_len + i : prompt_len + i + 1].copy_(next_tok)
            if i + 1 < max_new_tokens:
                if temperature <= 0.0:
                    next_tok = self.step_greedy(next_tok)
                else:
                    logits = self.step(next_tok)
                    probs = F.softmax(logits.float() / temperature, dim=-1)
                    next_tok = torch.multinomial(probs, num_samples=1)
        return out_tokens


@torch.no_grad()
def benchmark_compiled_decode(
    model: CounterpointLM | ControlTransformerLM,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    *,
    warmup: int = 3,
    iters: int = 10,
    dtype: torch.dtype | None = torch.float16,
    verify: bool = True,
    atol: float = 5e-3,
) -> dict[str, Any]:
    """Capture a `StaticDecodeRunner`, verify exactness vs eager decode, and benchmark ms/token."""
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be >= 1")
    B, prompt_len = prompt_ids.shape
    device = prompt_ids.device
    runner = StaticDecodeRunner(model, batch_size=B, dtype=dtype)

    max_logit_diff = 0.0
    tokens_match = True
    if verify:
        with _autocast_ctx(device, runner.autocast_dtype):
            eager_out = model(prompt_ids, use_cache=True)
            eager_cache = eager_out["cache"]
            eager_logits = eager_out["logits"][:, -1, :]
            eager_step_logits = [eager_logits]
            tok = eager_logits.argmax(dim=-1, keepdim=True)
            eager_tokens = [prompt_ids, tok]
            for step_idx in range(max_new_tokens - 1):
                step_res = model(tok, cache=eager_cache, use_cache=True)
                eager_cache = step_res["cache"]
                step_l = step_res["logits"][:, -1, :]
                eager_step_logits.append(step_l)
                tok = step_l.argmax(dim=-1, keepdim=True)
                eager_tokens.append(tok)
            eager_seq = torch.cat(eager_tokens, dim=1)

        graph_logits = runner.prefill(prompt_ids)
        max_logit_diff = max(
            max_logit_diff, float((graph_logits - eager_step_logits[0]).abs().max().item())
        )
        for step_idx in range(max_new_tokens - 1):
            feed_tok = eager_tokens[1 + step_idx]
            step_l = runner.step(feed_tok)
            diff = float((step_l - eager_step_logits[1 + step_idx]).abs().max().item())
            if diff > max_logit_diff:
                max_logit_diff = diff

        graph_seq = runner.generate(prompt_ids, max_new_tokens, temperature=0.0)
        tokens_match = bool(torch.equal(graph_seq, eager_seq))

    # Warmup & time eager single-token decode loop (excluding prefill)
    eager_times: list[float] = []
    for run in range(warmup + iters):
        with _autocast_ctx(device, runner.autocast_dtype):
            p_out = model(prompt_ids, use_cache=True)
            e_cache = p_out["cache"]
            tok = p_out["logits"][:, -1, :].argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with _autocast_ctx(device, runner.autocast_dtype):
            for _ in range(max_new_tokens):
                res = model(tok, cache=e_cache, use_cache=True)
                e_cache = res["cache"]
                tok = res["logits"][:, -1, :].argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize(device)
        dt = (time.perf_counter() - t0) * 1000.0
        if run >= warmup:
            eager_times.append(dt)

    # Warmup & time CUDA-Graph single-token decode loop (excluding prefill)
    graph_times: list[float] = []
    for run in range(warmup + iters):
        logits = runner.prefill(prompt_ids)
        tok = logits.argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(max_new_tokens):
            tok = runner.step_greedy(tok)
        torch.cuda.synchronize(device)
        dt = (time.perf_counter() - t0) * 1000.0
        if run >= warmup:
            graph_times.append(dt)

    eager_ms_per_tok = (sum(eager_times) / len(eager_times)) / max_new_tokens
    graph_ms_per_tok = (sum(graph_times) / len(graph_times)) / max_new_tokens
    return {
        "model_type": type(model).__name__,
        "dtype": str(dtype),
        "prompt_len": prompt_len,
        "max_new_tokens": max_new_tokens,
        "eager_ms_per_tok": eager_ms_per_tok,
        "graph_ms_per_tok": graph_ms_per_tok,
        "eager_tok_per_sec": 1000.0 / eager_ms_per_tok,
        "graph_tok_per_sec": 1000.0 / graph_ms_per_tok,
        "speedup": eager_ms_per_tok / graph_ms_per_tok,
        "max_logit_diff": max_logit_diff,
        "tokens_match": tokens_match,
        "passed": (max_logit_diff < atol) and tokens_match,
    }
